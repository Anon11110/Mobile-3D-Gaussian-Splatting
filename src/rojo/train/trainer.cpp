#include "trainer.h"

#include "RojoShaders.h"
#include "compute_raster.h"
#include "train_optimizer.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kStepToStep{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyRead | Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kComputeToCopy{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead};

constexpr GlobalBarrier kFillToCompute{
    .srcStage  = Stage::Copy,
    .srcAccess = Access::CopyWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kCountToIndirect{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader | Stage::IndirectArgs,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite | Access::IndirectArgs};

constexpr GlobalBarrier kBeforeZeroGrad{
    .srcStage  = Stage::ComputeShader | Stage::Copy,
    .srcAccess = Access::ShaderWrite | Access::CopyWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyWrite};

constexpr GlobalBarrier kBeforeBackwardTile{
    .srcStage  = Stage::Copy | Stage::ComputeShader,
    .srcAccess = Access::CopyWrite | Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader | Stage::IndirectArgs,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite | Access::IndirectArgs};

ResourceAccess ProfRead(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderRead};
}

ResourceAccess ProfWrite(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderWrite};
}

ResourceAccess ProfReadWrite(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderRead | Access::ShaderWrite};
}

constexpr uint32_t TileBitsForCount(uint32_t tileCount)
{
	return tileCount <= 1u ? 1u : static_cast<uint32_t>(std::bit_width(tileCount - 1u));
}

uint32_t XorShift32(uint32_t &state)
{
	uint32_t x = state ? state : 2463534242u;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	state = x;
	return x;
}

uint32_t PackRgbFloatToRgba8(float r, float g, float b)
{
	const auto q = [](float v) -> uint32_t {
		return static_cast<uint32_t>(std::clamp(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f), 0l, 255l));
	};
	return q(r) | (q(g) << 8) | (q(b) << 16) | 0xFF000000u;
}

}        // namespace

Result<Trainer> Trainer::Create(Device &device, const TrainConfig &config, const TrainInitData &initData,
                                const TrainDatasetView &dataset)
{
	if (config.maxSplats == 0 || initData.count == 0 || initData.count > config.maxSplats)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "Trainer::Create: invalid splat count or maxSplats"});
	}
	if (dataset.trainViews.empty() || dataset.gtMipBuffers[0].bits == 0 ||
	    dataset.mipWidths[0] == 0 || dataset.mipHeights[0] == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "Trainer::Create: dataset must contain non-empty trainViews and mip 0 GT buffer"});
	}

	Trainer trainer;
	trainer.m_config   = config;
	trainer.m_dataset  = dataset;
	trainer.m_rngState = config.seed != 0 ? config.seed : 42u;
	trainer.m_trainViewsCopy.assign(dataset.trainViews.begin(), dataset.trainViews.end());
	trainer.m_evalViewsCopy.assign(dataset.evalViews.begin(), dataset.evalViews.end());
	trainer.m_dataset.trainViews = trainer.m_trainViewsCopy;
	trainer.m_dataset.evalViews  = trainer.m_evalViewsCopy;
	trainer.m_viewOrder.resize(trainer.m_trainViewsCopy.size());
	std::iota(trainer.m_viewOrder.begin(), trainer.m_viewOrder.end(), 0u);
	trainer.m_viewCursor = trainer.m_viewOrder.size();        // Shuffle on first epoch

	Result<TrainBuffers> buffers = TrainBuffers::Create(device, {
	                                                                .maxSplats        = config.maxSplats,
	                                                                .width            = dataset.mipWidths[0],
	                                                                .height           = dataset.mipHeights[0],
	                                                                .tilesPerSplat    = config.tilesPerSplat,
	                                                                .enableDebugGrads = false,
	                                                            });
	if (!buffers)
	{
		return std::unexpected(buffers.error());
	}
	trainer.m_buffers = *buffers;

	if (Result<void> uploaded = trainer.m_buffers.UploadInitialSplats(device, initData); !uploaded)
	{
		trainer.Destroy(device);
		return std::unexpected(uploaded.error());
	}

	Result<TrainForward> forward = TrainForward::Create(device);
	if (!forward)
	{
		trainer.Destroy(device);
		return std::unexpected(forward.error());
	}
	trainer.m_forward = *forward;

	Result<TrainLoss> loss = TrainLoss::Create(device, dataset.mipWidths[0], dataset.mipHeights[0]);
	if (!loss)
	{
		trainer.Destroy(device);
		return std::unexpected(loss.error());
	}
	trainer.m_loss = *loss;

	Result<TrainBackward> backward = TrainBackward::Create(device, {.forceNoWaveOps = config.forceNoWaveOps});
	if (!backward)
	{
		trainer.Destroy(device);
		return std::unexpected(backward.error());
	}
	trainer.m_backward = *backward;

	Result<TrainDensify> densify = TrainDensify::Create(device, config.maxSplats);
	if (!densify)
	{
		trainer.Destroy(device);
		return std::unexpected(densify.error());
	}
	trainer.m_densify = *densify;

	Result<Fence> fence = device.createFence(0, "trainer");
	if (!fence)
	{
		trainer.Destroy(device);
		return std::unexpected(fence.error());
	}
	trainer.m_fence = *fence;
	return trainer;
}

void Trainer::Destroy(Device &device)
{
	if (m_fence.bits != 0)
	{
		device.destroy(m_fence);
		m_fence = {};
	}
	m_densify.Destroy(device);
	m_backward.Destroy(device);
	m_loss.Destroy(device);
	m_forward.Destroy(device);
	m_buffers.Destroy(device);
}

uint32_t Trainer::NextTrainViewIndex()
{
	if (m_viewCursor >= m_viewOrder.size())
	{
		for (size_t i = m_viewOrder.size(); i > 1; --i)
		{
			const size_t j = XorShift32(m_rngState) % i;
			std::swap(m_viewOrder[i - 1], m_viewOrder[j]);
		}
		m_viewCursor = 0;
	}
	return m_viewOrder[m_viewCursor++];
}

Result<TrainMetrics> Trainer::RunSteps(Device &device, uint32_t numSteps)
{
	TrainMetrics metrics{};
	metrics.step         = m_step;
	metrics.activeSplats = m_buffers.ActiveSplats();
	if (numSteps == 0)
	{
		return metrics;
	}

	const uint32_t maxBatch   = std::max(1u, m_config.stepsPerBatch);
	uint32_t       remaining  = numSteps;
	const auto     lossParams = TrainOptimizer::BuildLossParams(m_config);

	while (remaining > 0)
	{
		const uint32_t batchLimit = std::min(remaining, maxBatch);
		uint32_t       batchCount = 0;
		bool           doDecay    = false;
		bool           doDensify  = false;

		for (uint32_t k = 0; k < batchLimit; ++k)
		{
			const uint32_t candidateStep = m_step + k + 1u;
			++batchCount;
			doDecay   = TrainOptimizer::ShouldDecayOpacity(m_config, candidateStep);
			doDensify = TrainOptimizer::ShouldDensify(m_config, candidateStep);
			if (doDecay || doDensify)
			{
				break;
			}
		}

		const uint32_t slot = m_readbackSlot;
		m_readbackSlot      = (m_readbackSlot + 1u) % TrainLoss::kReadbackSlots;

		const auto t0 = std::chrono::steady_clock::now();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "train batch");

		TrainStepParams lastStepParams{};
		for (uint32_t k = 0; k < batchCount; ++k)
		{
			if (k > 0)
			{
				list.barrier(std::array{kStepToStep});
			}

			const uint32_t step      = ++m_step;
			lastStepParams           = TrainOptimizer::BuildStepParams(m_config, step, m_dataset.sceneExtent, m_dataset.bgColor);
			const auto forwardParams = TrainOptimizer::BuildForwardParams(lastStepParams);
			uint32_t   mip           = std::min(lastStepParams.mipLevel, 2u);
			if (m_dataset.gtMipBuffers[mip].bits == 0 || m_dataset.mipWidths[mip] == 0 || m_dataset.mipHeights[mip] == 0)
			{
				mip = 0;
			}
			lastStepParams.mipLevel = mip;

			const uint32_t    w    = m_dataset.mipWidths[mip];
			const uint32_t    h    = m_dataset.mipHeights[mip];
			const TrainView  &view = m_dataset.trainViews[NextTrainViewIndex()];
			const TrainCamera cam  = view.camera.Scaled(w, h);

			m_forward.Record(device, list, m_buffers, cam, forwardParams);
			list.barrier(std::array{kComputeToCompute});
			m_loss.Record(device, list, m_buffers, m_dataset.gtMipBuffers[mip], m_dataset.ViewByteOffset(view.imageIndex, mip), w, h, lossParams);
			list.barrier(std::array{kComputeToCompute});
			m_backward.Record(device, list, m_buffers, cam, lastStepParams);
		}

		list.barrier(std::array{kComputeToCopy});
		m_loss.RecordReadback(list, slot);
		list.end();

		const uint64_t   signalVal = ++m_fenceValue;
		const std::array signal{FenceValue{m_fence, signalVal}};
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
		device.wait({m_fence, signalVal}, UINT64_MAX);
		device.endFrame();

		const auto   t1        = std::chrono::steady_clock::now();
		const double batchMs   = std::chrono::duration<double, std::milli>(t1 - t0).count();
		metrics.step           = m_step;
		metrics.activeShDegree = lastStepParams.activeShDegree;
		metrics.mipLevel       = lastStepParams.mipLevel;
		metrics.loss           = m_loss.ReadMetrics(device, slot);
		metrics.msPerStep      = batchMs / static_cast<double>(batchCount);

		if (doDecay)
		{
			device.beginFrame();
			CommandList decayList = device.acquireCommandList(QueueType::Graphics, "train opacity decay");
			m_densify.RecordOpacityDecay(device, decayList, m_buffers, m_config.hyper.opacityDecay);
			decayList.end();
			const uint64_t   decayVal = ++m_fenceValue;
			const std::array decaySig{FenceValue{m_fence, decayVal}};
			device.queue(QueueType::Graphics).submit(std::array{decayList}, {}, decaySig);
			device.wait({m_fence, decayVal}, UINT64_MAX);
			device.endFrame();
		}

		if (doDensify)
		{
			const TrainDensifyParams densifyParams = TrainOptimizer::BuildDensifyParams(m_config, m_step, m_dataset.sceneExtent);
			device.beginFrame();
			CommandList densifyList = device.acquireCommandList(QueueType::Graphics, "train densify");
			m_densify.RecordDensifyAndPrune(device, densifyList, m_buffers, densifyParams);
			densifyList.end();
			const uint64_t   densifyVal = ++m_fenceValue;
			const std::array densifySig{FenceValue{m_fence, densifyVal}};
			device.queue(QueueType::Graphics).submit(std::array{densifyList}, {}, densifySig);
			device.wait({m_fence, densifyVal}, UINT64_MAX);
			device.endFrame();

			const uint32_t newCount = m_densify.ReadUpdatedSplatCount(device);
			m_buffers.SetActiveSplats(std::min(newCount, m_config.maxSplats));

			if (m_config.hyper.enableMortonReorder != 0u &&
			    m_buffers.ActiveSplats() >= 64u &&
			    m_buffers.ActiveSplats() <= m_buffers.TileInstanceCapacity())
			{
				device.beginFrame();
				CommandList mortonList = device.acquireCommandList(QueueType::Graphics, "train morton reorder");
				m_densify.RecordMortonReorder(device, mortonList, m_buffers);
				mortonList.end();
				const uint64_t   mortonVal = ++m_fenceValue;
				const std::array mortonSig{FenceValue{m_fence, mortonVal}};
				device.queue(QueueType::Graphics).submit(std::array{mortonList}, {}, mortonSig);
				device.wait({m_fence, mortonVal}, UINT64_MAX);
				device.endFrame();
			}
		}

		metrics.activeSplats = m_buffers.ActiveSplats();
		remaining -= batchCount;
	}

	return metrics;
}

Result<TrainEvalMetrics> Trainer::Evaluate(Device &device, uint32_t mipLevel)
{
	TrainEvalMetrics eval{};
	if (m_dataset.evalViews.empty())
	{
		return eval;
	}

	uint32_t mip = std::min(mipLevel, 2u);
	if (m_dataset.gtMipBuffers[mip].bits == 0 || m_dataset.mipWidths[mip] == 0 || m_dataset.mipHeights[mip] == 0)
	{
		mip = 0;
	}
	const uint32_t w           = m_dataset.mipWidths[mip];
	const uint32_t h           = m_dataset.mipHeights[mip];
	const auto     stepParams  = TrainOptimizer::BuildStepParams(m_config, m_step, m_dataset.sceneExtent, m_dataset.bgColor);
	auto           fwdParams   = TrainOptimizer::BuildForwardParams(stepParams);
	fwdParams.compactBoxMult   = 1.0f;
	fwdParams.uncappedEllipseT = true;
	const auto lossParams      = TrainOptimizer::BuildLossParams(m_config);

	double sumPsnr  = 0.0;
	double sumTotal = 0.0;
	double sumL1    = 0.0;
	double sumSsim  = 0.0;

	for (const TrainView &view : m_dataset.evalViews)
	{
		const uint32_t slot   = m_readbackSlot;
		m_readbackSlot        = (m_readbackSlot + 1u) % TrainLoss::kReadbackSlots;
		const TrainCamera cam = view.camera.Scaled(w, h);

		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "train eval");
		m_forward.Record(device, list, m_buffers, cam, fwdParams);
		list.barrier(std::array{kComputeToCompute});
		m_loss.Record(device, list, m_buffers, m_dataset.gtMipBuffers[mip], m_dataset.ViewByteOffset(view.imageIndex, mip), w, h, lossParams);
		list.barrier(std::array{kComputeToCopy});
		m_loss.RecordReadback(list, slot);
		list.end();

		const uint64_t   signalVal = ++m_fenceValue;
		const std::array signal{FenceValue{m_fence, signalVal}};
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
		device.wait({m_fence, signalVal}, UINT64_MAX);
		device.endFrame();

		const TrainLossMetrics m = m_loss.ReadMetrics(device, slot);
		sumPsnr += double(m.psnr);
		sumTotal += double(m.totalLoss);
		sumL1 += double(m.l1Loss);
		sumSsim += double(m.ssimLoss);
	}

	const double invN  = 1.0 / static_cast<double>(m_dataset.evalViews.size());
	eval.meanPsnr      = static_cast<float>(sumPsnr * invN);
	eval.meanTotalLoss = static_cast<float>(sumTotal * invN);
	eval.meanL1Loss    = static_cast<float>(sumL1 * invN);
	eval.meanSsimLoss  = static_cast<float>(sumSsim * invN);
	eval.viewCount     = static_cast<uint32_t>(m_dataset.evalViews.size());
	return eval;
}

Result<TrainPerPassTimings> Trainer::ProfileOneStep(Device &device, uint32_t viewIndex)
{
	if (m_dataset.trainViews.empty() || m_dataset.gtMipBuffers[0].bits == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "Trainer::ProfileOneStep: dataset has no train views or mip 0 GT"});
	}

	const uint32_t w = m_dataset.mipWidths[0];
	const uint32_t h = m_dataset.mipHeights[0];
	if (Result<void> resized = m_buffers.ResizeTarget(device, w, h); !resized)
	{
		return std::unexpected(resized.error());
	}

	const TrainView  &view       = m_dataset.trainViews[viewIndex % m_dataset.trainViews.size()];
	const TrainCamera cam        = view.camera.Scaled(w, h);
	const uint32_t    splatCount = m_buffers.ActiveSplats();
	const uint32_t    tilesX     = (w + kTrainSuperTileWidth - 1u) / kTrainSuperTileWidth;
	const uint32_t    tilesY     = (h + kTrainSuperTileHeight - 1u) / kTrainSuperTileHeight;
	const uint32_t    tileCount  = tilesX * tilesY;
	const uint32_t    sortPasses = tileCount <= 64u ? 2u : (tileCount <= 4096u ? 3u : 4u);
	const uint32_t    depthBits  = tileCount <= 64u ? 10u : (tileCount <= 4096u ? 12u : (tileCount <= 65536u ? 16u : (32u - TileBitsForCount(tileCount))));

	// Zero LRs & disable reg/densify so Adam runs full ALU/memory traffic without modifying trained parameters.
	TrainStepParams stepParams    = TrainOptimizer::BuildStepParams(m_config, m_step > 0u ? m_step : 1u, m_dataset.sceneExtent, m_dataset.bgColor);
	stepParams.mipLevel           = 0u;
	stepParams.lrPos              = 0.0f;
	stepParams.lrOpacity          = 0.0f;
	stepParams.lrScale            = 0.0f;
	stepParams.lrQuat             = 0.0f;
	stepParams.lrShDC             = 0.0f;
	stepParams.lrShRest           = 0.0f;
	stepParams.opacityRegWeight   = 0.0f;
	stepParams.scaleRegWeight     = 0.0f;
	stepParams.flatScaleRegWeight = 0.0f;
	stepParams.flatScaleMin       = 0.0f;
	stepParams.skipAdam           = false;
	stepParams.accumDensify       = false;
	stepParams.enableReg          = false;
	stepParams.emitScopes         = true;

	const TrainForwardParams fwdParams  = TrainOptimizer::BuildForwardParams(stepParams);
	const TrainLossParams    lossParams = TrainOptimizer::BuildLossParams(m_config);

	const bool useWaveOps = m_backward.UsesWaveOps();

	// Create temporary per-pass pipelines + 16-byte counter readback (zero overhead on RunSteps hot loop).
	Result<ShaderLibrary> preLib   = device.loadShaderLibrary(embedded::kTrainPreprocessLibrary, "profile preprocess");
	Result<ShaderLibrary> fwdLib   = device.loadShaderLibrary(embedded::kTrainForwardTileLibrary, "profile forward");
	Result<ShaderLibrary> schedLib = device.loadShaderLibrary(ComputeRaster::TileScheduleLibrary(), "profile schedule");
	Result<ShaderLibrary> bwdTLib  = useWaveOps ?
	                                     device.loadShaderLibrary(embedded::kTrainBackwardTileWaveLibrary, "profile bwd tile wave") :
	                                     device.loadShaderLibrary(embedded::kTrainBackwardTilePortableLibrary, "profile bwd tile portable");
	Result<ShaderLibrary> bwdSLib  = device.loadShaderLibrary(embedded::kTrainBackwardStepLibrary, "profile bwd step");
	Result<Buffer>        rbCounts = device.createBuffer({.size = 16u, .memory = Memory::Readback, .label = "profile counts"});

	auto destroyLibs = [&]() {
		if (preLib)
			device.destroy(*preLib);
		if (fwdLib)
			device.destroy(*fwdLib);
		if (schedLib)
			device.destroy(*schedLib);
		if (bwdTLib)
			device.destroy(*bwdTLib);
		if (bwdSLib)
			device.destroy(*bwdSLib);
	};

	if (!preLib || !fwdLib || !schedLib || !bwdTLib || !bwdSLib || !rbCounts)
	{
		destroyLibs();
		if (rbCounts)
			device.destroy(*rbCounts);
		return std::unexpected(Error{ErrorCategory::Unsupported, "Trainer::ProfileOneStep: failed to load shader libraries or readback buffer"});
	}

	Pipeline pPreprocess{}, pWriteArgs{}, pRanges{}, pHist{}, pScan{}, pScatter{}, pClear{}, pFwdTile{}, pBwdTile{}, pBwdStep{};
	auto     cleanupAll = [&]() {
		for (Pipeline *p : {&pPreprocess, &pWriteArgs, &pRanges, &pHist, &pScan, &pScatter, &pClear, &pFwdTile, &pBwdTile, &pBwdStep})
		{
			if (p->bits != 0)
			{
				device.destroy(*p);
				*p = {};
			}
		}
		destroyLibs();
		device.destroy(*rbCounts);
	};

	struct Spec
	{
		Pipeline     &dst;
		ShaderLibrary lib;
		const char   *entry;
	};
	const std::array specs{
	    Spec{pPreprocess, *preLib, "trainPreprocess"},
	    Spec{pWriteArgs, *preLib, "trainWriteInstanceArgs"},
	    Spec{pRanges, *preLib, "trainIdentifyRanges"},
	    Spec{pHist, *schedLib, "tileHistogram"},
	    Spec{pScan, *schedLib, "tileScanReverse"},
	    Spec{pScatter, *schedLib, "tileScatter"},
	    Spec{pClear, *fwdLib, "trainClearOutput"},
	    Spec{pFwdTile, *fwdLib, "trainForwardTile"},
	    Spec{pBwdTile, *bwdTLib, useWaveOps ? "trainBackwardTileWave" : "trainBackwardTilePortable"},
	    Spec{pBwdStep, *bwdSLib, "trainBackwardStep"},
	};
	for (const Spec &s : specs)
	{
		Result<Pipeline> created = device.createPipeline(ComputePipelineDesc{.compute = {s.lib, s.entry}, .label = s.entry});
		if (!created)
		{
			cleanupAll();
			return std::unexpected(created.error());
		}
		s.dst = *created;
	}

	auto runPhase = [&](const char *label, auto &&recordFn) -> double {
		const auto t0 = std::chrono::steady_clock::now();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, label);
		recordFn(list);
		list.end();
		const uint64_t   val = ++m_fenceValue;
		const std::array sig{FenceValue{m_fence, val}};
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, sig);
		device.wait({m_fence, val}, UINT64_MAX);
		device.endFrame();
		const auto t1 = std::chrono::steady_clock::now();
		return std::chrono::duration<double, std::milli>(t1 - t0).count();
	};

	const Buffer        countBuf = m_buffers.Sorter().Count();
	TrainPreprocessRoot preRoot{
	    .posOpacity         = device.address(m_buffers.PosOpacity()),
	    .logScale           = device.address(m_buffers.LogScale()),
	    .quat               = device.address(m_buffers.Quat()),
	    .shDC               = device.address(m_buffers.ShDC()),
	    .shRest             = device.address(m_buffers.ShRest()),
	    .gaussians          = device.address(m_buffers.Gaussians()),
	    .pairs              = device.address(m_buffers.Sorter().Pairs()),
	    .counter            = device.address(m_buffers.InstanceCounter()),
	    .splatCount         = splatCount,
	    .capacity           = m_buffers.TileInstanceCapacity(),
	    .activeShDegree     = std::min(fwdParams.activeShDegree, 3u),
	    .depthBits          = depthBits,
	    .viewport           = {static_cast<float>(w), static_cast<float>(h)},
	    .focal              = {cam.focal[0], cam.focal[1]},
	    .tileCount          = {tilesX, tilesY},
	    .enableSplatFilter  = fwdParams.enableSplatFilter,
	    .alphaCullThreshold = fwdParams.alphaCullThreshold,
	    .maxSplatRadius     = fwdParams.maxSplatRadius,
	    .depthScale         = kTrainDepthScale,
	    .minLogScale        = fwdParams.minLogScale,
	    .maxLogScale        = fwdParams.maxLogScale,
	    .compactBoxMult     = fwdParams.compactBoxMult > 0.0f ? fwdParams.compactBoxMult : 1.0f,
	    .preFlags           = fwdParams.uncappedEllipseT ? kTrainPreFlagUncappedT : 0u};
	std::memcpy(preRoot.view, cam.view, sizeof(preRoot.view));
	std::memcpy(preRoot.projection, cam.projection, sizeof(preRoot.projection));
	std::memcpy(preRoot.cameraPos, cam.cameraPos, sizeof(preRoot.cameraPos));

	TrainPerPassTimings timings{};
	timings.usingWallClock = true;

	// 1. Preprocess + writeInstanceArgs + readback activePairs.
	timings.preprocessMs = runPhase("profile preprocess", [&](CommandList &list) {
		list.barrier(std::array{kStepToStep});
		list.fillBuffer(m_buffers.InstanceCounter(), 0, sizeof(uint32_t), 0);
		list.fillBuffer(m_buffers.TileRanges(), 0, uint64_t(tileCount) * 2 * sizeof(int32_t), 0xFFFFFFFFu);
		list.fillBuffer(m_buffers.ScheduleHist(), 0, kScheduleBins * sizeof(uint32_t), 0);
		list.barrier(std::array{kFillToCompute});

		list.setPipeline(pPreprocess);
		list.pushRoot(preRoot);
		list.declareAccess(std::array{
		    ProfRead(m_buffers.PosOpacity()), ProfRead(m_buffers.LogScale()), ProfRead(m_buffers.Quat()),
		    ProfRead(m_buffers.ShDC()), ProfRead(m_buffers.ShRest()),
		    ProfWrite(m_buffers.Gaussians()), ProfWrite(m_buffers.Sorter().Pairs()), ProfReadWrite(m_buffers.InstanceCounter())});
		list.dispatch((std::max(splatCount, 1u) + kTrainGroupSize - 1u) / kTrainGroupSize, 1, 1);
		list.barrier(std::array{kComputeToCompute});

		list.setPipeline(pWriteArgs);
		list.pushRoot(TrainInstanceArgsRoot{
		    .counter  = device.address(m_buffers.InstanceCounter()),
		    .count    = device.address(countBuf),
		    .groups   = device.address(m_buffers.InstanceArgs()),
		    .capacity = m_buffers.TileInstanceCapacity()});
		list.declareAccess(std::array{ProfRead(m_buffers.InstanceCounter()), ProfWrite(countBuf), ProfWrite(m_buffers.InstanceArgs())});
		list.dispatch(1, 1, 1);
		list.barrier(std::array{kComputeToCopy});
		list.copyBuffer(countBuf, 0, *rbCounts, 0, sizeof(uint32_t));
	});

	// 2. RadixSort.
	timings.sortMs = runPhase("profile sort", [&](CommandList &list) {
		list.barrier(std::array{kCountToIndirect});
		m_buffers.Sorter().RecordPairs(device, list, sortPasses);
	});

	const Buffer sortedPairs  = m_buffers.Sorter().SortedPairs();
	const Buffer sortedSplats = m_buffers.Sorter().ScratchPairs();

	// 3. IdentifyRanges + TileSchedule + readback activeTiles.
	timings.tileRangesMs = runPhase("profile tile ranges", [&](CommandList &list) {
		list.barrier(std::array{kCountToIndirect});
		list.setPipeline(pRanges);
		list.pushRoot(TrainRangesRoot{
		    .sortedPairs  = device.address(sortedPairs),
		    .sortedSplats = device.address(sortedSplats),
		    .count        = device.address(countBuf),
		    .ranges       = device.address(m_buffers.TileRanges()),
		    .tileCount    = tileCount,
		    .depthBits    = depthBits});
		list.declareAccess(std::array{ProfRead(sortedPairs), ProfRead(countBuf), ProfWrite(m_buffers.TileRanges()), ProfWrite(sortedSplats)});
		list.dispatchIndirect(device.address(m_buffers.InstanceArgs()));
		list.barrier(std::array{kComputeToCompute});

		const TrainTileScheduleRoot schedRoot{
		    .ranges    = device.address(m_buffers.TileRanges()),
		    .histogram = device.address(m_buffers.ScheduleHist()),
		    .tileOrder = device.address(m_buffers.TileOrder()),
		    .tileArgs  = device.address(m_buffers.TileArgs()),
		    .tileCount = tileCount};
		const uint32_t tileGroups = (tileCount + kTrainGroupSize - 1u) / kTrainGroupSize;

		list.setPipeline(pHist);
		list.pushRoot(schedRoot);
		list.declareAccess(std::array{ProfRead(m_buffers.TileRanges()), ProfReadWrite(m_buffers.ScheduleHist())});
		list.dispatch(tileGroups, 1, 1);
		list.barrier(std::array{kComputeToCompute});

		list.setPipeline(pScan);
		list.pushRoot(schedRoot);
		list.declareAccess(std::array{ProfReadWrite(m_buffers.ScheduleHist()), ProfWrite(m_buffers.TileArgs())});
		list.dispatch(1, 1, 1);
		list.barrier(std::array{kComputeToCompute});

		list.setPipeline(pScatter);
		list.pushRoot(schedRoot);
		list.declareAccess(std::array{ProfRead(m_buffers.TileRanges()), ProfReadWrite(m_buffers.ScheduleHist()), ProfWrite(m_buffers.TileOrder())});
		list.dispatch(tileGroups, 1, 1);
		list.barrier(std::array{kComputeToCopy});
		list.copyBuffer(m_buffers.TileArgs(), 3 * sizeof(uint32_t), *rbCounts, sizeof(uint32_t), sizeof(uint32_t));
	});

	// 4. ClearOutput + ForwardTile.
	const TrainForwardRoot fwdRoot{
	    .gaussians        = device.address(m_buffers.Gaussians()),
	    .sortedSplats     = device.address(sortedSplats),
	    .tileRanges       = device.address(m_buffers.TileRanges()),
	    .tileOrder        = device.address(m_buffers.TileOrder()),
	    .tileArgs         = device.address(m_buffers.TileArgs()),
	    .outColor         = device.address(m_buffers.OutColor()),
	    .pixelLastContrib = device.address(m_buffers.PixelLastContrib()),
	    .size             = {w, h},
	    .bgColor          = {fwdParams.bgColor[0], fwdParams.bgColor[1], fwdParams.bgColor[2], 0.0f},
	    .tilesX           = tilesX,
	    .tilesY           = tilesY,
	    .flags            = 0u};

	timings.forwardMs = runPhase("profile forward", [&](CommandList &list) {
		list.barrier(std::array{kCountToIndirect});
		list.setPipeline(pClear);
		list.pushRoot(fwdRoot);
		list.declareAccess(std::array{ProfWrite(m_buffers.OutColor()), ProfWrite(m_buffers.PixelLastContrib())});
		list.dispatch(tilesX, tilesY, 1);
		list.barrier(std::array{kCountToIndirect});

		list.setPipeline(pFwdTile);
		list.pushRoot(fwdRoot);
		list.declareAccess(std::array{
		    ProfRead(m_buffers.Gaussians()), ProfRead(sortedSplats), ProfRead(m_buffers.TileRanges()),
		    ProfRead(m_buffers.TileOrder()), ProfRead(m_buffers.TileArgs()),
		    ProfWrite(m_buffers.OutColor()), ProfWrite(m_buffers.PixelLastContrib())});
		list.dispatchIndirect(device.address(m_buffers.TileArgs()));
	});

	// 5. Loss.
	timings.lossMs = runPhase("profile loss", [&](CommandList &list) {
		list.barrier(std::array{kComputeToCompute});
		m_loss.Record(device, list, m_buffers, m_dataset.gtMipBuffers[0], m_dataset.ViewByteOffset(view.imageIndex, 0), w, h, lossParams);
	});

	// Resolution-adaptive fixed-point scaling matching TrainBackward::Record.
	float gradScale = stepParams.gradScale > 0.0f ? stepParams.gradScale : kDefaultGradScale;
	float tileClamp = stepParams.tileGradClamp > 0.0f ? stepParams.tileGradClamp : kDefaultTileClamp;
	if (stepParams.gradScale == kDefaultGradScale && stepParams.tileGradClamp == kDefaultTileClamp)
	{
		const float pixels = static_cast<float>(w) * static_cast<float>(h);
		const float boost  = std::clamp(pixels / 4096.0f, 1.0f, 64.0f);
		gradScale *= boost;
		const float baseClamp           = kDefaultTileClamp / boost;
		const float safeFullScreenClamp = (536870912.0f / gradScale) / std::max(static_cast<float>(tileCount), 1.0f);
		tileClamp                       = std::clamp(safeFullScreenClamp, baseClamp, 4.0f * baseClamp);
	}

	// 6. Zero grad2D + BackwardTile.
	const uint64_t gradBytes = uint64_t(std::max(splatCount, 1u)) * kGrad2DStride * sizeof(int32_t);
	timings.backwardTileMs   = runPhase("profile backward tile", [&](CommandList &list) {
		list.barrier(std::array{kBeforeZeroGrad});
		list.fillBuffer(m_buffers.Grad2D(), 0, gradBytes, 0);
		list.barrier(std::array{kBeforeBackwardTile});

		const TrainBackwardTileRoot tileRoot{
		    .gaussians        = device.address(m_buffers.Gaussians()),
		    .sortedSplats     = device.address(sortedSplats),
		    .tileRanges       = device.address(m_buffers.TileRanges()),
		    .tileOrder        = device.address(m_buffers.TileOrder()),
		    .tileArgs         = device.address(m_buffers.TileArgs()),
		    .outColor         = device.address(m_buffers.OutColor()),
		    .pixelLastContrib = device.address(m_buffers.PixelLastContrib()),
		    .dL_dPixels       = device.address(m_buffers.DL_DPixels()),
		    .grad2D           = device.address(m_buffers.Grad2D()),
		    .size             = {w, h},
		    .bgColor          = {stepParams.bgColor[0], stepParams.bgColor[1], stepParams.bgColor[2], 0.0f},
		    .tilesX           = tilesX,
		    .gradScale        = gradScale,
		    .tileGradClamp    = tileClamp,
		    .flags            = stepParams.accumDensify ? 0u : 1u};

		list.setPipeline(pBwdTile);
		list.pushRoot(tileRoot);
		list.declareAccess(std::array{
		    ProfRead(m_buffers.Gaussians()), ProfRead(sortedSplats), ProfRead(m_buffers.TileRanges()),
		    ProfRead(m_buffers.TileOrder()), ProfRead(m_buffers.TileArgs()),
		    ProfRead(m_buffers.OutColor()), ProfRead(m_buffers.PixelLastContrib()), ProfRead(m_buffers.DL_DPixels()),
		    ProfReadWrite(m_buffers.Grad2D())});
		list.dispatchIndirect(device.address(m_buffers.TileArgs()));
	});

	// 7. BackwardStep (full ALU/memory traffic with lr=0 so trained parameters remain unchanged).
	timings.backwardStepMs = runPhase("profile backward step", [&](CommandList &list) {
		list.barrier(std::array{kComputeToCompute});
		TrainBackwardStepRoot stepRoot{
		    .posOpacity         = device.address(m_buffers.PosOpacity()),
		    .logScale           = device.address(m_buffers.LogScale()),
		    .quat               = device.address(m_buffers.Quat()),
		    .shDC               = device.address(m_buffers.ShDC()),
		    .shRest             = device.address(m_buffers.ShRest()),
		    .gaussians          = device.address(m_buffers.Gaussians()),
		    .grad2D             = device.address(m_buffers.Grad2D()),
		    .densifyStats       = device.address(m_buffers.DensifyStats()),
		    .adamGeom           = device.address(m_buffers.AdamGeom()),
		    .adamShDC           = device.address(m_buffers.AdamShDC()),
		    .adamShRest         = device.address(m_buffers.AdamShRest()),
		    .debugGrads         = Addr{},
		    .viewport           = {static_cast<float>(w), static_cast<float>(h)},
		    .focal              = {cam.focal[0], cam.focal[1]},
		    .splatCount         = splatCount,
		    .activeShDegree     = std::min(stepParams.activeShDegree, 3u),
		    .enableSplatFilter  = stepParams.enableSplatFilter,
		    .flags              = 0u,
		    .invGradScale       = 1.0f / gradScale,
		    .lrPos              = 0.0f,
		    .lrOpacity          = 0.0f,
		    .lrScale            = 0.0f,
		    .lrQuat             = 0.0f,
		    .lrShDC             = 0.0f,
		    .lrShRest           = 0.0f,
		    .beta1              = stepParams.beta1,
		    .beta2              = stepParams.beta2,
		    .eps                = stepParams.eps,
		    .opacityRegWeight   = 0.0f,
		    .scaleRegWeight     = 0.0f,
		    .minLogScale        = stepParams.minLogScale,
		    .maxLogScale        = stepParams.maxLogScale,
		    .ndcGradScaleX      = 0.5f * static_cast<float>(w),
		    .ndcGradScaleY      = 0.5f * static_cast<float>(h),
		    .globalStep         = stepParams.globalStep,
		    .flatScaleRegWeight = 0.0f,
		    .flatScaleMin       = 0.0f};
		std::memcpy(stepRoot.view, cam.view, sizeof(stepRoot.view));
		std::memcpy(stepRoot.cameraPos, cam.cameraPos, sizeof(stepRoot.cameraPos));

		list.setPipeline(pBwdStep);
		list.pushRoot(stepRoot);
		list.declareAccess(std::array{
		    ProfRead(m_buffers.Gaussians()), ProfRead(m_buffers.Grad2D()),
		    ProfReadWrite(m_buffers.PosOpacity()), ProfReadWrite(m_buffers.LogScale()), ProfReadWrite(m_buffers.Quat()),
		    ProfReadWrite(m_buffers.ShDC()), ProfReadWrite(m_buffers.ShRest()),
		    ProfReadWrite(m_buffers.DensifyStats()),
		    ProfReadWrite(m_buffers.AdamGeom()), ProfReadWrite(m_buffers.AdamShDC()), ProfReadWrite(m_buffers.AdamShRest())});
		list.dispatch((std::max(splatCount, 1u) + kTrainGroupSize - 1u) / kTrainGroupSize, 1, 1);
	});

	uint32_t counts[2] = {};
	std::memcpy(counts, device.cpuPointer(*rbCounts), sizeof(counts));
	timings.activePairs = counts[0];
	timings.activeTiles = counts[1];
	timings.totalMs     = timings.preprocessMs + timings.sortMs + timings.tileRangesMs +
	                      timings.forwardMs + timings.lossMs + timings.backwardTileMs + timings.backwardStepMs;

	cleanupAll();
	return timings;
}

Result<std::vector<uint32_t>> Trainer::RenderViewRgba8(Device &device, const TrainCamera &camera,
                                                       uint32_t activeShDegree)
{
	const uint32_t w = camera.width;
	const uint32_t h = camera.height;
	if (w == 0 || h == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "RenderViewRgba8: camera dimensions must be non-zero"});
	}
	if (Result<void> resized = m_buffers.ResizeTarget(device, w, h); !resized)
	{
		return std::unexpected(resized.error());
	}
	const uint64_t bytes = uint64_t(w) * uint64_t(h) * 4u * sizeof(float);

	Result<Buffer> readback = device.createBuffer({.size = bytes, .memory = Memory::Readback, .label = "train render readback"});
	if (!readback)
	{
		return std::unexpected(readback.error());
	}

	const TrainStepParams stepParams = TrainOptimizer::BuildStepParams(m_config, m_step, m_dataset.sceneExtent, m_dataset.bgColor);
	TrainForwardParams    fwd        = TrainOptimizer::BuildForwardParams(stepParams);
	fwd.activeShDegree               = activeShDegree;
	fwd.compactBoxMult               = 1.0f;
	fwd.uncappedEllipseT             = true;

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "train render view");
	m_forward.Record(device, list, m_buffers, camera, fwd);
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(m_buffers.OutColor(), 0, *readback, 0, bytes);
	list.end();

	const uint64_t   signalVal = ++m_fenceValue;
	const std::array signal{FenceValue{m_fence, signalVal}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.wait({m_fence, signalVal}, UINT64_MAX);
	device.endFrame();

	const auto           *rgbaFloat = reinterpret_cast<const float *>(device.cpuPointer(*readback));
	std::vector<uint32_t> pixels(size_t(w) * size_t(h));
	for (size_t i = 0; i < pixels.size(); ++i)
	{
		pixels[i] = PackRgbFloatToRgba8(rgbaFloat[i * 4 + 0], rgbaFloat[i * 4 + 1], rgbaFloat[i * 4 + 2]);
	}
	device.destroy(*readback);
	return pixels;
}

Result<TrainInitData> Trainer::ExtractSplats(Device &device) const
{
	TrainInitData out;
	if (Result<void> ok = m_buffers.ReadbackSplats(device, out); !ok)
	{
		return std::unexpected(ok.error());
	}
	return out;
}

uint64_t Trainer::GpuMemoryBytes() const
{
	return m_buffers.GpuMemoryBytes() + m_loss.GpuMemoryBytes() + m_densify.GpuMemoryBytes();
}

}        // namespace msplat::rojo::train
