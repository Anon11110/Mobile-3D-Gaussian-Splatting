#include "trainer.h"

#include "train_optimizer.h"
#include <algorithm>
#include <array>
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
	const uint32_t w          = m_dataset.mipWidths[mip];
	const uint32_t h          = m_dataset.mipHeights[mip];
	const auto     stepParams = TrainOptimizer::BuildStepParams(m_config, m_step, m_dataset.sceneExtent, m_dataset.bgColor);
	const auto     fwdParams  = TrainOptimizer::BuildForwardParams(stepParams);
	const auto     lossParams = TrainOptimizer::BuildLossParams(m_config);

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

Result<TrainPerPassTimings> Trainer::ProfileOneStep(Device &, uint32_t)
{
	return std::unexpected(Error{ErrorCategory::Unsupported, "Trainer::ProfileOneStep not yet implemented (Wave T3-C)"});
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
