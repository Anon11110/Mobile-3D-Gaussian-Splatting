#include "train_densify.h"
#include "RojoShaders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite,
};

constexpr GlobalBarrier kComputeToCopyWrite{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyWrite,
};

constexpr GlobalBarrier kComputeToCopyRead{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead,
};

constexpr GlobalBarrier kCopyToCompute{
    .srcStage  = Stage::Copy,
    .srcAccess = Access::CopyWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite,
};

constexpr GlobalBarrier kCopyWriteToCopyRead{
    .srcStage  = Stage::Copy,
    .srcAccess = Access::CopyWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead,
};

uint32_t DivUp(uint32_t value, uint32_t divisor)
{
	return (value + divisor - 1u) / divisor;
}

ResourceAccess Declared(Buffer buffer, Access access)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = access};
}

TrainDensifyBufferView MakeView(const TrainBuffers &buffers)
{
	TrainDensifyBufferView view{};
	view.posOpacity   = buffers.PosOpacity();
	view.logScale     = buffers.LogScale();
	view.quat         = buffers.Quat();
	view.shDC         = buffers.ShDC();
	view.shRest       = buffers.ShRest();
	view.adamGeom     = buffers.AdamGeom();
	view.adamShDC     = buffers.AdamShDC();
	view.adamShRest   = buffers.AdamShRest();
	view.densifyStats = buffers.DensifyStats();
	view.activeCount  = buffers.ActiveCount();
	view.activeSplats = buffers.ActiveSplats();
	view.maxSplats    = buffers.MaxSplats();
	return view;
}

}        // namespace

Result<TrainDensify> TrainDensify::Create(Device &device, uint32_t maxSplats)
{
	TrainDensify d;
	d.m_maxSplats = std::max(maxSplats, 1u);

	const uint64_t perSplatU32Bytes = uint64_t(d.m_maxSplats) * sizeof(uint32_t);
	const uint64_t histogramBytes   = uint64_t(kHistogramWords) * sizeof(uint32_t);
	const uint64_t readbackBytes    = 4u * sizeof(uint32_t);

	auto fail = [&](Error err) -> Result<TrainDensify> {
		d.Destroy(device);
		return std::unexpected(std::move(err));
	};

	struct BufferSpec
	{
		Buffer    &slot;
		BufferDesc desc;
	};
	const std::array<BufferSpec, 6> specs{{
	    {d.m_pruneScores, {.size = perSplatU32Bytes, .usage = BufferUsage::ShaderWrite, .label = "train-densify pruneScores"}},
	    {d.m_flagsBuf, {.size = perSplatU32Bytes, .usage = BufferUsage::ShaderWrite, .label = "train-densify flagsBuf"}},
	    {d.m_remapA, {.size = perSplatU32Bytes, .usage = BufferUsage::ShaderWrite, .label = "train-densify remapA"}},
	    {d.m_remapB, {.size = perSplatU32Bytes, .usage = BufferUsage::ShaderWrite, .label = "train-densify remapB"}},
	    {d.m_histogram, {.size = histogramBytes, .usage = BufferUsage::ShaderWrite, .label = "train-densify histogram"}},
	    {d.m_countReadback, {.size = readbackBytes, .memory = Memory::Readback, .label = "train-densify countReadback"}},
	}};

	for (const BufferSpec &s : specs)
	{
		Result<Buffer> created = device.createBuffer(s.desc);
		if (!created)
		{
			return fail(created.error());
		}
		s.slot = *created;
		d.m_gpuBytes += s.desc.size;
	}

	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kTrainDensifyLibrary, "train-densify");
	if (!library)
	{
		return fail(library.error());
	}

	struct PipeSpec
	{
		Pipeline   &slot;
		const char *entry;
	};
	const std::array<PipeSpec, 11> pipeSpecs{{
	    {d.m_opacityDecay, "trainOpacityDecay"},
	    {d.m_classifyCloneSplit, "trainClassifyCloneSplit"},
	    {d.m_executeCloneSplit, "trainExecuteCloneSplit"},
	    {d.m_computePruneScores, "trainComputePruneScores"},
	    {d.m_quantileHistogram, "trainQuantileHistogram"},
	    {d.m_quantileSelectBin, "trainQuantileSelectBin"},
	    {d.m_markPruneKeep, "trainMarkPruneKeep"},
	    {d.m_collectCompaction, "trainCollectCompaction"},
	    {d.m_executeCompaction, "trainExecuteCompaction"},
	    {d.m_resetDensifyStats, "trainResetDensifyStats"},
	    {d.m_adamTest, "trainAdamTest"},
	}};

	Result<void> pipeResult;
	for (const PipeSpec &ps : pipeSpecs)
	{
		Result<Pipeline> created = device.createPipeline(ComputePipelineDesc{.compute = {*library, ps.entry}, .label = ps.entry});
		if (!created)
		{
			pipeResult = std::unexpected(created.error());
			break;
		}
		ps.slot = *created;
	}
	device.destroy(*library);

	if (!pipeResult)
	{
		return fail(pipeResult.error());
	}
	return d;
}

void TrainDensify::Destroy(Device &device)
{
	for (Buffer *buf : {&m_pruneScores, &m_flagsBuf, &m_remapA, &m_remapB, &m_histogram, &m_countReadback})
	{
		if (buf->bits != 0)
		{
			device.destroy(*buf);
			*buf = {};
		}
	}
	for (Pipeline *pipe : {&m_opacityDecay, &m_classifyCloneSplit, &m_executeCloneSplit, &m_computePruneScores,
	                       &m_quantileHistogram, &m_quantileSelectBin, &m_markPruneKeep, &m_collectCompaction,
	                       &m_executeCompaction, &m_resetDensifyStats, &m_adamTest})
	{
		if (pipe->bits != 0)
		{
			device.destroy(*pipe);
			*pipe = {};
		}
	}
	m_maxSplats = 0;
	m_gpuBytes  = 0;
}

void TrainDensify::RecordOpacityDecay(Device &device, CommandList &list, TrainBuffers &buffers, float decayFactor)
{
	RecordOpacityDecay(device, list, MakeView(buffers), decayFactor);
}

void TrainDensify::RecordOpacityDecay(Device &device, CommandList &list, const TrainDensifyBufferView &view,
                                      float decayFactor)
{
	if (view.activeSplats == 0)
	{
		return;
	}
	TrainDensifyRoot root{};
	root.posOpacity   = device.address(view.posOpacity);
	root.adamGeom     = device.address(view.adamGeom);
	root.splatCount   = view.activeSplats;
	root.capacity     = std::min(view.maxSplats, m_maxSplats);
	root.opacityDecay = decayFactor;

	const std::array access{
	    Declared(view.posOpacity, Access::ShaderRead | Access::ShaderWrite),
	    Declared(view.adamGeom, Access::ShaderWrite),
	};
	list.declareAccess(access);
	list.setPipeline(m_opacityDecay);
	list.pushRoot(root);
	list.dispatch(DivUp(view.activeSplats, kTrainGroupSize), 1, 1);
}

void TrainDensify::RecordDensifyAndPrune(Device &device, CommandList &list, TrainBuffers &buffers,
                                         const TrainDensifyParams &params)
{
	RecordDensifyAndPrune(device, list, MakeView(buffers), params);
}

void TrainDensify::RecordDensifyAndPrune(Device &device, CommandList &list, const TrainDensifyBufferView &view,
                                         const TrainDensifyParams &params)
{
	if (view.activeSplats == 0)
	{
		list.fillBuffer(view.activeCount, 0, 4u * sizeof(uint32_t), 0);
		list.barrier(std::array{kCopyWriteToCopyRead});
		list.copyBuffer(view.activeCount, 0, m_countReadback, 0, 4u * sizeof(uint32_t));
		return;
	}

	const uint32_t capacity   = std::min(view.maxSplats, m_maxSplats);
	const uint32_t splatCount = std::min(view.activeSplats, capacity);
	const uint32_t upperCount = std::min(capacity, std::max(splatCount * 2u, 1u));

	const uint32_t groupsStart = DivUp(splatCount, kTrainGroupSize);
	const uint32_t groupsUpper = DivUp(upperCount, kTrainGroupSize);

	const float    clampedFrac = std::clamp(params.pruneFraction, 0.0f, 1.0f);
	const uint32_t targetPrune = (clampedFrac > 0.0f) ? static_cast<uint32_t>(std::floor(clampedFrac * static_cast<float>(splatCount))) : 0u;
	const uint32_t modeFlags   = (params.useAbsGrad ? kTrainDensifyFlagAbsGrad : 0u) |
	                             (params.useAdamPruneScore ? kTrainDensifyFlagAdamPrune : 0u);

	TrainDensifyRoot root{};
	root.posOpacity          = device.address(view.posOpacity);
	root.logScale            = device.address(view.logScale);
	root.quat                = device.address(view.quat);
	root.shDC                = device.address(view.shDC);
	root.shRest              = device.address(view.shRest);
	root.adamGeom            = device.address(view.adamGeom);
	root.adamShDC            = device.address(view.adamShDC);
	root.adamShRest          = device.address(view.adamShRest);
	root.densifyStats        = device.address(view.densifyStats);
	root.activeCount         = device.address(view.activeCount);
	root.pruneScores         = device.address(m_pruneScores);
	root.flagsBuf            = device.address(m_flagsBuf);
	root.remapA              = device.address(m_remapA);
	root.remapB              = device.address(m_remapB);
	root.histogram           = device.address(m_histogram);
	root.splatCount          = splatCount;
	root.capacity            = capacity;
	root.targetPruneCount    = targetPrune;
	root.passShift           = 21u;
	root.gradThreshold       = params.gradThreshold;
	root.splitScaleThreshold = params.splitScaleThreshold;
	root.minOpacityLogit     = params.minOpacityLogit;
	root.maxLogScale         = params.maxLogScale;
	root.opacityDecay        = params.opacityDecay;
	root.splitShrinkLog      = params.splitShrinkLog;
	root.prngSeed            = params.prngSeed;
	root.modeFlags           = modeFlags;

	// 1. Classify splats for clone vs long-axis split and initialize activeCount + histogram metadata.
	{
		const std::array access{
		    Declared(view.densifyStats, Access::ShaderRead),
		    Declared(view.posOpacity, Access::ShaderRead),
		    Declared(view.logScale, Access::ShaderRead),
		    Declared(view.activeCount, Access::ShaderWrite),
		    Declared(m_histogram, Access::ShaderWrite),
		    Declared(m_flagsBuf, Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_classifyCloneSplit);
		list.pushRoot(root);
		list.dispatch(groupsStart, 1, 1);
		list.barrier(std::array{kComputeToCompute});
	}

	// 2. Execute clone & long-axis split, appending children up to capacity via atomic counter.
	{
		const std::array access{
		    Declared(m_flagsBuf, Access::ShaderRead),
		    Declared(view.activeCount, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.posOpacity, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.logScale, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.quat, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.shDC, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.shRest, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.adamGeom, Access::ShaderWrite),
		    Declared(view.adamShDC, Access::ShaderWrite),
		    Declared(view.adamShRest, Access::ShaderWrite),
		    Declared(view.densifyStats, Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_executeCloneSplit);
		list.pushRoot(root);
		list.dispatch(groupsStart, 1, 1);
		list.barrier(std::array{kComputeToCompute});
	}

	// 3. Compute hard-prune sentinels & optimizer-guided Fisher/Hessian scores across postCloneCount.
	{
		const std::array access{
		    Declared(view.activeCount, Access::ShaderRead),
		    Declared(view.posOpacity, Access::ShaderRead),
		    Declared(view.logScale, Access::ShaderRead),
		    Declared(view.quat, Access::ShaderRead),
		    Declared(view.shDC, Access::ShaderRead),
		    Declared(view.adamGeom, Access::ShaderRead),
		    Declared(m_flagsBuf, Access::ShaderRead),
		    Declared(m_pruneScores, Access::ShaderWrite),
		    Declared(m_histogram, Access::ShaderRead | Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_computePruneScores);
		list.pushRoot(root);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCopyWrite});
	}

	// 4. 3-pass 11+11+10-bit radix histogram quantile selection (100% GPU, zero CPU sort).
	constexpr std::array<uint32_t, 3> kShifts{21u, 10u, 0u};
	for (uint32_t passIdx = 0; passIdx < kShifts.size(); ++passIdx)
	{
		root.passShift = kShifts[passIdx];

		list.fillBuffer(m_histogram, 0, kHistogramBins * sizeof(uint32_t), 0);
		list.barrier(std::array{kCopyToCompute});

		const std::array histAccess{
		    Declared(m_pruneScores, Access::ShaderRead),
		    Declared(m_histogram, Access::ShaderRead | Access::ShaderWrite),
		};
		list.declareAccess(histAccess);
		list.setPipeline(m_quantileHistogram);
		list.pushRoot(root);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCompute});

		const std::array selAccess{
		    Declared(m_histogram, Access::ShaderRead | Access::ShaderWrite),
		};
		list.declareAccess(selAccess);
		list.setPipeline(m_quantileSelectBin);
		list.pushRoot(root);
		list.dispatch(1, 1, 1);
		list.barrier(std::array{passIdx + 1u < kShifts.size() ? kComputeToCopyWrite : kComputeToCompute});
	}

	// 5. Mark surviving splats (keep=1, prune=0) with exact tie-breaking at threshold.
	{
		const std::array access{
		    Declared(m_pruneScores, Access::ShaderRead),
		    Declared(m_histogram, Access::ShaderRead | Access::ShaderWrite),
		    Declared(m_flagsBuf, Access::ShaderWrite),
		    Declared(view.activeCount, Access::ShaderRead | Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_markPruneKeep);
		list.pushRoot(root);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCompute});
	}

	// 6. Collect dead hole indices in [0, keptCount) and surviving mover indices in [keptCount, postCount).
	{
		const std::array access{
		    Declared(m_histogram, Access::ShaderRead),
		    Declared(m_flagsBuf, Access::ShaderRead),
		    Declared(view.activeCount, Access::ShaderRead | Access::ShaderWrite),
		    Declared(m_remapA, Access::ShaderWrite),
		    Declared(m_remapB, Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_collectCompaction);
		list.pushRoot(root);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCompute});
	}

	// 7. Execute race-free in-place compaction (disjoint dst < keptCount <= src) and update activeCount[0].
	{
		const std::array access{
		    Declared(view.activeCount, Access::ShaderRead | Access::ShaderWrite),
		    Declared(m_remapA, Access::ShaderRead),
		    Declared(m_remapB, Access::ShaderRead),
		    Declared(view.posOpacity, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.logScale, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.quat, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.shDC, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.shRest, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.adamGeom, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.adamShDC, Access::ShaderRead | Access::ShaderWrite),
		    Declared(view.adamShRest, Access::ShaderRead | Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_executeCompaction);
		list.pushRoot(root);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCompute});
	}

	// 8. Reset densifyStats across [0, upperCount) for the next accumulation interval.
	{
		TrainDensifyRoot resetRoot = root;
		resetRoot.splatCount       = upperCount;
		const std::array access{
		    Declared(view.densifyStats, Access::ShaderWrite),
		};
		list.declareAccess(access);
		list.setPipeline(m_resetDensifyStats);
		list.pushRoot(resetRoot);
		list.dispatch(groupsUpper, 1, 1);
		list.barrier(std::array{kComputeToCopyRead});
	}

	// 9. Copy updated uint4 activeCount to host-readable readback buffer.
	list.copyBuffer(view.activeCount, 0, m_countReadback, 0, 4u * sizeof(uint32_t));
}

uint32_t TrainDensify::ReadUpdatedSplatCount(Device &device) const
{
	if (m_countReadback.bits == 0)
	{
		return 0;
	}
	uint32_t counts[4] = {};
	std::memcpy(counts, device.cpuPointer(m_countReadback), sizeof(counts));
	return counts[0];
}

void TrainDensify::RecordAdamTest(Device &device, CommandList &list, const TrainAdamTestRoot &root,
                                  Buffer paramsBuf, Buffer gradsBuf, Buffer momentsBuf)
{
	if (root.count == 0)
	{
		return;
	}
	const std::array access{
	    Declared(paramsBuf, Access::ShaderRead | Access::ShaderWrite),
	    Declared(gradsBuf, Access::ShaderRead),
	    Declared(momentsBuf, Access::ShaderRead | Access::ShaderWrite),
	};
	list.declareAccess(access);
	list.setPipeline(m_adamTest);
	list.pushRoot(root);
	list.dispatch(DivUp(root.count, kTrainGroupSize), 1, 1);
}

}        // namespace msplat::rojo::train
