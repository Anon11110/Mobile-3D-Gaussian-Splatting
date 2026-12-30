#include "train_forward.h"
#include "RojoShaders.h"
#include "compute_raster.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstring>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t TilesX(uint32_t width)
{
	return (width + kTrainSuperTileWidth - 1u) / kTrainSuperTileWidth;
}

constexpr uint32_t TilesY(uint32_t height)
{
	return (height + kTrainSuperTileHeight - 1u) / kTrainSuperTileHeight;
}

constexpr uint32_t TileBits(uint32_t tileCount)
{
	return tileCount <= 1u ? 1u : static_cast<uint32_t>(std::bit_width(tileCount - 1u));
}

// Mirrors trainDepthBits(tileCount) in shaders/slang/train/TrainPreprocess.slang:
//   tileCount <= 64    -> 10 depth bits (16-bit key, 2 passes)
//   tileCount <= 4096  -> 12 depth bits (24-bit key, 3 passes)
//   tileCount <= 65536 -> 16 depth bits (32-bit key, 4 passes)
constexpr uint32_t SortPasses(uint32_t tileCount)
{
	if (tileCount <= 64u)
	{
		return 2u;
	}
	if (tileCount <= 4096u)
	{
		return 3u;
	}
	return 4u;
}

constexpr uint32_t DepthBits(uint32_t tileCount)
{
	if (tileCount <= 64u)
	{
		return 10u;
	}
	if (tileCount <= 4096u)
	{
		return 12u;
	}
	if (tileCount <= 65536u)
	{
		return 16u;
	}
	return 32u - TileBits(tileCount);
}

constexpr GlobalBarrier kStepStart{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyRead | Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kFillToCompute{
    .srcStage  = Stage::Copy,
    .srcAccess = Access::CopyWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kCountToIndirect{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader | Stage::IndirectArgs,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite | Access::IndirectArgs};

ResourceAccess Read(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderRead};
}

ResourceAccess Write(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderWrite};
}

ResourceAccess ReadWrite(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderRead | Access::ShaderWrite};
}

template <class Handle>
void DestroyIfMade(Device &device, Handle &handle)
{
	if (handle.bits != 0)
	{
		device.destroy(handle);
		handle = {};
	}
}

}        // namespace

Result<TrainForward> TrainForward::Create(Device &device)
{
	TrainForward forward;

	Result<ShaderLibrary> preLib = device.loadShaderLibrary(embedded::kTrainPreprocessLibrary, "train preprocess");
	if (!preLib)
	{
		return std::unexpected(preLib.error());
	}
	Result<ShaderLibrary> fwdLib = device.loadShaderLibrary(embedded::kTrainForwardTileLibrary, "train forward tile");
	if (!fwdLib)
	{
		device.destroy(*preLib);
		return std::unexpected(fwdLib.error());
	}
	Result<ShaderLibrary> schedLib = device.loadShaderLibrary(ComputeRaster::TileScheduleLibrary(), "train tile schedule");
	if (!schedLib)
	{
		device.destroy(*fwdLib);
		device.destroy(*preLib);
		return std::unexpected(schedLib.error());
	}

	struct PipelineSpec
	{
		Pipeline     &dst;
		ShaderLibrary lib;
		const char   *entry;
	};
	const std::array specs{
	    PipelineSpec{forward.m_preprocess, *preLib, "trainPreprocess"},
	    PipelineSpec{forward.m_writeInstanceArgs, *preLib, "trainWriteInstanceArgs"},
	    PipelineSpec{forward.m_identifyRanges, *preLib, "trainIdentifyRanges"},
	    PipelineSpec{forward.m_tileHistogram, *schedLib, "tileHistogram"},
	    PipelineSpec{forward.m_tileScanReverse, *schedLib, "tileScanReverse"},
	    PipelineSpec{forward.m_tileScatter, *schedLib, "tileScatter"},
	    PipelineSpec{forward.m_clearOutput, *fwdLib, "trainClearOutput"},
	    PipelineSpec{forward.m_forwardTile, *fwdLib, "trainForwardTile"},
	};

	Result<void> status;
	for (const PipelineSpec &spec : specs)
	{
		Result<Pipeline> created = device.createPipeline(ComputePipelineDesc{.compute = {spec.lib, spec.entry}, .label = spec.entry});
		if (!created)
		{
			status = std::unexpected(created.error());
			break;
		}
		spec.dst = *created;
	}

	device.destroy(*schedLib);
	device.destroy(*fwdLib);
	device.destroy(*preLib);

	if (!status)
	{
		forward.Destroy(device);
		return std::unexpected(status.error());
	}
	return forward;
}

void TrainForward::Destroy(Device &device)
{
	for (Pipeline *pipeline : {&m_preprocess, &m_writeInstanceArgs, &m_identifyRanges,
	                           &m_tileHistogram, &m_tileScanReverse, &m_tileScatter,
	                           &m_clearOutput, &m_forwardTile})
	{
		DestroyIfMade(device, *pipeline);
	}
}

void TrainForward::Record(Device &device, CommandList &list, TrainBuffers &buffers,
                          const TrainCamera &camera, const TrainForwardParams &params)
{
	assert(camera.width > 0 && camera.height > 0);
	assert(uint64_t(camera.width) * camera.height <= buffers.MaxPixels());
	assert(buffers.ActiveSplats() <= buffers.MaxSplats());

	const uint32_t splatCount = buffers.ActiveSplats();
	const uint32_t tilesX     = TilesX(camera.width);
	const uint32_t tilesY     = TilesY(camera.height);
	const uint32_t tileCount  = tilesX * tilesY;
	assert(tileCount <= buffers.MaxTiles());
	const uint32_t sortPasses   = SortPasses(tileCount);
	const uint32_t depthBits    = DepthBits(tileCount);
	const bool     useUncappedT = params.uncappedEllipseT || (buffers.DebugGrads().bits != 0);
	const float    compactMult  = useUncappedT ? 1.0f : (params.compactBoxMult > 0.0f ? params.compactBoxMult : 1.0f);

	// 1. Reset instance counter, tile ranges (-1), and schedule histogram (0).
	list.barrier(std::array{kStepStart});
	list.fillBuffer(buffers.InstanceCounter(), 0, sizeof(uint32_t), 0);
	list.fillBuffer(buffers.TileRanges(), 0, uint64_t(tileCount) * 2 * sizeof(int32_t), 0xFFFFFFFFu);
	list.fillBuffer(buffers.ScheduleHist(), 0, kScheduleBins * sizeof(uint32_t), 0);
	list.barrier(std::array{kFillToCompute});

	// 2. Preprocess: project unconstrained FP32 SoA splats -> TrainGaussian2D + 32x16 super-tile pairs with 4-bit subMask.
	if (params.emitScopes)
	{
		list.beginScope("train preprocess");
	}
	TrainPreprocessRoot preRoot{
	    .posOpacity         = device.address(buffers.PosOpacity()),
	    .logScale           = device.address(buffers.LogScale()),
	    .quat               = device.address(buffers.Quat()),
	    .shDC               = device.address(buffers.ShDC()),
	    .shRest             = device.address(buffers.ShRest()),
	    .gaussians          = device.address(buffers.Gaussians()),
	    .pairs              = device.address(buffers.Sorter().Pairs()),
	    .counter            = device.address(buffers.InstanceCounter()),
	    .splatCount         = splatCount,
	    .capacity           = buffers.TileInstanceCapacity(),
	    .activeShDegree     = std::min(params.activeShDegree, 3u),
	    .depthBits          = depthBits,
	    .viewport           = {static_cast<float>(camera.width), static_cast<float>(camera.height)},
	    .focal              = {camera.focal[0], camera.focal[1]},
	    .tileCount          = {tilesX, tilesY},
	    .enableSplatFilter  = params.enableSplatFilter,
	    .alphaCullThreshold = params.alphaCullThreshold,
	    .maxSplatRadius     = params.maxSplatRadius,
	    .depthScale         = kTrainDepthScale,
	    .minLogScale        = params.minLogScale,
	    .maxLogScale        = params.maxLogScale,
	    .compactBoxMult     = compactMult,
	    .preFlags           = useUncappedT ? kTrainPreFlagUncappedT : 0u};
	std::memcpy(preRoot.view, camera.view, sizeof(preRoot.view));
	std::memcpy(preRoot.projection, camera.projection, sizeof(preRoot.projection));
	std::memcpy(preRoot.cameraPos, camera.cameraPos, sizeof(preRoot.cameraPos));

	list.setPipeline(m_preprocess);
	list.pushRoot(preRoot);
	list.declareAccess(std::array{
	    Read(buffers.PosOpacity()), Read(buffers.LogScale()), Read(buffers.Quat()),
	    Read(buffers.ShDC()), Read(buffers.ShRest()),
	    Write(buffers.Gaussians()), Write(buffers.Sorter().Pairs()), ReadWrite(buffers.InstanceCounter())});
	list.dispatch((std::max(splatCount, 1u) + kTrainGroupSize - 1u) / kTrainGroupSize, 1, 1);
	list.barrier(std::array{kComputeToCompute});

	// 3. Clamp total instances to capacity and emit indirect args for identifyRanges.
	const Buffer countBuf = buffers.Sorter().Count();
	list.setPipeline(m_writeInstanceArgs);
	list.pushRoot(TrainInstanceArgsRoot{
	    .counter  = device.address(buffers.InstanceCounter()),
	    .count    = device.address(countBuf),
	    .groups   = device.address(buffers.InstanceArgs()),
	    .capacity = buffers.TileInstanceCapacity()});
	list.declareAccess(std::array{Read(buffers.InstanceCounter()), Write(countBuf), Write(buffers.InstanceArgs())});
	list.dispatch(1, 1, 1);
	if (params.emitScopes)
	{
		list.endScope();
	}
	list.barrier(std::array{kCountToIndirect});

	// 4. Sort (tileId << depthBits) | quantizedDepth pairs nearest-first within each 32x16 super-tile (2/3/4 passes).
	if (params.emitScopes)
	{
		list.beginScope("train sort");
	}
	buffers.Sorter().RecordPairs(device, list, sortPasses);
	if (params.emitScopes)
	{
		list.endScope();
	}
	list.barrier(std::array{kComputeToCompute});

	// 5. Identify per-tile [first, end) ranges and compact (subMask << 28 | splatIdx) into ScratchPairs().
	if (params.emitScopes)
	{
		list.beginScope("train tileRanges");
	}
	const Buffer sortedPairs  = buffers.Sorter().SortedPairs();
	const Buffer sortedSplats = buffers.Sorter().ScratchPairs();
	list.setPipeline(m_identifyRanges);
	list.pushRoot(TrainRangesRoot{
	    .sortedPairs  = device.address(sortedPairs),
	    .sortedSplats = device.address(sortedSplats),
	    .count        = device.address(countBuf),
	    .ranges       = device.address(buffers.TileRanges()),
	    .tileCount    = tileCount,
	    .depthBits    = depthBits});
	list.declareAccess(std::array{Read(sortedPairs), Read(countBuf), Write(buffers.TileRanges()), Write(sortedSplats)});
	list.dispatchIndirect(device.address(buffers.InstanceArgs()));
	list.barrier(std::array{kComputeToCompute});

	// 6. Heavy-first active-tile schedule (reusing ComputeRaster's TileSchedule.slang).
	const TrainTileScheduleRoot schedRoot{
	    .ranges    = device.address(buffers.TileRanges()),
	    .histogram = device.address(buffers.ScheduleHist()),
	    .tileOrder = device.address(buffers.TileOrder()),
	    .tileArgs  = device.address(buffers.TileArgs()),
	    .tileCount = tileCount};
	const uint32_t tileGroups = (tileCount + kTrainGroupSize - 1u) / kTrainGroupSize;

	list.setPipeline(m_tileHistogram);
	list.pushRoot(schedRoot);
	list.declareAccess(std::array{Read(buffers.TileRanges()), ReadWrite(buffers.ScheduleHist())});
	list.dispatch(tileGroups, 1, 1);
	list.barrier(std::array{kComputeToCompute});

	list.setPipeline(m_tileScanReverse);
	list.pushRoot(schedRoot);
	list.declareAccess(std::array{ReadWrite(buffers.ScheduleHist()), Write(buffers.TileArgs())});
	list.dispatch(1, 1, 1);
	list.barrier(std::array{kComputeToCompute});

	list.setPipeline(m_tileScatter);
	list.pushRoot(schedRoot);
	list.declareAccess(std::array{Read(buffers.TileRanges()), ReadWrite(buffers.ScheduleHist()), Write(buffers.TileOrder())});
	list.dispatch(tileGroups, 1, 1);
	if (params.emitScopes)
	{
		list.endScope();
	}

	// 7. Clear outColor to (bgColor, 1.0) and pixelLastContrib to 0 so skipped empty tiles are exact.
	if (params.emitScopes)
	{
		list.beginScope("train forward");
	}
	const TrainForwardRoot fwdRoot{
	    .gaussians        = device.address(buffers.Gaussians()),
	    .sortedSplats     = device.address(sortedSplats),
	    .tileRanges       = device.address(buffers.TileRanges()),
	    .tileOrder        = device.address(buffers.TileOrder()),
	    .tileArgs         = device.address(buffers.TileArgs()),
	    .outColor         = device.address(buffers.OutColor()),
	    .pixelLastContrib = device.address(buffers.PixelLastContrib()),
	    .size             = {camera.width, camera.height},
	    .bgColor          = {params.bgColor[0], params.bgColor[1], params.bgColor[2], 0.0f},
	    .tilesX           = tilesX,
	    .tilesY           = tilesY,
	    .flags            = 0u};

	list.setPipeline(m_clearOutput);
	list.pushRoot(fwdRoot);
	list.declareAccess(std::array{Write(buffers.OutColor()), Write(buffers.PixelLastContrib())});
	list.dispatch(tilesX, tilesY, 1);

	list.barrier(std::array{kCountToIndirect});

	// 8. Differentiable 32x16 super-tile forward rasterization (indirect over active super-tiles).
	list.setPipeline(m_forwardTile);
	list.pushRoot(fwdRoot);
	list.declareAccess(std::array{
	    Read(buffers.Gaussians()), Read(sortedSplats), Read(buffers.TileRanges()),
	    Read(buffers.TileOrder()), Read(buffers.TileArgs()),
	    Write(buffers.OutColor()), Write(buffers.PixelLastContrib())});
	list.dispatchIndirect(device.address(buffers.TileArgs()));
	if (params.emitScopes)
	{
		list.endScope();
	}
}

}        // namespace msplat::rojo::train
