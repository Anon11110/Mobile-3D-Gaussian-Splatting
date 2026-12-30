#include "train_backward.h"
#include "RojoShaders.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <vector>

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

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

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

Result<TrainBackward> TrainBackward::Create(Device &device, const TrainBackwardOptions &options)
{
	TrainBackward backward;
	// TrainBackwardTileWave is wave-size-agnostic across all RojoRHI wave sizes (Wave4..Wave128 and partial waves),
	// so it runs barrier-free on Metal 4 (minWaveSize=4, maxWaveSize=64; runtime 32 on Apple Silicon), Vulkan, and D3D12.
	const Capabilities &caps = device.capabilities();
	backward.m_useWaveOps    = caps.waveOps && caps.limits.minWaveSize > 0u && !options.forceNoWaveOps;

	Result<ShaderLibrary> tileLib = backward.m_useWaveOps ?
	                                    device.loadShaderLibrary(embedded::kTrainBackwardTileWaveLibrary, "train backward tile wave") :
	                                    device.loadShaderLibrary(embedded::kTrainBackwardTilePortableLibrary, "train backward tile portable");
	if (!tileLib)
	{
		return std::unexpected(tileLib.error());
	}

	Result<ShaderLibrary> stepLib = device.loadShaderLibrary(embedded::kTrainBackwardStepLibrary, "train backward step");
	if (!stepLib)
	{
		device.destroy(*tileLib);
		return std::unexpected(stepLib.error());
	}

	const char      *tileEntry = backward.m_useWaveOps ? "trainBackwardTileWave" : "trainBackwardTilePortable";
	Result<Pipeline> tilePipe  = device.createPipeline(ComputePipelineDesc{.compute = {*tileLib, tileEntry}, .label = tileEntry});
	Result<Pipeline> stepPipe;
	if (tilePipe)
	{
		backward.m_backwardTile = *tilePipe;
		stepPipe                = device.createPipeline(ComputePipelineDesc{.compute = {*stepLib, "trainBackwardStep"}, .label = "trainBackwardStep"});
		if (stepPipe)
		{
			backward.m_backwardStep = *stepPipe;
		}
	}

	device.destroy(*stepLib);
	device.destroy(*tileLib);

	if (!tilePipe)
	{
		backward.Destroy(device);
		return std::unexpected(tilePipe.error());
	}
	if (!stepPipe)
	{
		backward.Destroy(device);
		return std::unexpected(stepPipe.error());
	}
	return backward;
}

void TrainBackward::Destroy(Device &device)
{
	DestroyIfMade(device, m_backwardTile);
	DestroyIfMade(device, m_backwardStep);
	m_useWaveOps = false;
}

void TrainBackward::Record(Device &device, CommandList &list, TrainBuffers &buffers,
                           const TrainCamera &camera, const TrainStepParams &params)
{
	assert(camera.width > 0 && camera.height > 0);
	assert(buffers.ActiveSplats() <= buffers.MaxSplats());

	const uint32_t splatCount = buffers.ActiveSplats();
	const uint32_t tilesX     = TilesX(camera.width);
	const uint32_t tilesY     = TilesY(camera.height);
	const uint32_t tileCount  = tilesX * tilesY;
	const uint64_t gradBytes  = uint64_t(std::max(splatCount, 1u)) * kGrad2DStride * sizeof(int32_t);

	// 1. Zero fixed-point grad2D buffer before tile scatter.
	if (params.emitScopes)
	{
		list.beginScope("train backwardTile");
	}
	list.barrier(std::array{kBeforeZeroGrad});
	list.fillBuffer(buffers.Grad2D(), 0, gradBytes, 0);
	list.barrier(std::array{kBeforeBackwardTile});

	// 2. Reverse-order 32x16 super-tile backward rasterizer -> dimensionless Cholesky (u, v) moments in grad2D.
	// Resolution-adaptive fixed-point scaling: because photometric loss normalizes by 1/(W*H), per-tile
	// sums shrink linearly with pixel count while keeping tileClamp * gradScale <= 2^24 (int32 wrap-safe).
	const Buffer sortedSplats = buffers.Sorter().ScratchPairs();
	float        gradScale    = params.gradScale > 0.0f ? params.gradScale : kDefaultGradScale;
	float        tileClamp    = params.tileGradClamp > 0.0f ? params.tileGradClamp : kDefaultTileClamp;
	if (params.gradScale == kDefaultGradScale && params.tileGradClamp == kDefaultTileClamp)
	{
		const float pixels = static_cast<float>(camera.width) * static_cast<float>(camera.height);
		const float boost  = std::clamp(pixels / 4096.0f, 1.0f, 64.0f);
		gradScale *= boost;
		// Each 32x16 super-tile scatters 4 sub-tiles clamped at 0.25 * tileClamp each. On small targets, allow up to
		// 4x the base clamp while keeping full-screen worst-case int32 sum <= 2^29; on large targets keep the exact
		// 512-sub-tile wrap-safe cap (subClamp * gradScale = 2^22).
		const float baseClamp           = kDefaultTileClamp / boost;
		const float safeFullScreenClamp = (536870912.0f / gradScale) / std::max(static_cast<float>(tileCount), 1.0f);
		tileClamp                       = std::clamp(safeFullScreenClamp, baseClamp, 4.0f * baseClamp);
	}

	const TrainBackwardTileRoot tileRoot{
	    .gaussians        = device.address(buffers.Gaussians()),
	    .sortedSplats     = device.address(sortedSplats),
	    .tileRanges       = device.address(buffers.TileRanges()),
	    .tileOrder        = device.address(buffers.TileOrder()),
	    .tileArgs         = device.address(buffers.TileArgs()),
	    .outColor         = device.address(buffers.OutColor()),
	    .pixelLastContrib = device.address(buffers.PixelLastContrib()),
	    .dL_dPixels       = device.address(buffers.DL_DPixels()),
	    .grad2D           = device.address(buffers.Grad2D()),
	    .size             = {camera.width, camera.height},
	    .bgColor          = {params.bgColor[0], params.bgColor[1], params.bgColor[2], 0.0f},
	    .tilesX           = tilesX,
	    .gradScale        = gradScale,
	    .tileGradClamp    = tileClamp,
	    .flags            = params.accumDensify ? 0u : 1u};

	list.setPipeline(m_backwardTile);
	list.pushRoot(tileRoot);
	list.declareAccess(std::array{
	    Read(buffers.Gaussians()), Read(sortedSplats), Read(buffers.TileRanges()),
	    Read(buffers.TileOrder()), Read(buffers.TileArgs()),
	    Read(buffers.OutColor()), Read(buffers.PixelLastContrib()), Read(buffers.DL_DPixels()),
	    ReadWrite(buffers.Grad2D())});
	list.dispatchIndirect(device.address(buffers.TileArgs()));
	if (params.emitScopes)
	{
		list.endScope();
	}
	list.barrier(std::array{kComputeToCompute});

	// 3. Atomic-free per-splat backward projection + SH backward + fused sparse FP16 Adam step.
	if (params.emitScopes)
	{
		list.beginScope("train backwardStep");
	}
	const bool hasDebugGrads = buffers.DebugGrads().bits != 0;
	const bool dumpGrads     = params.dumpDebugGrads && hasDebugGrads;
	uint32_t   stepFlags     = 0u;
	if (params.skipAdam)
	{
		stepFlags |= kTrainBwdFlagSkipAdam;
	}
	if (params.accumDensify)
	{
		stepFlags |= kTrainBwdFlagAccumDensify;
	}
	if (params.enableReg)
	{
		stepFlags |= kTrainBwdFlagEnableReg;
	}
	if (dumpGrads)
	{
		stepFlags |= kTrainBwdFlagDumpGrads;
	}

	TrainBackwardStepRoot stepRoot{
	    .posOpacity         = device.address(buffers.PosOpacity()),
	    .logScale           = device.address(buffers.LogScale()),
	    .quat               = device.address(buffers.Quat()),
	    .shDC               = device.address(buffers.ShDC()),
	    .shRest             = device.address(buffers.ShRest()),
	    .gaussians          = device.address(buffers.Gaussians()),
	    .grad2D             = device.address(buffers.Grad2D()),
	    .densifyStats       = device.address(buffers.DensifyStats()),
	    .adamGeom           = device.address(buffers.AdamGeom()),
	    .adamShDC           = device.address(buffers.AdamShDC()),
	    .adamShRest         = device.address(buffers.AdamShRest()),
	    .debugGrads         = dumpGrads ? device.address(buffers.DebugGrads()) : Addr{},
	    .viewport           = {static_cast<float>(camera.width), static_cast<float>(camera.height)},
	    .focal              = {camera.focal[0], camera.focal[1]},
	    .splatCount         = splatCount,
	    .activeShDegree     = std::min(params.activeShDegree, 3u),
	    .enableSplatFilter  = params.enableSplatFilter,
	    .flags              = stepFlags,
	    .invGradScale       = 1.0f / gradScale,
	    .lrPos              = params.lrPos,
	    .lrOpacity          = params.lrOpacity,
	    .lrScale            = params.lrScale,
	    .lrQuat             = params.lrQuat,
	    .lrShDC             = params.lrShDC,
	    .lrShRest           = params.lrShRest,
	    .beta1              = params.beta1,
	    .beta2              = params.beta2,
	    .eps                = params.eps,
	    .opacityRegWeight   = params.opacityRegWeight,
	    .scaleRegWeight     = params.scaleRegWeight,
	    .minLogScale        = params.minLogScale,
	    .maxLogScale        = params.maxLogScale,
	    .ndcGradScaleX      = 0.5f * static_cast<float>(camera.width),
	    .ndcGradScaleY      = 0.5f * static_cast<float>(camera.height),
	    .globalStep         = params.globalStep,
	    .flatScaleRegWeight = params.flatScaleRegWeight,
	    .flatScaleMin       = params.flatScaleMin};
	std::memcpy(stepRoot.view, camera.view, sizeof(stepRoot.view));
	std::memcpy(stepRoot.cameraPos, camera.cameraPos, sizeof(stepRoot.cameraPos));

	list.setPipeline(m_backwardStep);
	list.pushRoot(stepRoot);
	if (dumpGrads)
	{
		list.declareAccess(std::array{
		    Read(buffers.Gaussians()), Read(buffers.Grad2D()),
		    ReadWrite(buffers.PosOpacity()), ReadWrite(buffers.LogScale()), ReadWrite(buffers.Quat()),
		    ReadWrite(buffers.ShDC()), ReadWrite(buffers.ShRest()),
		    ReadWrite(buffers.DensifyStats()),
		    ReadWrite(buffers.AdamGeom()), ReadWrite(buffers.AdamShDC()), ReadWrite(buffers.AdamShRest()),
		    Write(buffers.DebugGrads())});
	}
	else
	{
		list.declareAccess(std::array{
		    Read(buffers.Gaussians()), Read(buffers.Grad2D()),
		    ReadWrite(buffers.PosOpacity()), ReadWrite(buffers.LogScale()), ReadWrite(buffers.Quat()),
		    ReadWrite(buffers.ShDC()), ReadWrite(buffers.ShRest()),
		    ReadWrite(buffers.DensifyStats()),
		    ReadWrite(buffers.AdamGeom()), ReadWrite(buffers.AdamShDC()), ReadWrite(buffers.AdamShRest())});
	}
	list.dispatch((std::max(splatCount, 1u) + kTrainGroupSize - 1u) / kTrainGroupSize, 1, 1);
	if (params.emitScopes)
	{
		list.endScope();
	}
}

}        // namespace msplat::rojo::train
