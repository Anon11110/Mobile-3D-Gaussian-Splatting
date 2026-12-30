#include "compute_raster.h"
#include "RojoShaders.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <format>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t kGroupSize           = 256;         // numthreads of the splat, instance, and schedule entries
constexpr uint32_t kScheduleBins        = 256;         // Log-linear splat-count bins in TileSchedule.slang
constexpr uint32_t kMax24BitTiles       = 4096;        // Up to 1080p (4080 super-tiles): 12 tile bits + 12 depth bits = 3-pass sort
constexpr uint32_t kMaxDispatchGroups1D = 65'535;
constexpr uint64_t kStatsByteOffset     = 16;                                                          // 16-byte aligned stats region inside m_counter & m_readbacks
constexpr uint64_t kGpuStatsCount       = 6;                                                           // visibleSplats, shEvalSplats, occludedSplats, foveatedTiles[0..2]
constexpr uint64_t kCounterBufferBytes  = kStatsByteOffset + kGpuStatsCount * sizeof(uint32_t);        // 40 B: [0]=counter, [16..39]=uint32_t[6] GPU stats
constexpr uint64_t kReadbackMetaOffset  = kStatsByteOffset + ComputeRaster::kStatsBytes;               // 48 B: CPU-written frame metadata [totalTiles, sortPasses, outputBpp, capacity]
constexpr uint64_t kReadbackSlotBytes   = kReadbackMetaOffset + 4 * sizeof(uint32_t);                  // 64 B per async ring slot

constexpr uint32_t kPreprocessFlagDepthOcclusion = 1u << 0;
constexpr uint32_t kPreprocessFlagCounters       = 1u << 1;

constexpr uint32_t kTileScheduleFlagAppendEmpty = 1u << 0;

constexpr uint32_t kRasterFlagFoveationVis = 1u << 0;
constexpr uint32_t kRasterFlagDepthTest    = 1u << 1;
constexpr uint32_t kRasterFlagCounters     = 1u << 2;

// Layout of the 6 GPU-written uint32_t words at byte offset kStatsByteOffset inside m_counter and m_readbacks[slot].
constexpr uint32_t kStatVisibleSplats  = 0;
constexpr uint32_t kStatShEvalSplats   = 1;
constexpr uint32_t kStatOccludedSplats = 2;
constexpr uint32_t kStatFoveated0      = 3;
constexpr uint32_t kStatFoveated1      = 4;
constexpr uint32_t kStatFoveated2      = 5;

// Matches PreprocessRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) PreprocessRoot
{
	Addr     positions;
	Addr     quatScale;
	Addr     colors;
	Addr     shRest;
	Addr     modelMatrices;
	Addr     gaussians;
	Addr     pairs;
	Addr     counter;
	Addr     tileMaxDepth;
	Addr     stats;
	uint32_t splatCount;
	uint32_t capacity;
	uint32_t enableSplatFilter;
	uint32_t depthBits;
	float    view[16];
	float    projection[16];
	float    cameraPos[4];
	float    viewport[2];
	float    focal[2];
	uint32_t tileCount[2];
	float    splatScale;
	float    alphaCullThreshold;
	float    maxSplatRadius;
	float    depthScale;
	float    shLodPixels      = 0.0f;
	float    ellipseTightness = 1.0f;
	uint32_t preFlags         = 0u;
	uint32_t pad[3]           = {};
};
static_assert(sizeof(PreprocessRoot) == 304);
static_assert(offsetof(PreprocessRoot, tileMaxDepth) == 64);
static_assert(offsetof(PreprocessRoot, stats) == 72);
static_assert(offsetof(PreprocessRoot, splatCount) == 80);
static_assert(offsetof(PreprocessRoot, enableSplatFilter) == 88);
static_assert(offsetof(PreprocessRoot, depthBits) == 92);
static_assert(offsetof(PreprocessRoot, view) == 96);
static_assert(offsetof(PreprocessRoot, cameraPos) == 224);
static_assert(offsetof(PreprocessRoot, tileCount) == 256);
static_assert(offsetof(PreprocessRoot, depthScale) == 276);
static_assert(offsetof(PreprocessRoot, shLodPixels) == 280);
static_assert(offsetof(PreprocessRoot, ellipseTightness) == 284);
static_assert(offsetof(PreprocessRoot, preFlags) == 288);

// Matches InstanceArgsRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) InstanceArgsRoot
{
	Addr     counter;
	Addr     count;
	Addr     groups;
	uint32_t capacity;
	uint32_t pad = 0;
};
static_assert(sizeof(InstanceArgsRoot) == 32);
static_assert(offsetof(InstanceArgsRoot, capacity) == 24);

// Matches RangesRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) RangesRoot
{
	Addr     sortedPairs;
	Addr     sortedSplats;
	Addr     count;
	Addr     ranges;
	uint32_t tileCount;
	uint32_t depthBits;
	uint32_t pad[2] = {};
};
static_assert(sizeof(RangesRoot) == 48);
static_assert(offsetof(RangesRoot, sortedSplats) == 8);
static_assert(offsetof(RangesRoot, tileCount) == 32);
static_assert(offsetof(RangesRoot, depthBits) == 36);

// Matches TileScheduleRoot in shaders/slang/TileSchedule.slang.
struct alignas(16) TileScheduleRoot
{
	Addr     ranges;
	Addr     histogram;
	Addr     tileOrder;
	Addr     tileArgs;
	uint32_t tileCount;
	uint32_t flags  = 0u;
	uint32_t pad[2] = {};
};
static_assert(sizeof(TileScheduleRoot) == 48);
static_assert(offsetof(TileScheduleRoot, tileCount) == 32);
static_assert(offsetof(TileScheduleRoot, flags) == 36);

// Matches RasterRoot in shaders/slang/ComputeRasterTileFp{16,32}.slang.
struct alignas(16) RasterRoot
{
	Addr     gaussians;
	Addr     sortedSplats;
	Addr     ranges;
	Addr     tileOrder;
	Addr     tileArgs;
	Addr     stats;
	float    depthUnproject[4];
	float    foveaCenter[2];
	float    foveaInnerRadius;
	float    foveaOuterRadius;
	float    stopTransmittance;
	float    minLog2Alpha;
	uint32_t size[2];
	uint32_t tilesX;
	uint32_t tileCount;
	uint32_t dispatchGroupsX;
	uint32_t output;
	uint32_t depthView;
	uint32_t rasterFlags;
	uint32_t pad[2] = {};
};
static_assert(sizeof(RasterRoot) == 128);
static_assert(offsetof(RasterRoot, stats) == 40);
static_assert(offsetof(RasterRoot, depthUnproject) == 48);
static_assert(offsetof(RasterRoot, foveaCenter) == 64);
static_assert(offsetof(RasterRoot, stopTransmittance) == 80);
static_assert(offsetof(RasterRoot, size) == 88);
static_assert(offsetof(RasterRoot, tilesX) == 96);
static_assert(offsetof(RasterRoot, tileCount) == 100);
static_assert(offsetof(RasterRoot, dispatchGroupsX) == 104);
static_assert(offsetof(RasterRoot, output) == 108);
static_assert(offsetof(RasterRoot, depthView) == 112);
static_assert(offsetof(RasterRoot, rasterFlags) == 116);

// Matches CompositeRoot in shaders/slang/ComputeRasterComposite.slang.
struct alignas(16) CompositeRoot
{
	uint32_t output;
	uint32_t pad[3] = {};
};
static_assert(sizeof(CompositeRoot) == 16);

constexpr uint32_t TilesX(uint32_t width)
{
	return (width + ComputeRaster::kTileWidth - 1) / ComputeRaster::kTileWidth;
}

constexpr uint32_t TilesY(uint32_t height)
{
	return (height + ComputeRaster::kTileHeight - 1) / ComputeRaster::kTileHeight;
}

constexpr uint32_t OutputBytesPerPixel(Format format)
{
	return format == Format::RGBA16Float ? 8u : 4u;
}

// Earlier frames' last uses of the buffers, before this frame fills and writes them.
constexpr GlobalBarrier kFrameStart{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyRead | Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};
// Between a fill and the dispatches that see it.
constexpr GlobalBarrier kFillToCompute{
    .srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// The instance counter is read by a dispatch and by a copy.
constexpr GlobalBarrier kPreprocessToCount{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader | Stage::Copy, .dstAccess = Access::ShaderRead | Access::ShaderWrite | Access::CopyRead};
// The count is read by shaders, and the group counts by the indirect dispatches.
constexpr GlobalBarrier kCountToSort{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs};
// Between a sort and a pass that reads its output, and between that pass and the next sort, which writes
// over what was read.
constexpr GlobalBarrier kComputeToCompute{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// Between compute stats writes and readback copies at the end of Rasterize.
constexpr GlobalBarrier kComputeToCopy{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead};

// The dispatches reach their buffers through Addr, so the validation tracker only sees what is declared.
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

Result<void> CreateBuffer(Device &device, Buffer &buffer, const BufferDesc &desc)
{
	Result<Buffer> created = device.createBuffer(desc);
	if (!created)
	{
		return std::unexpected(created.error());
	}
	buffer = *created;
	return {};
}

// A pass that failed part way through holds null handles, which must not be destroyed
template <class Handle>
void DestroyIfMade(Device &device, Handle &handle)
{
	if (handle.bits != 0)
	{
		device.destroy(handle);
		handle = {};
	}
}

void RecordPreprocessDispatch(Device &device, CommandList &list, Pipeline pipeline, const SplatInputs &inputs,
                              const SplatFrame &frame, Extent2D extent, const TileInstances &outputs,
                              uint32_t depthBits, uint64_t counterFillBytes,
                              const ComputeRasterDepthInput *depth, Addr statsAddr, bool enableCounters)
{
	const uint32_t tilesX   = TilesX(extent.width);
	const uint32_t tilesY   = TilesY(extent.height);
	const bool     useDepth = depth != nullptr && depth->enabled && depth->tileMaxDepth.bits != 0;
	uint32_t       preFlags = 0u;
	if (useDepth)
	{
		preFlags |= kPreprocessFlagDepthOcclusion;
	}
	if (enableCounters)
	{
		preFlags |= kPreprocessFlagCounters;
	}

	list.fillBuffer(outputs.counter, 0, counterFillBytes, 0);
	list.barrier(std::array{kFillToCompute});

	PreprocessRoot root{
	    .positions          = inputs.positions,
	    .quatScale          = inputs.quatScale,
	    .colors             = inputs.colors,
	    .shRest             = inputs.shRest,
	    .modelMatrices      = inputs.modelMatrices,
	    .gaussians          = device.address(outputs.gaussians),
	    .pairs              = device.address(outputs.pairs),
	    .counter            = device.address(outputs.counter),
	    .tileMaxDepth       = useDepth ? device.address(depth->tileMaxDepth) : Addr{},
	    .stats              = enableCounters ? statsAddr : Addr{},
	    .splatCount         = inputs.count,
	    .capacity           = outputs.capacity,
	    .enableSplatFilter  = frame.enableSplatFilter,
	    .depthBits          = depthBits,
	    .tileCount          = {tilesX, tilesY},
	    .splatScale         = frame.splatScale,
	    .alphaCullThreshold = frame.alphaCullThreshold,
	    .maxSplatRadius     = frame.maxSplatRadius,
	    .depthScale         = ComputeRaster::kDepthScale,
	    .shLodPixels        = frame.shLodPixels,
	    .ellipseTightness   = frame.ellipseTightness,
	    .preFlags           = preFlags};
	std::memcpy(root.view, frame.view, sizeof(root.view));
	std::memcpy(root.projection, frame.projection, sizeof(root.projection));
	std::memcpy(root.cameraPos, frame.cameraPos, sizeof(root.cameraPos));
	std::memcpy(root.viewport, frame.viewport, sizeof(root.viewport));
	std::memcpy(root.focal, frame.focal, sizeof(root.focal));

	list.setPipeline(pipeline);
	list.pushRoot(root);
	if (useDepth)
	{
		const std::array accesses{Write(outputs.gaussians), Write(outputs.pairs), ReadWrite(outputs.counter),
		                          Read(depth->tileMaxDepth)};
		list.declareAccess(accesses);
	}
	else
	{
		const std::array accesses{Write(outputs.gaussians), Write(outputs.pairs), ReadWrite(outputs.counter)};
		list.declareAccess(accesses);
	}
	// At least one group, so that every output is last written by a compute shader
	list.dispatch((std::max(inputs.count, 1u) - 1) / kGroupSize + 1, 1, 1);
}

}        // namespace

uint32_t ComputeRaster::MaxSplats(const Device &device)
{
	// The projected splats are no larger per splat than what SplatPrecompute reaches at degree 0, and
	// pair.y reserves bits [31:28] for the 4-bit 16x8 sub-tile overlap mask.
	return std::min(SplatPrecompute::MaxSplats(device, 0), kMaxSplats);
}

uint32_t ComputeRaster::MaxTileInstances(const Limits &limits)
{
	// One group of the instance passes takes kGroupSize of them, and the sorter's pairs are the largest
	// buffer per instance, reached through one address.
	const uint64_t dispatched = uint64_t(limits.maxDispatchGroups) * kGroupSize;
	const uint64_t addressed  = std::min(limits.maxAddrOffset, limits.maxBufferSize) / (2 * sizeof(uint32_t));
	return static_cast<uint32_t>(std::min<uint64_t>({dispatched, addressed, kMaxTileInstances}));
}

Result<ComputeRaster> ComputeRaster::Create(Device &device, Format targetFormat, uint32_t maxSplats, const ComputeRasterSettings &settings)
{
	const uint32_t limit = MaxSplats(device);
	if (maxSplats > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("compute raster: {} splats exceed the device's limit of {}", maxSplats, limit)});
	}

	ComputeRaster raster;
	raster.m_maxSplats    = maxSplats;
	raster.m_settings     = settings;
	raster.m_outputFormat = settings.hdrOutput ? Format::RGBA16Float : Format::RGBA8Unorm;
	if (Result<void> created = raster.CreateResources(device, targetFormat); !created)
	{
		raster.Destroy(device);
		return std::unexpected(created.error());
	}
	return raster;
}

Result<void> ComputeRaster::CreateResources(Device &device, Format targetFormat)
{
	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kComputeRasterLibrary, "compute raster");
	if (!library)
	{
		return std::unexpected(library.error());
	}

	m_useFp16                         = device.capabilities().float16 && !m_settings.forceFp32;
	Result<ShaderLibrary> tileLibrary = m_useFp16 ?
	                                        device.loadShaderLibrary(embedded::kComputeRasterTileFp16Library, "compute raster tile fp16") :
	                                        device.loadShaderLibrary(embedded::kComputeRasterTileFp32Library, "compute raster tile fp32");
	if (!tileLibrary)
	{
		device.destroy(*library);
		return std::unexpected(tileLibrary.error());
	}

	Result<ShaderLibrary> scheduleLibrary = device.loadShaderLibrary(embedded::kTileScheduleLibrary, "tile schedule");
	if (!scheduleLibrary)
	{
		device.destroy(*tileLibrary);
		device.destroy(*library);
		return std::unexpected(scheduleLibrary.error());
	}

	Result<ShaderLibrary> composition = device.loadShaderLibrary(embedded::kComputeRasterCompositeLibrary, "compute raster composite");
	if (!composition)
	{
		device.destroy(*scheduleLibrary);
		device.destroy(*tileLibrary);
		device.destroy(*library);
		return std::unexpected(composition.error());
	}

	struct PipelineToCreate
	{
		Pipeline     &pipeline;
		ShaderLibrary library;
		const char   *entry;
	};
	const std::array pipelines{
	    PipelineToCreate{m_preprocess[0], *library, "preprocessSh0"},
	    PipelineToCreate{m_preprocess[1], *library, "preprocessSh1"},
	    PipelineToCreate{m_preprocess[2], *library, "preprocessSh2"},
	    PipelineToCreate{m_preprocess[3], *library, "preprocessSh3"},
	    PipelineToCreate{m_writeInstanceArgs, *library, "writeInstanceArgs"},
	    PipelineToCreate{m_identifyRanges, *library, "identifyRanges"},
	    PipelineToCreate{m_tileHistogram, *scheduleLibrary, "tileHistogram"},
	    PipelineToCreate{m_tileScanReverse, *scheduleLibrary, "tileScanReverse"},
	    PipelineToCreate{m_tileScatter, *scheduleLibrary, "tileScatter"},
	    PipelineToCreate{m_rasterize, *tileLibrary, m_useFp16 ? "rasterizeFp16" : "rasterizeFp32"},
	};
	Result<void> result;
	for (const PipelineToCreate &toCreate : pipelines)
	{
		Result<Pipeline> pipeline = device.createPipeline(ComputePipelineDesc{.compute = {toCreate.library, toCreate.entry}, .label = toCreate.entry});
		if (!pipeline)
		{
			result = std::unexpected(pipeline.error());
			break;
		}
		toCreate.pipeline = *pipeline;
	}

	// The fullscreen triangle is that of the transmittance path
	Result<ShaderLibrary> fullscreen = device.loadShaderLibrary(embedded::kTransmittanceRasterLibrary, "fullscreen triangle");
	if (result && !fullscreen)
	{
		result = std::unexpected(fullscreen.error());
	}
	if (result)
	{
		// Over the target: the drawn colour plus the target's, through what the splats let through
		const std::array over{ColorTarget{.format = targetFormat,
		                                  .blend  = {.enable   = true,
		                                             .srcColor = BlendFactor::One,
		                                             .dstColor = BlendFactor::OneMinusSrcAlpha,
		                                             .srcAlpha = BlendFactor::Zero,
		                                             .dstAlpha = BlendFactor::One}}};
		Result<Pipeline> composite = device.createPipeline(GraphicsPipelineDesc{.vertex   = {*fullscreen, "fullscreenVertex"},
		                                                                        .fragment = {*composition, "compositeFragment"},
		                                                                        .raster   = {.cull = CullMode::None},
		                                                                        .colors   = over,
		                                                                        .label    = "compute raster composite"});
		if (composite)
		{
			m_composite = *composite;
		}
		else
		{
			result = std::unexpected(composite.error());
		}
	}
	if (fullscreen)
	{
		device.destroy(*fullscreen);
	}
	device.destroy(*composition);
	device.destroy(*scheduleLibrary);
	device.destroy(*tileLibrary);
	device.destroy(*library);
	return result;
}

void ComputeRaster::Destroy(Device &device)
{
	DestroyTarget(device);
	m_sorter.Destroy(device);
	m_sorter   = {};
	m_capacity = 0;
	for (Buffer *buffer : {&m_gaussians, &m_counter, &m_groups, &m_scheduleHist, &m_tileArgs, &m_statsBuffer})
	{
		DestroyIfMade(device, *buffer);
	}
	for (Buffer &readback : m_readbacks)
	{
		DestroyIfMade(device, readback);
	}
	for (Buffer &readback : m_statsReadbacks)
	{
		DestroyIfMade(device, readback);
	}
	m_splatBytes     = 0;
	m_readback       = 0;
	m_readbackFrames = 0;
	m_latestStats    = {};
	for (Pipeline &pipeline : m_preprocess)
	{
		DestroyIfMade(device, pipeline);
	}
	for (Pipeline *pipeline : {&m_writeInstanceArgs, &m_identifyRanges, &m_tileHistogram, &m_tileScanReverse, &m_tileScatter, &m_rasterize, &m_composite})
	{
		DestroyIfMade(device, *pipeline);
	}
}

void ComputeRaster::DestroyTarget(Device &device)
{
	// A size means that both views exist. They go before their texture.
	if (m_extent.width != 0)
	{
		device.destroy(m_storageView);
		device.destroy(m_sampledView);
	}
	DestroyIfMade(device, m_output);
	DestroyIfMade(device, m_tileOrder);
	DestroyIfMade(device, m_tileRanges);
	m_extent      = {};
	m_targetBytes = 0;
}

Result<void> ComputeRaster::CreateSplatBuffers(Device &device)
{
	const uint64_t splats     = std::max(m_maxSplats, 1u);
	const uint64_t gaussBytes = splats * sizeof(Gaussian2D);
	const uint64_t histBytes  = kScheduleBins * sizeof(uint32_t);
	const uint64_t argsBytes  = 4 * sizeof(uint32_t);
	Result<void>   result     = CreateBuffer(device, m_gaussians, {.size = gaussBytes, .usage = BufferUsage::ShaderWrite, .label = "projected splats"});
	if (result)
	{
		// Packs the instance counter at offset 0 and the GPU stats counters at offset 16 so no extra buffer
		// handle is allocated (preserving the 9-buffer splat allocation contract).
		result = CreateBuffer(device, m_counter, {.size = kCounterBufferBytes, .usage = BufferUsage::ShaderWrite, .label = "tile instance counter and stats"});
	}
	if (result)
	{
		result = CreateBuffer(device, m_groups, {.size = sizeof(DispatchIndirectArgs), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "tile instance groups"});
	}
	if (result)
	{
		result = CreateBuffer(device, m_scheduleHist, {.size = histBytes, .usage = BufferUsage::ShaderWrite, .label = "tile schedule histogram"});
	}
	if (result)
	{
		result = CreateBuffer(device, m_tileArgs, {.size = argsBytes, .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "active tile groups"});
	}
	for (Buffer &readback : m_readbacks)
	{
		if (!result)
		{
			break;
		}
		result = CreateBuffer(device, readback, {.size = kReadbackSlotBytes, .memory = Memory::Readback, .label = "tile instance count and stats"});
		if (result)
		{
			// Read before the first copy into it
			std::memset(device.cpuPointer(readback), 0, kReadbackSlotBytes);
		}
	}
	// All of them or none, so that a later call starts over
	if (!result)
	{
		for (Buffer *buffer : {&m_gaussians, &m_counter, &m_groups, &m_scheduleHist, &m_tileArgs})
		{
			DestroyIfMade(device, *buffer);
		}
		for (Buffer &readback : m_readbacks)
		{
			DestroyIfMade(device, readback);
		}
		m_splatBytes = 0;
	}
	else
	{
		m_splatBytes = gaussBytes + kCounterBufferBytes + sizeof(DispatchIndirectArgs) + histBytes + argsBytes + kReadbacks * kReadbackSlotBytes;
	}
	return result;
}

Result<void> ComputeRaster::SetCapacity(Device &device, uint32_t capacity)
{
	// Prescan + SubgroupOptimized scans the 256 KB histogram once with wave ops (vs IntegratedScan's 256x redundant
	// per-WG histogram reads, measured -24% to -31% faster on M4 Pro and 128x less histogram traffic).
	const bool                       useWaves = device.capabilities().waveOps;
	const RadixSorter::SortMethod    method   = RadixSorter::SortMethod::Prescan;
	const RadixSorter::ShaderVariant variant  = useWaves ? RadixSorter::ShaderVariant::SubgroupOptimized : RadixSorter::ShaderVariant::Portable;
	Result<RadixSorter>              sorter   = RadixSorter::Create(device, capacity, method, variant, false);
	if (!sorter)
	{
		return std::unexpected(sorter.error());
	}

	// Frames in flight keep the old ones
	m_sorter.Destroy(device);
	m_sorter   = *sorter;
	m_capacity = capacity;
	return {};
}

Result<void> ComputeRaster::ResizeTarget(Device &device, Extent2D extent)
{
	DestroyTarget(device);
	const auto fail = [&](const Error &error) -> Result<void> {
		DestroyTarget(device);
		return std::unexpected(error);
	};

	const uint64_t tiles = uint64_t(TilesX(extent.width)) * TilesY(extent.height);
	if (Result<void> ranges = CreateBuffer(device, m_tileRanges, {.size = tiles * 2 * sizeof(int32_t), .usage = BufferUsage::ShaderWrite, .label = "tile ranges"}); !ranges)
	{
		return ranges;
	}
	if (Result<void> order = CreateBuffer(device, m_tileOrder, {.size = tiles * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "tile order"}); !order)
	{
		return fail(order.error());
	}
	// Clear-free compute output: Storage | Sampled only (no RenderTarget -> eliminates extra Metal clear encoder).
	Result<Texture> output = device.createTexture({.format = m_outputFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::Storage | TextureUsage::Sampled, .label = "compute raster output"});
	if (!output)
	{
		return fail(output.error());
	}
	m_output = *output;

	Result<ViewIndex> storage = device.createView(m_output, {.usage = TextureUsage::Storage});
	if (!storage)
	{
		return fail(storage.error());
	}
	Result<ViewIndex> sampled = device.createView(m_output, {});
	if (!sampled)
	{
		device.destroy(*storage);
		return fail(sampled.error());
	}
	m_storageView  = *storage;
	m_sampledView  = *sampled;
	m_use24BitSort = m_settings.enable24BitSort && tiles <= kMax24BitTiles;
	// Set last: a size means that all of them exist (4 B/px RGBA8Unorm or 8 B/px RGBA16Float)
	m_extent      = extent;
	m_targetBytes = tiles * (2 * sizeof(int32_t) + sizeof(uint32_t)) + uint64_t(extent.width) * extent.height * OutputBytesPerPixel(m_outputFormat);
	return {};
}

Result<void> ComputeRaster::Resize(Device &device, Extent2D extent)
{
	assert(extent.width != 0 && extent.height != 0);

	if (m_gaussians.bits == 0)
	{
		if (Result<void> created = CreateSplatBuffers(device); !created)
		{
			return created;
		}
	}

	const uint32_t limit  = std::max(std::min(m_settings.maxTileInstances, MaxTileInstances(device.capabilities().limits)), 1u);
	uint64_t       wanted = m_capacity;
	if (m_capacity == 0)
	{
		wanted = std::max<uint64_t>(uint64_t(m_maxSplats) * m_settings.tilesPerSplat, 1);
	}
	else
	{
		// Written by the Rasterize four calls ago, or still zero
		const std::byte *slotPtr   = device.cpuPointer(m_readbacks[m_readback]);
		uint32_t         instances = 0;
		std::memcpy(&instances, slotPtr, sizeof(instances));
		if (instances > m_capacity)
		{
			wanted = 2 * uint64_t(instances);
		}
		if (m_settings.enableCounters && m_readbackFrames >= kReadbacks)
		{
			uint32_t rawStats[kGpuStatsCount]{};
			uint32_t meta[4]{};
			std::memcpy(rawStats, slotPtr + kStatsByteOffset, sizeof(rawStats));
			std::memcpy(meta, slotPtr + kReadbackMetaOffset, sizeof(meta));
			if (meta[0] != 0u)
			{
				m_latestStats.visibleSplats    = rawStats[kStatVisibleSplats];
				m_latestStats.shEvalSplats     = rawStats[kStatShEvalSplats];
				m_latestStats.occludedSplats   = rawStats[kStatOccludedSplats];
				m_latestStats.foveatedTiles[0] = rawStats[kStatFoveated0];
				m_latestStats.foveatedTiles[1] = rawStats[kStatFoveated1];
				m_latestStats.foveatedTiles[2] = rawStats[kStatFoveated2];
				m_latestStats.activeTiles      = rawStats[kStatFoveated0] + rawStats[kStatFoveated1] + rawStats[kStatFoveated2];
				m_latestStats.activePairs      = std::min(instances, meta[3]);
				m_latestStats.totalTiles       = meta[0];
				m_latestStats.sortPasses       = meta[1];
				m_latestStats.outputBpp        = meta[2];
				m_latestStats.valid            = true;
			}
		}
	}
	const auto capacity = static_cast<uint32_t>(std::min<uint64_t>(wanted, limit));
	if (capacity != m_capacity)
	{
		if (Result<void> set = SetCapacity(device, capacity); !set)
		{
			return set;
		}
	}

	if (extent.width == m_extent.width && extent.height == m_extent.height)
	{
		return {};
	}
	return ResizeTarget(device, extent);
}

void ComputeRaster::Preprocess(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame,
                               Extent2D extent, const TileInstances &outputs)
{
	assert(inputs.count <= m_maxSplats);
	assert(inputs.count <= kMaxSplats);
	assert(inputs.count <= SplatPrecompute::MaxSplats(device, inputs.shDegree));

	const uint32_t tilesX    = TilesX(extent.width);
	const uint32_t tilesY    = TilesY(extent.height);
	const uint32_t depthBits = DepthBits(tilesX * tilesY, 32u);
	RecordPreprocessDispatch(device, list, m_preprocess[std::min(inputs.shDegree, 3u)], inputs, frame, extent, outputs,
	                         depthBits, sizeof(uint32_t), nullptr, Addr{}, false);
}

void ComputeRaster::Rasterize(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame,
                              const ComputeRasterDepthInput *depth)
{
	assert(m_capacity != 0 && m_extent.width != 0 && m_extent.height != 0);

	const uint32_t tilesX     = TilesX(m_extent.width);
	const uint32_t tilesY     = TilesY(m_extent.height);
	const uint32_t tileCount  = tilesX * tilesY;
	const bool     use24Bit   = m_settings.enable24BitSort && tileCount <= kMax24BitTiles;
	const uint32_t keyBits    = use24Bit ? 24u : 32u;
	const uint32_t sortPasses = use24Bit ? 3u : 4u;
	const uint32_t depthBits  = DepthBits(tileCount, keyBits);
	m_use24BitSort            = use24Bit;

	const bool useDepth  = depth != nullptr && depth->enabled && depth->depthTexture.bits != 0 && depth->tileMaxDepth.bits != 0;
	const Addr statsAddr = device.address(m_counter) + kStatsByteOffset;

	list.barrier(std::array{kFrameStart});
	// Every tile starts empty and the schedule histogram starts at zero; m_output is NOT cleared via clearTexture
	// because TileSchedule appends empty tiles to tileOrder and ComputeRasterTile writes them directly.
	// Preprocess's barrier after its own counter+stats fill covers m_tileRanges and m_scheduleHist too.
	list.fillBuffer(m_tileRanges, 0, uint64_t(tileCount) * 2 * sizeof(int32_t), 0xFFFFFFFF);
	list.fillBuffer(m_scheduleHist, 0, kScheduleBins * sizeof(uint32_t), 0);

	list.beginScope("precompute");
	RecordPreprocessDispatch(device, list, m_preprocess[std::min(inputs.shDegree, 3u)], inputs, frame, m_extent, Instances(),
	                         depthBits, m_settings.enableCounters ? kCounterBufferBytes : sizeof(uint32_t),
	                         useDepth ? depth : nullptr, statsAddr, m_settings.enableCounters);
	list.barrier(std::array{kPreprocessToCount});

	const Buffer count = m_sorter.Count();
	list.setPipeline(m_writeInstanceArgs);
	list.pushRoot(InstanceArgsRoot{.counter = device.address(m_counter), .count = device.address(count), .groups = device.address(m_groups), .capacity = m_capacity});
	list.declareAccess(std::array{Read(m_counter), Write(count), Write(m_groups)});
	list.dispatch(1, 1, 1);

	const uint32_t readbackSlot = m_readback;
	if (!m_settings.enableCounters)
	{
		// Copy raw instance counter for Resize's capacity growth four frames from now.
		list.copyBuffer(m_counter, 0, m_readbacks[readbackSlot], 0, sizeof(uint32_t));
	}
	list.endScope();
	list.barrier(std::array{kCountToSort});

	// Single radix sort by packed key: (tileId << depthBits) | quantizedDepth, nearest first within each tile.
	list.beginScope("sort");
	m_sorter.RecordPairs(device, list, sortPasses);
	list.endScope();
	list.barrier(std::array{kComputeToCompute});

	const Buffer sortedPairs  = m_sorter.SortedPairs();
	const Buffer sortedSplats = m_sorter.ScratchPairs();
	list.beginScope("ranges");
	list.setPipeline(m_identifyRanges);
	list.pushRoot(RangesRoot{.sortedPairs  = device.address(sortedPairs),
	                         .sortedSplats = device.address(sortedSplats),
	                         .count        = device.address(count),
	                         .ranges       = device.address(m_tileRanges),
	                         .tileCount    = tileCount,
	                         .depthBits    = depthBits});
	list.declareAccess(std::array{Read(sortedPairs), Read(count), Write(m_tileRanges), Write(sortedSplats)});
	list.dispatchIndirect(device.address(m_groups));
	list.endScope();
	list.barrier(std::array{kComputeToCompute});

	// Heavy-first log-linear tile schedule + empty-tile tail append (clear-free output).
	const TileScheduleRoot scheduleRoot{.ranges    = device.address(m_tileRanges),
	                                    .histogram = device.address(m_scheduleHist),
	                                    .tileOrder = device.address(m_tileOrder),
	                                    .tileArgs  = device.address(m_tileArgs),
	                                    .tileCount = tileCount,
	                                    .flags     = kTileScheduleFlagAppendEmpty};
	const uint32_t         tileGroups = (tileCount + kGroupSize - 1) / kGroupSize;
	list.beginScope("schedule");
	list.setPipeline(m_tileHistogram);
	list.pushRoot(scheduleRoot);
	list.declareAccess(std::array{Read(m_tileRanges), ReadWrite(m_scheduleHist)});
	list.dispatch(tileGroups, 1, 1);
	list.barrier(std::array{kComputeToCompute});

	list.setPipeline(m_tileScanReverse);
	list.pushRoot(scheduleRoot);
	list.declareAccess(std::array{ReadWrite(m_scheduleHist), Write(m_tileArgs)});
	list.dispatch(1, 1, 1);
	list.barrier(std::array{kComputeToCompute});

	list.setPipeline(m_tileScatter);
	list.pushRoot(scheduleRoot);
	list.declareAccess(std::array{Read(m_tileRanges), ReadWrite(m_scheduleHist), Write(m_tileOrder)});
	list.dispatch(tileGroups, 1, 1);
	list.endScope();

	// Transition m_output directly from Undefined -> ShaderWrite (no clearTexture pass needed!).
	const std::array toWrite{TextureBarrier{.texture   = m_output,
	                                        .srcStage  = Stage::ComputeShader | Stage::FragmentShader,
	                                        .dstStage  = Stage::ComputeShader,
	                                        .dstAccess = Access::ShaderWrite,
	                                        .oldLayout = Layout::Undefined,
	                                        .newLayout = Layout::ShaderWrite}};
	list.barrier(std::array{kComputeToCompute}, {}, toWrite);

	const uint32_t dispatchY = (tileCount + kMaxDispatchGroups1D - 1u) / kMaxDispatchGroups1D;
	const uint32_t dispatchX = (tileCount + dispatchY - 1u) / dispatchY;

	const float stopTransmittance = std::clamp(frame.transmittanceStop, 1.0f / 255.0f, 0.25f);
	const float alphaFloor        = std::clamp(frame.alphaCullThreshold, 1.0f / 255.0f, 0.5f);
	const float minLog2Alpha      = std::log2(alphaFloor);

	uint32_t rasterFlags = 0u;
	if ((frame.foveationFlags & kFoveationFlagVisOverlay) != 0u)
	{
		rasterFlags |= kRasterFlagFoveationVis;
	}
	if (useDepth)
	{
		rasterFlags |= kRasterFlagDepthTest;
	}
	if (m_settings.enableCounters)
	{
		rasterFlags |= kRasterFlagCounters;
	}

	RasterRoot rasterRoot{
	    .gaussians         = device.address(m_gaussians),
	    .sortedSplats      = device.address(sortedSplats),
	    .ranges            = device.address(m_tileRanges),
	    .tileOrder         = device.address(m_tileOrder),
	    .tileArgs          = device.address(m_tileArgs),
	    .stats             = m_settings.enableCounters ? statsAddr : Addr{},
	    .depthUnproject    = {useDepth ? depth->depthUnproject[0] : 0.0f,
		                      useDepth ? depth->depthUnproject[1] : 0.0f,
		                      useDepth ? depth->depthUnproject[2] : 0.0f,
		                      useDepth ? depth->depthUnproject[3] : 0.0f},
	    .foveaCenter       = {frame.foveaCenter[0], frame.foveaCenter[1]},
	    .foveaInnerRadius  = frame.foveaInnerRadius,
	    .foveaOuterRadius  = frame.foveaOuterRadius,
	    .stopTransmittance = stopTransmittance,
	    .minLog2Alpha      = minLog2Alpha,
	    .size              = {m_extent.width, m_extent.height},
	    .tilesX            = tilesX,
	    .tileCount         = tileCount,
	    .dispatchGroupsX   = dispatchX,
	    .output            = static_cast<uint32_t>(m_storageView),
	    .depthView         = useDepth ? static_cast<uint32_t>(depth->depthView) : 0u,
	    .rasterFlags       = rasterFlags};

	list.beginScope("tile raster");
	list.setPipeline(m_rasterize);
	list.pushRoot(rasterRoot);
	if (useDepth && m_settings.enableCounters)
	{
		list.declareAccess(std::array{Read(m_gaussians), Read(sortedSplats), Read(m_tileRanges), Read(m_tileOrder), Read(m_tileArgs),
		                              ReadWrite(m_counter),
		                              ResourceAccess{.texture = depth->depthTexture, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
		                              ResourceAccess{.texture = m_output, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	}
	else if (useDepth)
	{
		list.declareAccess(std::array{Read(m_gaussians), Read(sortedSplats), Read(m_tileRanges), Read(m_tileOrder), Read(m_tileArgs),
		                              ResourceAccess{.texture = depth->depthTexture, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
		                              ResourceAccess{.texture = m_output, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	}
	else if (m_settings.enableCounters)
	{
		list.declareAccess(std::array{Read(m_gaussians), Read(sortedSplats), Read(m_tileRanges), Read(m_tileOrder), Read(m_tileArgs),
		                              ReadWrite(m_counter),
		                              ResourceAccess{.texture = m_output, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	}
	else
	{
		list.declareAccess(std::array{Read(m_gaussians), Read(sortedSplats), Read(m_tileRanges), Read(m_tileOrder), Read(m_tileArgs),
		                              ResourceAccess{.texture = m_output, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	}
	list.dispatch(dispatchX, dispatchY, 1);
	list.endScope();

	const std::array toRead{TextureBarrier{.texture = m_output, .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::FragmentShader, .dstAccess = Access::ShaderRead, .oldLayout = Layout::ShaderWrite, .newLayout = Layout::ShaderRead}};
	if (m_settings.enableCounters)
	{
		list.barrier(std::array{kComputeToCopy}, {}, toRead);
		// Single 40-byte copy brings back both the raw instance counter [0..3] and all 6 GPU stats [16..39].
		list.copyBuffer(m_counter, 0, m_readbacks[readbackSlot], 0, kCounterBufferBytes);

		const uint32_t meta[4]{tileCount, sortPasses, OutputBytesPerPixel(m_outputFormat), m_capacity};
		std::memcpy(device.cpuPointer(m_readbacks[readbackSlot]) + kReadbackMetaOffset, meta, sizeof(meta));
	}
	else
	{
		list.barrier({}, {}, toRead);
	}

	m_readback = (m_readback + 1) % kReadbacks;
	++m_readbackFrames;
}

void ComputeRaster::Composite(Device &, CommandList &list)
{
	assert(m_extent.width != 0 && m_extent.height != 0);

	list.setPipeline(m_composite);
	list.pushRoot(CompositeRoot{.output = static_cast<uint32_t>(m_sampledView)});
	list.declareAccess(std::array{ResourceAccess{.texture = m_output, .stage = Stage::FragmentShader, .access = Access::ShaderRead}});
	list.draw(3);
}

std::span<const std::byte> ComputeRaster::TileScheduleLibrary()
{
	return embedded::kTileScheduleLibrary;
}

}        // namespace msplat::rojo
