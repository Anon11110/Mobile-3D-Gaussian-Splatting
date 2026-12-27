#include "compute_raster.h"
#include "RojoShaders.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <format>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t kGroupSize = 256;        // numthreads of the splat and instance entries

// Matches PreprocessRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) PreprocessRoot
{
	Addr     positions;
	Addr     covariances;
	Addr     colors;
	Addr     shRest;
	Addr     meshIndices;
	Addr     modelMatrices;
	Addr     gaussians;
	Addr     pairs;
	Addr     tiles;
	Addr     splats;
	Addr     counter;
	uint32_t splatCount;
	uint32_t capacity;
	float    view[16];
	float    projection[16];
	float    cameraPos[4];
	float    viewport[2];
	float    focal[2];
	uint32_t tileCount[2];
	float    splatScale;
	float    alphaCullThreshold;
	float    maxSplatRadius;
	uint32_t enableSplatFilter;
	uint32_t pad[2] = {};
};
static_assert(sizeof(PreprocessRoot) == 288);
static_assert(offsetof(PreprocessRoot, splatCount) == 88);
static_assert(offsetof(PreprocessRoot, view) == 96);
static_assert(offsetof(PreprocessRoot, cameraPos) == 224);
static_assert(offsetof(PreprocessRoot, tileCount) == 256);
static_assert(offsetof(PreprocessRoot, enableSplatFilter) == 276);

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

// Matches RekeyRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) RekeyRoot
{
	Addr sortedInstances;
	Addr tiles;
	Addr count;
	Addr pairs;
};
static_assert(sizeof(RekeyRoot) == 32);

// Matches RangesRoot in shaders/slang/ComputeRaster.slang.
struct alignas(16) RangesRoot
{
	Addr     sortedInstances;
	Addr     tiles;
	Addr     count;
	Addr     ranges;
	uint32_t tileCount;
	uint32_t pad[3] = {};
};
static_assert(sizeof(RangesRoot) == 48);
static_assert(offsetof(RangesRoot, tileCount) == 32);

// Matches RasterRoot in shaders/slang/ComputeRasterTile.slang.
struct alignas(16) RasterRoot
{
	Addr     gaussians;
	Addr     sortedInstances;
	Addr     splats;
	Addr     ranges;
	uint32_t size[2];
	uint32_t tilesX;
	uint32_t output;
};
static_assert(sizeof(RasterRoot) == 48);
static_assert(offsetof(RasterRoot, size) == 32);

// Matches CompositeRoot in shaders/slang/ComputeRasterComposite.slang.
struct alignas(16) CompositeRoot
{
	uint32_t output;
	uint32_t pad[3] = {};
};
static_assert(sizeof(CompositeRoot) == 16);

// Storage writes of it are guaranteed on every backend, and 16-bit floats keep full HDR precision at half the bandwidth.
constexpr Format kOutputFormat = Format::RGBA16Float;

constexpr uint32_t TileCount(uint32_t pixels)
{
	return (pixels + ComputeRaster::kTileSize - 1) / ComputeRaster::kTileSize;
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

// The dispatches reach their buffers through Addr, so the validation tracker only sees what is declared.
ResourceAccess Read(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderRead};
}
ResourceAccess Write(Buffer buffer)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = Access::ShaderWrite};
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

}        // namespace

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
	// The projected splats are no larger per splat than what SplatPrecompute reaches at degree 0
	const uint32_t limit = SplatPrecompute::MaxSplats(device, 0);
	if (maxSplats > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("compute raster: {} splats exceed the device's limit of {}", maxSplats, limit)});
	}

	ComputeRaster raster;
	raster.m_maxSplats = maxSplats;
	raster.m_settings  = settings;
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

	Result<ShaderLibrary> tileLibrary = device.loadShaderLibrary(embedded::kComputeRasterTileLibrary, "compute raster tile");
	if (!tileLibrary)
	{
		device.destroy(*library);
		return std::unexpected(tileLibrary.error());
	}

	Result<ShaderLibrary> composition = device.loadShaderLibrary(embedded::kComputeRasterCompositeLibrary, "compute raster composite");
	if (!composition)
	{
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
	    PipelineToCreate{m_rekey, *library, "rekey"},
	    PipelineToCreate{m_identifyRanges, *library, "identifyRanges"},
	    PipelineToCreate{m_rasterize, *tileLibrary, "rasterize"},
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
	for (Buffer *buffer : {&m_gaussians, &m_counter, &m_groups, &m_tiles, &m_splats})
	{
		DestroyIfMade(device, *buffer);
	}
	for (Buffer &readback : m_readbacks)
	{
		DestroyIfMade(device, readback);
	}
	for (Pipeline &pipeline : m_preprocess)
	{
		DestroyIfMade(device, pipeline);
	}
	for (Pipeline *pipeline : {&m_writeInstanceArgs, &m_rekey, &m_identifyRanges, &m_rasterize, &m_composite})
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
	DestroyIfMade(device, m_tileRanges);
	m_extent = {};
}

Result<void> ComputeRaster::CreateSplatBuffers(Device &device)
{
	const uint64_t splats = std::max(m_maxSplats, 1u);
	Result<void>   result = CreateBuffer(device, m_gaussians, {.size = splats * sizeof(Gaussian2D), .usage = BufferUsage::ShaderWrite, .label = "projected splats"});
	if (result)
	{
		result = CreateBuffer(device, m_counter, {.size = sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "tile instance counter"});
	}
	if (result)
	{
		result = CreateBuffer(device, m_groups, {.size = sizeof(DispatchIndirectArgs), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "tile instance groups"});
	}
	for (Buffer &readback : m_readbacks)
	{
		if (!result)
		{
			break;
		}
		result = CreateBuffer(device, readback, {.size = sizeof(uint32_t), .memory = Memory::Readback, .label = "tile instance count"});
		if (result)
		{
			// Read before the first copy into it
			std::memset(device.cpuPointer(readback), 0, sizeof(uint32_t));
		}
	}
	// All of them or none, so that a later call starts over
	if (!result)
	{
		for (Buffer *buffer : {&m_gaussians, &m_counter, &m_groups})
		{
			DestroyIfMade(device, *buffer);
		}
		for (Buffer &readback : m_readbacks)
		{
			DestroyIfMade(device, readback);
		}
	}
	return result;
}

Result<void> ComputeRaster::SetCapacity(Device &device, uint32_t capacity)
{
	Result<RadixSorter> sorter = RadixSorter::Create(device, capacity);
	if (!sorter)
	{
		return std::unexpected(sorter.error());
	}
	Buffer       tiles;
	Buffer       splats;
	const auto   size   = uint64_t(capacity) * sizeof(uint32_t);
	Result<void> result = CreateBuffer(device, tiles, {.size = size, .usage = BufferUsage::ShaderWrite, .label = "instance tiles"});
	if (result)
	{
		result = CreateBuffer(device, splats, {.size = size, .usage = BufferUsage::ShaderWrite, .label = "instance splats"});
	}
	if (!result)
	{
		DestroyIfMade(device, tiles);
		sorter->Destroy(device);
		return result;
	}

	// Frames in flight keep the old ones
	m_sorter.Destroy(device);
	DestroyIfMade(device, m_tiles);
	DestroyIfMade(device, m_splats);
	m_sorter   = *sorter;
	m_tiles    = tiles;
	m_splats   = splats;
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

	const uint64_t tiles = uint64_t(TileCount(extent.width)) * TileCount(extent.height);
	if (Result<void> ranges = CreateBuffer(device, m_tileRanges, {.size = tiles * 2 * sizeof(int32_t), .usage = BufferUsage::ShaderWrite, .label = "tile ranges"}); !ranges)
	{
		return ranges;
	}
	Result<Texture> output = device.createTexture({.format = kOutputFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::Storage | TextureUsage::Sampled, .label = "compute raster output"});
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
	m_storageView = *storage;
	m_sampledView = *sampled;
	// Set last: a size means that all of them exist
	m_extent = extent;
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
		uint32_t instances = 0;
		std::memcpy(&instances, device.cpuPointer(m_readbacks[m_readback]), sizeof(instances));
		if (instances > m_capacity)
		{
			wanted = 2 * uint64_t(instances);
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
	assert(inputs.count <= SplatPrecompute::MaxSplats(device, inputs.shDegree));

	list.fillBuffer(outputs.counter, 0, sizeof(uint32_t), 0);
	list.barrier(std::array{kFillToCompute});

	PreprocessRoot root{
	    .positions          = inputs.positions,
	    .covariances        = inputs.covariances,
	    .colors             = inputs.colors,
	    .shRest             = inputs.shRest,
	    .meshIndices        = inputs.meshIndices,
	    .modelMatrices      = inputs.modelMatrices,
	    .gaussians          = device.address(outputs.gaussians),
	    .pairs              = device.address(outputs.pairs),
	    .tiles              = device.address(outputs.tiles),
	    .splats             = device.address(outputs.splats),
	    .counter            = device.address(outputs.counter),
	    .splatCount         = inputs.count,
	    .capacity           = outputs.capacity,
	    .tileCount          = {TileCount(extent.width), TileCount(extent.height)},
	    .splatScale         = frame.splatScale,
	    .alphaCullThreshold = frame.alphaCullThreshold,
	    .maxSplatRadius     = frame.maxSplatRadius,
	    .enableSplatFilter  = frame.enableSplatFilter};
	std::memcpy(root.view, frame.view, sizeof(root.view));
	std::memcpy(root.projection, frame.projection, sizeof(root.projection));
	std::memcpy(root.cameraPos, frame.cameraPos, sizeof(root.cameraPos));
	std::memcpy(root.viewport, frame.viewport, sizeof(root.viewport));
	std::memcpy(root.focal, frame.focal, sizeof(root.focal));

	list.setPipeline(m_preprocess[std::min(inputs.shDegree, 3u)]);
	list.pushRoot(root);
	const std::array accesses{
	    Write(outputs.gaussians), Write(outputs.pairs), Write(outputs.tiles), Write(outputs.splats),
	    ResourceAccess{.buffer = outputs.counter, .stage = Stage::ComputeShader, .access = Access::ShaderRead | Access::ShaderWrite}};
	list.declareAccess(accesses);
	// At least one group, so that every output is last written by a compute shader
	list.dispatch((std::max(inputs.count, 1u) - 1) / kGroupSize + 1, 1, 1);
}

void ComputeRaster::Rasterize(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame)
{
	assert(m_capacity != 0 && m_extent.width != 0 && m_extent.height != 0);

	const uint32_t tilesX = TileCount(m_extent.width);
	const uint32_t tilesY = TileCount(m_extent.height);

	list.barrier(std::array{kFrameStart});
	// Every tile starts empty. Preprocess's barrier after its own fill covers this one too.
	list.fillBuffer(m_tileRanges, 0, uint64_t(tilesX) * tilesY * 2 * sizeof(int32_t), 0xFFFFFFFF);
	list.beginScope("precompute");
	Preprocess(device, list, inputs, frame, m_extent, Instances());
	list.barrier(std::array{kPreprocessToCount});

	const Buffer count = m_sorter.Count();
	list.setPipeline(m_writeInstanceArgs);
	list.pushRoot(InstanceArgsRoot{.counter = device.address(m_counter), .count = device.address(count), .groups = device.address(m_groups), .capacity = m_capacity});
	list.declareAccess(std::array{Read(m_counter), Write(count), Write(m_groups)});
	list.dispatch(1, 1, 1);
	// For Resize, frames from now
	list.copyBuffer(m_counter, 0, m_readbacks[m_readback], 0, sizeof(uint32_t));
	m_readback = (m_readback + 1) % kReadbacks;
	list.endScope();
	list.barrier(std::array{kCountToSort});

	// Nearest first
	list.beginScope("depth sort");
	m_sorter.Record(device, list);
	list.endScope();
	list.barrier(std::array{kComputeToCompute});

	// Then by tile, which the stable sort keeps nearest first
	const Buffer sorted = m_sorter.SortedValues();
	list.beginScope("tile sort");
	list.setPipeline(m_rekey);
	list.pushRoot(RekeyRoot{.sortedInstances = device.address(sorted), .tiles = device.address(m_tiles), .count = device.address(count), .pairs = device.address(m_sorter.Pairs())});
	list.declareAccess(std::array{Read(sorted), Read(m_tiles), Read(count), Write(m_sorter.Pairs())});
	list.dispatchIndirect(device.address(m_groups));
	list.barrier(std::array{kComputeToCompute});

	m_sorter.Record(device, list, TileSortPasses(tilesX * tilesY));
	list.endScope();
	list.barrier(std::array{kComputeToCompute});

	list.beginScope("ranges");
	list.setPipeline(m_identifyRanges);
	list.pushRoot(RangesRoot{.sortedInstances = device.address(sorted), .tiles = device.address(m_tiles), .count = device.address(count), .ranges = device.address(m_tileRanges), .tileCount = tilesX * tilesY});
	list.declareAccess(std::array{Read(sorted), Read(m_tiles), Read(count), Write(m_tileRanges)});
	list.dispatchIndirect(device.address(m_groups));
	list.endScope();

	// The texture is written whole, so its contents are dropped. The last frame's composite read it.
	const std::array toWrite{TextureBarrier{.texture = m_output, .srcStage = Stage::ComputeShader | Stage::FragmentShader, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ShaderWrite}};
	list.barrier(std::array{kComputeToCompute}, {}, toWrite);

	list.beginScope("tile raster");
	list.setPipeline(m_rasterize);
	list.pushRoot(RasterRoot{.gaussians       = device.address(m_gaussians),
	                         .sortedInstances = device.address(sorted),
	                         .splats          = device.address(m_splats),
	                         .ranges          = device.address(m_tileRanges),
	                         .size            = {m_extent.width, m_extent.height},
	                         .tilesX          = tilesX,
	                         .output          = static_cast<uint32_t>(m_storageView)});
	list.declareAccess(std::array{Read(m_gaussians), Read(sorted), Read(m_splats), Read(m_tileRanges),
	                              ResourceAccess{.texture = m_output, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	list.dispatch(tilesX, tilesY, 1);
	list.endScope();

	const std::array toRead{TextureBarrier{.texture = m_output, .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::FragmentShader, .dstAccess = Access::ShaderRead, .oldLayout = Layout::ShaderWrite, .newLayout = Layout::ShaderRead}};
	list.barrier({}, {}, toRead);
}

void ComputeRaster::Composite(Device &, CommandList &list)
{
	assert(m_extent.width != 0 && m_extent.height != 0);

	list.setPipeline(m_composite);
	list.pushRoot(CompositeRoot{.output = static_cast<uint32_t>(m_sampledView)});
	list.declareAccess(std::array{ResourceAccess{.texture = m_output, .stage = Stage::FragmentShader, .access = Access::ShaderRead}});
	list.draw(3);
}

}        // namespace msplat::rojo
