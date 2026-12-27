#include "splat_precompute.h"
#include "RojoShaders.h"
#include "splat_scene.h"
#include "splat_types.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <format>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t kGroupSize = 256;        // numthreads of the precompute entries

// Matches PrecomputeRoot in shaders/slang/SplatPrecompute.slang.
struct alignas(16) PrecomputeRoot
{
	Addr     positions;
	Addr     quatScale;
	Addr     colors;
	Addr     shRest;
	Addr     modelMatrices;
	Addr     rasterSplats;
	Addr     pairs;
	Addr     count;
	uint32_t splatCount;
	uint32_t sortAscending;
	float    shLodPixels = 0.0f;        // Aliases PrecomputeRoot::pad0 in SplatProjection.slang
	uint32_t pad1        = 0;
	float    view[16];
	float    projection[16];
	float    cameraPos[4];
	float    screenRotation[4];
	float    viewport[2];
	float    focal[2];
	float    basisViewport[2];
	float    splatScale;
	float    alphaCullThreshold;
	float    maxSplatRadius;
	float    inverseFocalAdj;
	uint32_t enableSplatFilter;
	uint32_t keepSplatOrder = 0;
};
static_assert(sizeof(PrecomputeRoot) == 288);
static_assert(offsetof(PrecomputeRoot, splatCount) == 64);
static_assert(offsetof(PrecomputeRoot, shLodPixels) == 72);
static_assert(offsetof(PrecomputeRoot, view) == 80);
static_assert(offsetof(PrecomputeRoot, projection) == 144);
static_assert(offsetof(PrecomputeRoot, cameraPos) == 208);
static_assert(offsetof(PrecomputeRoot, viewport) == 240);
static_assert(offsetof(PrecomputeRoot, splatScale) == 264);
static_assert(offsetof(PrecomputeRoot, enableSplatFilter) == 280);
static_assert(offsetof(PrecomputeRoot, keepSplatOrder) == 284);

// Matches DrawArgsRoot in shaders/slang/SplatPrecompute.slang.
struct alignas(16) DrawArgsRoot
{
	Addr count;
	Addr drawArgs;
};
static_assert(sizeof(DrawArgsRoot) == 16);

PrecomputeRoot FrameRoot(const SplatFrame &frame)
{
	PrecomputeRoot root{
	    .sortAscending      = frame.sortAscending,
	    .shLodPixels        = frame.shLodPixels,
	    .splatScale         = frame.splatScale,
	    .alphaCullThreshold = frame.alphaCullThreshold,
	    .maxSplatRadius     = frame.maxSplatRadius,
	    .inverseFocalAdj    = frame.inverseFocalAdj,
	    .enableSplatFilter  = frame.enableSplatFilter};
	std::memcpy(root.view, frame.view, sizeof(root.view));
	std::memcpy(root.projection, frame.projection, sizeof(root.projection));
	std::memcpy(root.cameraPos, frame.cameraPos, sizeof(root.cameraPos));
	std::memcpy(root.screenRotation, frame.screenRotation, sizeof(root.screenRotation));
	std::memcpy(root.viewport, frame.viewport, sizeof(root.viewport));
	std::memcpy(root.focal, frame.focal, sizeof(root.focal));
	std::memcpy(root.basisViewport, frame.basisViewport, sizeof(root.basisViewport));
	return root;
}

}        // namespace

uint32_t SplatPrecompute::MaxSplats(const Device &device, uint32_t shDegree)
{
	return MaxSplats(device.capabilities().limits, shDegree);
}

uint32_t SplatPrecompute::MaxSplats(const Limits &limits, uint32_t shDegree)
{
	const uint64_t dispatched = uint64_t(limits.maxDispatchGroups) * kGroupSize;
	// Each per-splat buffer is one buffer that an address has to reach all of. SH3 MXINT8 AoSoA-32 blocks
	// take 1,504 B / 32 splats (47 B/splat); SH1/SH2 and 16 B quatScale are smaller than the 32 B RasterSplat.
	const uint64_t bytes     = std::min(limits.maxAddrOffset, limits.maxBufferSize);
	const uint64_t plain     = bytes / sizeof(RasterSplat);
	uint64_t       addressed = plain;
	if (shDegree > 0)
	{
		const uint64_t blockBytes = uint64_t(ShRestBlockWords(std::min(shDegree, 3u))) * sizeof(uint32_t);
		addressed                 = std::min(plain, (bytes / blockBytes) * kShBlockSplats);
	}
	return static_cast<uint32_t>(std::min<uint64_t>({dispatched, addressed, UINT32_MAX}));
}

Result<SplatPrecompute> SplatPrecompute::Create(Device &device, uint32_t maxSplats)
{
	const uint32_t limit = MaxSplats(device, 0);
	if (maxSplats > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("splat precompute: {} splats exceed the device's limit of {}", maxSplats, limit)});
	}

	SplatPrecompute pass;
	pass.m_maxSplats = maxSplats;
	const auto fail  = [&](const Error &error) {
		pass.Destroy(device);
		return std::unexpected(error);
	};

	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kSplatPrecomputeLibrary, "splat precompute");
	if (!library)
	{
		return fail(library.error());
	}
	const std::array<const char *, 5> entries{"splatPrecomputeSh0", "splatPrecomputeSh1", "splatPrecomputeSh2", "splatPrecomputeSh3", "writeDrawArgs"};
	const std::array<Pipeline *, 5>   pipelines{&pass.m_precompute[0], &pass.m_precompute[1], &pass.m_precompute[2], &pass.m_precompute[3], &pass.m_writeDrawArgs};
	for (size_t i = 0; i < entries.size(); ++i)
	{
		Result<Pipeline> pipeline = device.createPipeline(ComputePipelineDesc{.compute = {*library, entries[i]}, .label = entries[i]});
		if (!pipeline)
		{
			device.destroy(*library);
			return fail(pipeline.error());
		}
		*pipelines[i] = *pipeline;
	}
	device.destroy(*library);

	if (Result<void> outputs = pass.CreateOutputs(device, 0); !outputs)
	{
		return fail(outputs.error());
	}
	return pass;
}

Result<void> SplatPrecompute::CreateOutputs(Device &device, uint32_t slot)
{
	const uint64_t rasterBytes  = std::max(m_maxSplats, 1u) * sizeof(RasterSplat);
	Result<Buffer> rasterSplats = device.createBuffer({.size = rasterBytes, .usage = BufferUsage::ShaderWrite, .label = "raster splats"});
	if (!rasterSplats)
	{
		return std::unexpected(rasterSplats.error());
	}
	Result<Buffer> drawArgs = device.createBuffer({.size = sizeof(DrawIndexedIndirectArgs), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "splat draw arguments"});
	if (!drawArgs)
	{
		device.destroy(*rasterSplats);
		return std::unexpected(drawArgs.error());
	}
	m_rasterSplats[slot] = *rasterSplats;
	m_drawArgs[slot]     = *drawArgs;
	m_slotBytes[slot]    = rasterBytes + sizeof(DrawIndexedIndirectArgs);
	return {};
}

Result<void> SplatPrecompute::AddSlot(Device &device)
{
	if (m_rasterSplats[1].bits != 0)
	{
		return {};
	}
	return CreateOutputs(device, 1);
}

void SplatPrecompute::RemoveSlot(Device &device)
{
	for (Buffer *buffer : {&m_rasterSplats[1], &m_drawArgs[1]})
	{
		if (buffer->bits != 0)
		{
			device.destroy(*buffer);
			*buffer = {};
		}
	}
	m_slotBytes[1] = 0;
	m_slot         = 0;
}

void SplatPrecompute::Destroy(Device &device)
{
	// A pass that failed part way through Create holds null handles, which must not be destroyed
	const auto destroy = [&](auto &handle) {
		if (handle.bits != 0)
		{
			device.destroy(handle);
			handle = {};
		}
	};
	for (Pipeline &pipeline : m_precompute)
	{
		destroy(pipeline);
	}
	destroy(m_writeDrawArgs);
	RemoveSlot(device);
	destroy(m_rasterSplats[0]);
	destroy(m_drawArgs[0]);
	m_slotBytes = {};
}

void SplatPrecompute::Record(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, Buffer pairs, Buffer count, bool keepOrder)
{
	assert(inputs.count <= m_maxSplats);
	assert(inputs.count <= MaxSplats(device, inputs.shDegree));

	list.fillBuffer(count, 0, sizeof(uint32_t), 0);
	const std::array afterClear{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite}};
	list.barrier(afterClear);

	PrecomputeRoot root = FrameRoot(frame);
	root.positions      = inputs.positions;
	root.quatScale      = inputs.quatScale;
	root.colors         = inputs.colors;
	root.shRest         = inputs.shRest;
	root.modelMatrices  = inputs.modelMatrices;
	root.rasterSplats   = device.address(RasterSplats());
	root.pairs          = device.address(pairs);
	root.count          = device.address(count);
	root.splatCount     = inputs.count;
	root.keepSplatOrder = keepOrder ? 1 : 0;

	// At least one group, so `count` is last written by a compute shader even without splats
	list.setPipeline(m_precompute[std::min(inputs.shDegree, 3u)]);
	list.pushRoot(root);
	// The shaders reach buffers through addresses, which the validation tracker cannot see. Declaring the
	// accesses lets it check the barriers here and around the pass.
	const std::array precomputeAccesses{
	    ResourceAccess{.buffer = count, .stage = Stage::ComputeShader, .access = Access::ShaderWrite},
	    ResourceAccess{.buffer = RasterSplats(), .stage = Stage::ComputeShader, .access = Access::ShaderWrite},
	    ResourceAccess{.buffer = pairs, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}};
	// In splat order nothing writes the pairs
	list.declareAccess(std::span(precomputeAccesses).first(keepOrder ? 2 : 3));
	list.dispatch((std::max(inputs.count, 1u) - 1) / kGroupSize + 1, 1, 1);

	const std::array afterCount{GlobalBarrier{.srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead}};
	list.barrier(afterCount);

	list.setPipeline(m_writeDrawArgs);
	list.pushRoot(DrawArgsRoot{.count = device.address(count), .drawArgs = device.address(DrawArgs())});
	const std::array drawArgsAccesses{
	    ResourceAccess{.buffer = count, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = DrawArgs(), .stage = Stage::ComputeShader, .access = Access::ShaderWrite}};
	list.declareAccess(drawArgsAccesses);
	list.dispatch(1, 1, 1);
}

}        // namespace msplat::rojo
