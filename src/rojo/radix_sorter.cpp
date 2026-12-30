#include "radix_sorter.h"
#include "RojoShaders.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <format>
#include <vector>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// The same constants as shaders/slang/RadixSortCommon.slang.
constexpr uint32_t kWorkgroupSize     = 256;
constexpr uint32_t kRadixSortBins     = 256;
constexpr uint32_t kMaxSortWorkgroups = 256;
constexpr uint32_t kScanBlockSize     = 1024;
constexpr uint32_t kBitsPerPass       = 8;

// Matches RadixSortRoot in the shader.
struct alignas(16) RadixSortRoot
{
	Addr     args;
	Addr     count;
	Addr     pairs;
	Addr     output;
	Addr     histograms;
	Addr     blockSums;
	uint32_t shift;
	uint32_t maxElements;
	uint32_t pad0 = 0;
	uint32_t pad1 = 0;
};
static_assert(sizeof(RadixSortRoot) == 64);
static_assert(offsetof(RadixSortRoot, output) == 24);
static_assert(offsetof(RadixSortRoot, shift) == 48);

// Matches SortArgs in the shader.
struct SortArgs
{
	uint32_t             numElements;
	uint32_t             numWorkgroups;
	uint32_t             numBlocksPerWorkgroup;
	uint32_t             numScanElements;
	uint32_t             numScanWorkgroups;
	uint32_t             pad[3];
	DispatchIndirectArgs sortGroups;
	DispatchIndirectArgs scanGroups;
};
static_assert(sizeof(SortArgs) == 56);
static_assert(offsetof(SortArgs, sortGroups) == 32);
static_assert(offsetof(SortArgs, scanGroups) == 44);

// Between two dispatches of one sort.
constexpr GlobalBarrier kDispatchToDispatch{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// An earlier sort on the queue may still be using the buffers only the sorter can name.
constexpr GlobalBarrier kPreviousSortToThis{
    .srcStage = Stage::ComputeShader | Stage::IndirectArgs, .srcAccess = Access::ShaderWrite | Access::IndirectArgs, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// The arguments are read both by the shaders and by the indirect dispatches.
constexpr GlobalBarrier kArgsToSort{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs};

// The dispatches reach their buffers through Addr, so the validation tracker only sees what is declared.
ResourceAccess Declared(Buffer buffer, Access access)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = access};
}

}        // namespace

Result<void> RadixSorter::CheckWaveOps(const Capabilities &capabilities, SortMethod method, ShaderVariant variant)
{
	if ((method != SortMethod::Prescan || variant != ShaderVariant::Portable) && !capabilities.waveOps)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported,
		                             std::format("radix sort: {} with {} shaders needs wave operations, which the device does not have",
		                                         method == SortMethod::Prescan ? "prescan" : "integrated scan",
		                                         variant == ShaderVariant::Portable ? "portable" : "subgroup-optimized")});
	}
	return {};
}

Result<RadixSorter> RadixSorter::Create(Device &device, uint32_t maxElements, SortMethod method, ShaderVariant variant, bool allocateValues)
{
	if (const Result<void> supported = CheckWaveOps(device.capabilities(), method, variant); !supported)
	{
		return std::unexpected(supported.error());
	}
	RadixSorter sorter;
	sorter.m_maxElements = maxElements;
	sorter.m_method      = method;
	sorter.m_variant     = variant;
	if (Result<void> created = sorter.CreateResources(device, allocateValues); !created)
	{
		sorter.Destroy(device);
		return std::unexpected(created.error());
	}
	return sorter;
}

uint32_t RadixSorter::MaxElements(const Limits &limits)
{
	// The pairs buffers are the largest, and the shaders reach every byte of them through one Addr.
	const uint64_t addressed = std::min(limits.maxAddrOffset, limits.maxBufferSize) / (2 * sizeof(uint32_t));
	// The shaders round the count up to whole workgroups in 32 bits
	return static_cast<uint32_t>(std::min<uint64_t>(addressed, UINT32_MAX - (kWorkgroupSize - 1)));
}

Result<void> RadixSorter::CreateResources(Device &device, bool allocateValues)
{
	// Sizes are never zero, so a capacity of 0 still gets valid buffers.
	const uint64_t elements   = std::max(m_maxElements, 1u);
	const uint64_t workgroups = std::min<uint64_t>((elements + kWorkgroupSize - 1) / kWorkgroupSize, kMaxSortWorkgroups);
	const uint64_t scanCount  = workgroups * kRadixSortBins;
	const uint64_t scanGroups = (scanCount + kScanBlockSize - 1) / kScanBlockSize;
	const uint64_t pairsSize  = elements * 2 * sizeof(uint32_t);

	const uint32_t limit = MaxElements(device.capabilities().limits);
	if (m_maxElements > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("radix sort: {} elements exceed the device's limit of {}", m_maxElements, limit)});
	}

	struct BufferToCreate
	{
		Buffer    &buffer;
		BufferDesc desc;
	};
	std::vector<BufferToCreate> buffers{
	    {m_pairs[0], {.size = pairsSize, .usage = BufferUsage::ShaderWrite, .label = "radix-sort pairs 0"}},
	    {m_pairs[1], {.size = pairsSize, .usage = BufferUsage::ShaderWrite, .label = "radix-sort pairs 1"}},
	    {m_count[0], {.size = sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "radix-sort count"}},
	    {m_args, {.size = sizeof(SortArgs), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "radix-sort args"}},
	    {m_histograms, {.size = scanCount * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "radix-sort histograms"}},
	    {m_blockSums, {.size = scanGroups * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "radix-sort block sums"}},
	};
	if (allocateValues)
	{
		buffers.push_back({m_sortedValues[0], {.size = elements * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "radix-sort values"}});
	}
	for (const BufferToCreate &toCreate : buffers)
	{
		Result<Buffer> buffer = device.createBuffer(toCreate.desc);
		if (!buffer)
		{
			return std::unexpected(buffer.error());
		}
		toCreate.buffer = *buffer;
		m_baseBytes += toCreate.desc.size;
	}

	const bool prescan = m_method == SortMethod::Prescan;
	const bool waves   = m_variant == ShaderVariant::SubgroupOptimized;

	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kRadixSortLibrary, "radix-sort");
	if (!library)
	{
		return std::unexpected(library.error());
	}
	// Loaded only for the sorters that take entries from it.
	ShaderLibrary waveLibrary;
	if (waves || !prescan)
	{
		Result<ShaderLibrary> loaded = device.loadShaderLibrary(embedded::kRadixSortWavesLibrary, "radix-sort waves");
		if (!loaded)
		{
			device.destroy(*library);
			return std::unexpected(loaded.error());
		}
		waveLibrary = *loaded;
	}

	struct PipelineToCreate
	{
		Pipeline     &pipeline;
		ShaderLibrary library;
		const char   *entry;
	};
	std::vector<PipelineToCreate> pipelines{
	    {m_writeSortArgs, *library, "writeSortArgs"},
	    waves ? PipelineToCreate{m_histogram, waveLibrary, "histogramWaves"} : PipelineToCreate{m_histogram, *library, "histogram"},
	};
	if (prescan)
	{
		pipelines.push_back(waves ? PipelineToCreate{m_scanBlocks, waveLibrary, "scanBlocksWaves"} : PipelineToCreate{m_scanBlocks, *library, "scanBlocks"});
		pipelines.push_back(waves ? PipelineToCreate{m_scanBlockSums, waveLibrary, "scanBlockSumsWaves"} : PipelineToCreate{m_scanBlockSums, *library, "scanBlockSums"});
		pipelines.push_back({m_addBlockOffsets, *library, "addBlockOffsets"});
		pipelines.push_back({m_scatterPairs, *library, "scatterPairs"});
		if (allocateValues)
		{
			pipelines.push_back({m_scatterValues, *library, "scatterValues"});
		}
	}
	else
	{
		pipelines.push_back({m_scatterPairs, waveLibrary, "scatterPairsIntegrated"});
		if (allocateValues)
		{
			pipelines.push_back({m_scatterValues, waveLibrary, "scatterValuesIntegrated"});
		}
	}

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
	if (waveLibrary.bits != 0)
	{
		device.destroy(waveLibrary);
	}
	device.destroy(*library);
	return result;
}

void RadixSorter::Destroy(Device &device)
{
	// A failed Create leaves null handles, which destroy does not accept.
	RemoveSlot(device);
	for (Buffer *buffer : {&m_pairs[0], &m_pairs[1], &m_count[0], &m_sortedValues[0], &m_args, &m_histograms, &m_blockSums})
	{
		if (buffer->bits != 0)
		{
			device.destroy(*buffer);
			*buffer = {};
		}
	}
	for (Pipeline *pipeline : {&m_writeSortArgs, &m_histogram, &m_scanBlocks, &m_scanBlockSums, &m_addBlockOffsets, &m_scatterPairs, &m_scatterValues})
	{
		if (pipeline->bits != 0)
		{
			device.destroy(*pipeline);
			*pipeline = {};
		}
	}
	m_sortedPairIdx = 0;
	m_baseBytes     = 0;
}

Result<void> RadixSorter::AddSlot(Device &device)
{
	if (m_count[1].bits != 0)
	{
		return {};
	}
	const uint64_t size  = std::max(m_maxElements, 1u) * sizeof(uint32_t);
	Result<Buffer> count = device.createBuffer({.size = sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "radix-sort count 2"});
	if (!count)
	{
		return std::unexpected(count.error());
	}
	Result<Buffer> sortedValues = device.createBuffer({.size = size, .usage = BufferUsage::ShaderWrite, .label = "radix-sort values 2"});
	if (!sortedValues)
	{
		device.destroy(*count);
		return std::unexpected(sortedValues.error());
	}
	m_count[1]        = *count;
	m_sortedValues[1] = *sortedValues;
	m_slot1Bytes      = sizeof(uint32_t) + size;
	return {};
}

void RadixSorter::RemoveSlot(Device &device)
{
	for (Buffer *buffer : {&m_count[1], &m_sortedValues[1]})
	{
		if (buffer->bits != 0)
		{
			device.destroy(*buffer);
			*buffer = {};
		}
	}
	m_slot1Bytes = 0;
	m_slot       = 0;
}

void RadixSorter::Record(Device &device, CommandList &list, uint32_t passes)
{
	assert(m_sortedValues[m_slot].bits != 0 && m_scatterValues.bits != 0);
	RecordInternal(device, list, passes, false);
}

void RadixSorter::RecordPairs(Device &device, CommandList &list, uint32_t passes)
{
	RecordInternal(device, list, passes, true);
}

void RadixSorter::RecordInternal(Device &device, CommandList &list, uint32_t passes, bool keepPairs)
{
	assert(passes >= 1 && passes <= 4);
	passes          = std::clamp(passes, 1u, 4u);
	m_sortedPairIdx = keepPairs ? (passes & 1u) : 0u;

	RadixSortRoot root{
	    .args        = device.address(m_args),
	    .count       = device.address(Count()),
	    .histograms  = device.address(m_histograms),
	    .blockSums   = device.address(m_blockSums),
	    .maxElements = m_maxElements,
	};
	const Addr sortGroups = root.args + offsetof(SortArgs, sortGroups);
	const Addr scanGroups = root.args + offsetof(SortArgs, scanGroups);

	constexpr Access kRead      = Access::ShaderRead;
	constexpr Access kWrite     = Access::ShaderWrite;
	constexpr Access kReadWrite = Access::ShaderRead | Access::ShaderWrite;

	const auto barrier = [&list](const GlobalBarrier &global) {
		list.barrier(std::array{global});
	};
	const auto bind = [&list, &root](Pipeline pipeline) {
		list.setPipeline(pipeline);
		list.pushRoot(root);
	};

	barrier(kPreviousSortToThis);
	bind(m_writeSortArgs);
	list.declareAccess(std::array{Declared(Count(), kRead), Declared(m_args, kWrite)});
	list.dispatch(1, 1, 1);
	barrier(kArgsToSort);

	for (uint32_t pass = 0; pass < passes; ++pass)
	{
		const bool isLastPass    = pass == passes - 1;
		const bool scatterValues = isLastPass && !keepPairs;

		const Buffer input  = m_pairs[pass % 2];
		const Buffer output = scatterValues ? SortedValues() : m_pairs[(pass + 1) % 2];
		root.shift          = pass * kBitsPerPass;
		root.pairs          = device.address(input);
		root.output         = device.address(output);

		bind(m_histogram);
		list.declareAccess(std::array{Declared(m_args, kRead), Declared(input, kRead), Declared(m_histograms, kWrite)});
		list.dispatchIndirect(sortGroups);
		barrier(kDispatchToDispatch);

		if (m_method == SortMethod::Prescan)
		{
			bind(m_scanBlocks);
			list.declareAccess(std::array{Declared(m_args, kRead), Declared(m_histograms, kReadWrite), Declared(m_blockSums, kWrite)});
			list.dispatchIndirect(scanGroups);
			barrier(kDispatchToDispatch);

			bind(m_scanBlockSums);
			list.declareAccess(std::array{Declared(m_args, kRead), Declared(m_blockSums, kReadWrite)});
			list.dispatch(1, 1, 1);
			barrier(kDispatchToDispatch);

			bind(m_addBlockOffsets);
			list.declareAccess(std::array{Declared(m_args, kRead), Declared(m_blockSums, kRead), Declared(m_histograms, kReadWrite)});
			list.dispatchIndirect(scanGroups);
			barrier(kDispatchToDispatch);
		}

		bind(scatterValues ? m_scatterValues : m_scatterPairs);
		list.declareAccess(std::array{Declared(m_args, kRead), Declared(m_histograms, kRead), Declared(input, kRead), Declared(output, kWrite)});
		list.dispatchIndirect(sortGroups);
		if (!isLastPass)
		{
			barrier(kDispatchToDispatch);
		}
	}
}

}        // namespace msplat::rojo
