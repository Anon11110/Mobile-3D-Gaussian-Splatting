#include "radix_sorter.h"
#include "test_support.h"
#include <algorithm>
#include <random>
#include <string>
#include <string_view>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;
using SortMethod    = RadixSorter::SortMethod;
using ShaderVariant = RadixSorter::ShaderVariant;

namespace
{

struct Pair
{
	uint32_t key;
	uint32_t value;
};

constexpr uint32_t kUntouched = 0xDEADBEEF;

struct Combination
{
	SortMethod    method;
	ShaderVariant variant;
	const char   *name;
};

constexpr std::array kCombinations{
    Combination{SortMethod::Prescan, ShaderVariant::Portable, "prescan, portable"},
    Combination{SortMethod::Prescan, ShaderVariant::SubgroupOptimized, "prescan, subgroup optimised"},
    Combination{SortMethod::IntegratedScan, ShaderVariant::Portable, "integrated scan, portable"},
    Combination{SortMethod::IntegratedScan, ShaderVariant::SubgroupOptimized, "integrated scan, subgroup optimised"},
};

// The copies before a sort follow the sort and the copies of the one before it.
constexpr GlobalBarrier kAfterPreviousSort{
    .srcStage = Stage::ComputeShader | Stage::Copy, .srcAccess = Access::ShaderWrite | Access::CopyWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite};

RadixSorter CreateSorter(Device &device, const Combination &combination, uint32_t capacity)
{
	return RadixSorter::Create(device, capacity, combination.method, combination.variant).value();
}

std::vector<Pair> RandomPairs(uint32_t size, uint32_t seed, uint32_t keyMask)
{
	std::mt19937      random(seed);
	std::vector<Pair> pairs(size);
	for (uint32_t i = 0; i < size; ++i)
	{
		pairs[i] = {static_cast<uint32_t>(random()) & keyMask, i};
	}
	return pairs;
}

// Records the upload of the inputs, the sort, and a copy of all `capacity` output values to the returned buffer.
Buffer RecordSort(Device &device, CommandList &list, Transfer &transfer, RadixSorter &sorter, const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity, uint32_t passes = 4)
{
	const std::array toCompute{kCopyToCompute};
	const std::array toCopy{kComputeToCopy};

	transfer.Upload(list, std::span(pairs), sorter.Pairs());
	transfer.Upload(list, std::span<const uint32_t>(&count, 1), sorter.Count());
	list.fillBuffer(sorter.SortedValues(), 0, capacity * sizeof(uint32_t), kUntouched);
	list.barrier(toCompute);
	sorter.Record(device, list, passes);
	list.barrier(toCopy);
	return transfer.Readback(list, sorter.SortedValues(), capacity * sizeof(uint32_t));
}

// As RecordSort, after or before another sort in the same list, ordering nothing but the sorter's public
// buffers, each by itself.
Buffer RecordSortWithBufferBarriers(Device &device, CommandList &list, Transfer &transfer, RadixSorter &sorter, const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity)
{
	const Buffer     values = sorter.SortedValues();
	const std::array afterEarlierSort{
	    BufferBarrier{.buffer = sorter.Pairs(), .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite},
	    BufferBarrier{.buffer = sorter.Count(), .srcStage = Stage::ComputeShader, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite},
	    BufferBarrier{.buffer = values, .srcStage = Stage::ComputeShader | Stage::Copy, .srcAccess = Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}};
	const std::array toSort{
	    BufferBarrier{.buffer = sorter.Pairs(), .srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite},
	    BufferBarrier{.buffer = sorter.Count(), .srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead},
	    BufferBarrier{.buffer = values, .srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderWrite}};
	const std::array toReadback{
	    BufferBarrier{.buffer = values, .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead}};

	list.barrier({}, afterEarlierSort, {});
	transfer.Upload(list, std::span(pairs), sorter.Pairs());
	transfer.Upload(list, std::span<const uint32_t>(&count, 1), sorter.Count());
	list.fillBuffer(values, 0, capacity * sizeof(uint32_t), kUntouched);
	list.barrier({}, toSort, {});
	sorter.Record(device, list);
	list.barrier({}, toReadback, {});
	return transfer.Readback(list, values, capacity * sizeof(uint32_t));
}

// Sorts on the GPU with a sorter of the given capacity and returns all `capacity` output values.
std::vector<uint32_t> SortOnGpu(Device &device, const Combination &combination, const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity, uint32_t passes = 4)
{
	RadixSorter sorter = CreateSorter(device, combination, capacity);
	Fence       fence  = device.createFence(0, "sorted").value();

	std::vector<uint32_t> sorted;
	{
		Transfer transfer(device);
		device.beginFrame();
		CommandList list     = device.acquireCommandList(QueueType::Graphics, "sort");
		Buffer      readback = RecordSort(device, list, transfer, sorter, pairs, count, capacity, passes);
		SubmitAndWait(device, list, fence);
		sorted = transfer.Read<uint32_t>(readback, capacity);
	}
	device.destroy(fence);
	sorter.Destroy(device);
	return sorted;
}

// Compares against std::stable_sort of `pairs`, and checks that nothing is written past them.
bool MatchesStableSort(std::vector<Pair> pairs, const std::vector<uint32_t> &sorted)
{
#ifndef MSPLAT_ROJO_NULL
	std::stable_sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) { return a.key < b.key; });
	for (size_t i = 0; i < sorted.size(); ++i)
	{
		const uint32_t expected = i < pairs.size() ? pairs[i].value : kUntouched;
		if (sorted[i] != expected)
		{
			std::cerr << pairs.size() << " pairs, index " << i << ": ";
		}
		ROJO_ASSERT_EQ(expected, sorted[i]);
	}
#endif
	return true;
}

// Sorts `pairs` with every combination of method and shader variant, and names each one that fails.
bool SortsLikeStableSort(const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	bool matches = true;
	for (const Combination &combination : kCombinations)
	{
		if (!MatchesStableSort(pairs, SortOnGpu(test.device, combination, pairs, count, capacity)))
		{
			std::cerr << "with " << combination.name << std::endl;
			matches = false;
		}
	}
	return matches;
}

bool SortsLikeStableSort(uint32_t count, uint32_t capacity, uint32_t keyMask)
{
	// A count above the capacity sorts only the pairs that fit.
	return SortsLikeStableSort(RandomPairs(std::min(count, capacity), count + keyMask, keyMask), count, capacity);
}

// Sorts with two passes, which look at the low 16 bits of a key, with every combination.
bool SortsByTheLowHalf(uint32_t count, uint32_t keyMask)
{
	const std::vector<Pair> pairs = RandomPairs(count, count + 1, keyMask);
	std::vector<Pair>       low   = pairs;
	for (Pair &pair : low)
	{
		pair.key &= 0xFFFF;
	}
	const uint32_t capacity = count + 10;        // Past the count, nothing is written

	TestDevice test;
	ROJO_ASSERT(test.valid);
	bool matches = true;
	for (const Combination &combination : kCombinations)
	{
		if (!MatchesStableSort(low, SortOnGpu(test.device, combination, pairs, count, capacity, 2)))
		{
			std::cerr << "with " << combination.name << std::endl;
			matches = false;
		}
	}
	return matches;
}

// Pairs whose key is `key` of their index.
template <class Key>
std::vector<Pair> KeyedPairs(uint32_t size, Key key)
{
	std::vector<Pair> pairs(size);
	for (uint32_t i = 0; i < size; ++i)
	{
		pairs[i] = {key(i), i};
	}
	return pairs;
}

}        // namespace

// Sizes around one workgroup (256), one scan block (1,024) and the 256-workgroup limit (65,536).
ROJO_TEST(RadixSortHandlesWorkgroupBoundaries)
{
	for (uint32_t count : {1u, 255u, 256u, 257u, 1023u, 1024u, 1025u, 65535u, 65536u, 65537u})
	{
		ROJO_ASSERT(SortsLikeStableSort(count, count, 0xFFFFFFFF));
	}
	return true;
}

ROJO_TEST(RadixSortHandlesManyElements)
{
	return SortsLikeStableSort(1'000'003, 1'000'003, 0xFFFFFFFF);
}

ROJO_TEST(RadixSortKeepsOrderOfEqualKeys)
{
	return SortsLikeStableSort(100'000, 100'000, 0x07000007);
}

// 3,000 pairs fit in 12 workgroups; 100,000 give each of the 256 workgroups two blocks.
ROJO_TEST(RadixSortKeepsOrderWhenAllKeysAreEqual)
{
	for (uint32_t count : {3000u, 100'000u})
	{
		ROJO_ASSERT(SortsLikeStableSort(KeyedPairs(count, [](uint32_t) { return 0xA5A5A5A5u; }), count, count));
	}
	return true;
}

ROJO_TEST(RadixSortOrdersKeysThatDifferInOneByte)
{
	for (uint32_t mask : {0xFF000000u, 0x000000FFu})
	{
		ROJO_ASSERT(SortsLikeStableSort(100'000, 100'000, mask));
	}
	return true;
}

ROJO_TEST(RadixSortOrdersReversedInput)
{
	constexpr uint32_t kCount = 100'000;
	// Distinct descending keys that reach the top byte.
	const std::vector<Pair> pairs = KeyedPairs(kCount, [](uint32_t i) { return (kCount - 1 - i) * 42'949u; });
	return SortsLikeStableSort(pairs, kCount, kCount);
}

// The keys differ above 16 bits, which two passes ignore. With the narrow mask many low halves are equal, so
// their order shows that the sort is stable.
ROJO_TEST(RadixSortOfTwoPassesIgnoresTheHighHalfOfKeys)
{
	for (uint32_t count : {0u, 1u, 3000u, 100'000u})
	{
		ROJO_ASSERT(SortsByTheLowHalf(count, 0xFFFFFFFF));
		ROJO_ASSERT(SortsByTheLowHalf(count, 0xFFFF0307));
	}
	return true;
}

ROJO_TEST(RadixSortStopsAtCount)
{
	return SortsLikeStableSort(1000, 5000, 0xFFFFFFFF);
}

ROJO_TEST(RadixSortOfNothingWritesNothing)
{
	return SortsLikeStableSort(0, 1000, 0xFFFFFFFF);
}

ROJO_TEST(RadixSortClampsCountToCapacity)
{
	for (uint32_t count : {1001u, 0xFFFFFFFFu})
	{
		ROJO_ASSERT(SortsLikeStableSort(count, 1000, 0xFFFFFFFF));
	}
	return true;
}

// One sorter records a sort in every frame while an earlier one may still be running.
ROJO_TEST(RadixSortRunsAgainWhileAnEarlierSortIsInFlight)
{
	constexpr uint32_t   kCapacity = 100'000;
	constexpr std::array counts{100'000u, 257u, 65'537u, 0u, 1u, 70'000u};

	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device &device  = test.device;
	bool    matches = true;

	for (const Combination &combination : kCombinations)
	{
		RadixSorter sorter = CreateSorter(device, combination, kCapacity);
		Fence       fence  = device.createFence(0, "sorted").value();

		{
			Transfer                                     transfer(device);
			std::array<std::vector<Pair>, counts.size()> pairs;
			std::array<Buffer, counts.size()>            readbacks;

			for (uint32_t frame = 0; frame < counts.size(); ++frame)
			{
				pairs[frame] = RandomPairs(counts[frame], frame, 0xFFFFFFFF);
				device.beginFrame();
				CommandList list = device.acquireCommandList(QueueType::Graphics, "sort");
				list.barrier(std::array{kAfterPreviousSort});
				readbacks[frame] = RecordSort(device, list, transfer, sorter, pairs[frame], counts[frame], kCapacity);
				Submit(device, list, fence, frame + 1);
			}
			device.wait({fence, counts.size()}, UINT64_MAX);

			for (uint32_t frame = 0; frame < counts.size(); ++frame)
			{
				if (!MatchesStableSort(pairs[frame], transfer.Read<uint32_t>(readbacks[frame], kCapacity)))
				{
					std::cerr << "with " << combination.name << std::endl;
					matches = false;
				}
			}
		}
		device.destroy(fence);
		sorter.Destroy(device);
	}
	return matches;
}

// The second sort has fewer pairs than the first, so every buffer still holds the first one's data.
ROJO_TEST(RadixSortRunsTwiceInOneList)
{
	constexpr uint32_t      kCapacity = 70'000;
	const std::vector<Pair> first     = RandomPairs(kCapacity, 1, 0xFFFFFFFF);
	const std::vector<Pair> second    = RandomPairs(3000, 2, 0x00FF00FF);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device  = test.device;
	bool    matches = true;

	for (const Combination &combination : kCombinations)
	{
		RadixSorter sorter = CreateSorter(device, combination, kCapacity);
		Fence       fence  = device.createFence(0, "sorted").value();

		{
			Transfer transfer(device);
			device.beginFrame();
			CommandList  list        = device.acquireCommandList(QueueType::Graphics, "sort");
			const Buffer firstSorted = RecordSort(device, list, transfer, sorter, first, kCapacity, kCapacity);
			list.barrier(std::array{kAfterPreviousSort});
			const Buffer secondSorted = RecordSort(device, list, transfer, sorter, second, 3000, kCapacity);
			SubmitAndWait(device, list, fence);

			if (!MatchesStableSort(first, transfer.Read<uint32_t>(firstSorted, kCapacity)) ||
			    !MatchesStableSort(second, transfer.Read<uint32_t>(secondSorted, kCapacity)))
			{
				std::cerr << "with " << combination.name << std::endl;
				matches = false;
			}
		}
		device.destroy(fence);
		sorter.Destroy(device);
	}
	return matches;
}

// radix_sorter.h asks a caller to order only the buffers it can name. The sorter's own, which the first sort
// wrote too, are its to order.
ROJO_TEST(RadixSortRunsTwiceWithOnlyBufferBarriers)
{
	constexpr uint32_t      kCapacity = 70'000;
	const std::vector<Pair> first     = RandomPairs(kCapacity, 1, 0xFFFFFFFF);
	const std::vector<Pair> second    = RandomPairs(3000, 2, 0x00FF00FF);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device  = test.device;
	bool    matches = true;

	for (const Combination &combination : kCombinations)
	{
		RadixSorter sorter = CreateSorter(device, combination, kCapacity);
		Fence       fence  = device.createFence(0, "sorted").value();

		{
			Transfer transfer(device);
			device.beginFrame();
			CommandList  list         = device.acquireCommandList(QueueType::Graphics, "sort");
			const Buffer firstSorted  = RecordSortWithBufferBarriers(device, list, transfer, sorter, first, kCapacity, kCapacity);
			const Buffer secondSorted = RecordSortWithBufferBarriers(device, list, transfer, sorter, second, 3000, kCapacity);
			SubmitAndWait(device, list, fence);

			if (!MatchesStableSort(first, transfer.Read<uint32_t>(firstSorted, kCapacity)) ||
			    !MatchesStableSort(second, transfer.Read<uint32_t>(secondSorted, kCapacity)))
			{
				std::cerr << "with " << combination.name << std::endl;
				matches = false;
			}
		}
		device.destroy(fence);
		sorter.Destroy(device);
	}
	return matches;
}

// All combinations sort alike, so what was selected shows only in the pipelines: how many there are, and their
// labels, which are their entry points. With validation, destroyDevice names each one that is still live.
ROJO_TEST(RadixSortUsesTheRequestedMethodAndVariant)
{
	constexpr std::array<std::string_view, 11> kEntries{"writeSortArgs", "histogram", "histogramWaves", "scanBlocks", "scanBlocksWaves", "scanBlockSums",
	                                                    "scanBlockSumsWaves", "addBlockOffsets", "scatterPairs", "scatterValues", "scatterPairsIntegrated"};
	// In the order of kCombinations
	const std::array<std::vector<std::string_view>, 4> selected{{
	    {"writeSortArgs", "histogram", "scanBlocks", "scanBlockSums", "addBlockOffsets", "scatterPairs", "scatterValues"},
	    {"writeSortArgs", "histogramWaves", "scanBlocksWaves", "scanBlockSumsWaves", "addBlockOffsets", "scatterPairs", "scatterValues"},
	    {"writeSortArgs", "histogram", "scatterPairsIntegrated", "scatterValuesIntegrated"},
	    {"writeSortArgs", "histogramWaves", "scatterPairsIntegrated", "scatterValuesIntegrated"},
	}};

	for (size_t i = 0; i < kCombinations.size(); ++i)
	{
		TestDevice test;
		ROJO_ASSERT(test.valid);
		const uint64_t before = test.device.counters().pipelinesCreated;
		// Left for destroyDevice
		CreateSorter(test.device, kCombinations[i], 1000);
		ROJO_ASSERT_EQ(uint64_t(selected[i].size()), test.device.counters().pipelinesCreated - before);

		std::string messages;
		setMessageCallback([](MessageSeverity, std::string_view message, void *user) { static_cast<std::string *>(user)->append(message); }, &messages);
		destroyDevice(test.device);
		setMessageCallback(nullptr, nullptr);
		test.valid = false;

		if (TestDevice::kValidation)
		{
			for (std::string_view entry : kEntries)
			{
				const bool expected = std::ranges::find(selected[i], entry) != selected[i].end();
				const bool live     = messages.find("\"" + std::string(entry) + "\"") != std::string::npos;
				if (expected != live)
				{
					std::cerr << kCombinations[i].name << ": " << entry << (live ? " was created" : " was not created") << std::endl;
					return false;
				}
			}
		}
	}
	return true;
}

// The buffers of a sorter without room for anything are still valid, and its sort writes no value.
ROJO_TEST(RadixSortWithACapacityOfZeroSortsNothing)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	for (const Combination &combination : kCombinations)
	{
		Result<RadixSorter> sorter = RadixSorter::Create(device, 0, combination.method, combination.variant);
		ROJO_ASSERT(sorter.has_value());
		Fence fence = device.createFence(0, "sorted").value();

		{
			Transfer transfer(device);
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "sort");
			// The values buffer still holds one element
			const Buffer readback = RecordSort(device, list, transfer, *sorter, {}, 0, 1);
			SubmitAndWait(device, list, fence);
#ifndef MSPLAT_ROJO_NULL
			ROJO_ASSERT_EQ(kUntouched, transfer.Read<uint32_t>(readback, 1)[0]);
#endif
		}
		device.destroy(fence);
		sorter->Destroy(device);
	}
	return true;
}

// Record also works on a compute list, which takes no barrier with a graphics stage.
ROJO_TEST(RadixSortRunsOnTheComputeQueue)
{
	constexpr uint32_t      kCount = 3000;
	const std::vector<Pair> pairs  = RandomPairs(kCount, 7, 0xFFFFFFFF);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device  = test.device;
	bool    matches = true;

	for (const Combination &combination : kCombinations)
	{
		RadixSorter sorter = CreateSorter(device, combination, kCount);
		Fence       fence  = device.createFence(0, "sorted").value();

		{
			Transfer transfer(device);
			device.beginFrame();
			CommandList  list     = device.acquireCommandList(QueueType::Compute, "sort");
			const Buffer readback = RecordSort(device, list, transfer, sorter, pairs, kCount, kCount);
			list.end();
			const std::array done{FenceValue{fence, 1}};
			device.queue(QueueType::Compute).submit(std::array{list}, {}, done);
			// A frame's work on other queues is joined into its graphics work
			device.queue(QueueType::Graphics).submit({}, done);
			device.endFrame();
			device.wait({fence, 1}, UINT64_MAX);

			if (!MatchesStableSort(pairs, transfer.Read<uint32_t>(readback, kCount)))
			{
				std::cerr << "with " << combination.name << std::endl;
				matches = false;
			}
		}
		device.destroy(fence);
		sorter.Destroy(device);
	}
	return matches;
}

// Only the portable prescan runs without wave operations.
ROJO_TEST(RadixSortChecksWaveOps)
{
	Capabilities capabilities{};
	capabilities.waveOps = true;
	for (const Combination &combination : kCombinations)
	{
		ROJO_ASSERT(RadixSorter::CheckWaveOps(capabilities, combination.method, combination.variant).has_value());
	}

	capabilities.waveOps = false;
	for (const Combination &combination : kCombinations)
	{
		const Result<void> supported = RadixSorter::CheckWaveOps(capabilities, combination.method, combination.variant);
		if (combination.method == SortMethod::Prescan && combination.variant == ShaderVariant::Portable)
		{
			ROJO_ASSERT(supported.has_value());
		}
		else
		{
			ROJO_ASSERT(!supported.has_value());
			ROJO_ASSERT(supported.error().category == ErrorCategory::Unsupported);
			const std::string &message = supported.error().message;
			ROJO_ASSERT(message.find("wave") != std::string::npos);
			ROJO_ASSERT(message.find(combination.method == SortMethod::Prescan ? "prescan" : "integrated scan") != std::string::npos);
			ROJO_ASSERT(message.find(combination.variant == ShaderVariant::Portable ? "portable" : "subgroup-optimized") != std::string::npos);
		}
	}
	return true;
}

// A device may have a largest buffer below the reach of an address, or above it.
ROJO_TEST(RadixSortElementCountFitsOneBufferAndOneAddr)
{
	Limits limits{};
	limits.maxBufferSize = 536'870'912;        // 512 MiB
	limits.maxAddrOffset = uint64_t(1) << 40;
	ROJO_ASSERT_EQ(uint32_t(67'108'864), RadixSorter::MaxElements(limits));

	limits.maxBufferSize = uint64_t(1) << 40;
	limits.maxAddrOffset = 536'870'912;
	ROJO_ASSERT_EQ(uint32_t(67'108'864), RadixSorter::MaxElements(limits));

	limits.maxAddrOffset = uint64_t(1) << 40;
	// Room to round up to whole workgroups of 256 without a wrap
	ROJO_ASSERT_EQ(uint32_t(4'294'967'040), RadixSorter::MaxElements(limits));
	return true;
}

// RecordPairs keeps both keys and values in SortedPairs(), without allocating a separate values buffer.
ROJO_TEST(RadixSortPairsKeepsSortedKeysAndValues)
{
	constexpr uint32_t      kCount = 4099;
	const std::vector<Pair> pairs  = RandomPairs(kCount, 19, 0xFFFFFFFF);
	std::vector<Pair>       expected4(pairs);
	std::ranges::stable_sort(expected4, {}, &Pair::key);
	std::vector<Pair> expected2(pairs);
	std::ranges::stable_sort(expected2, {}, [](const Pair &p) { return p.key & 0xFFFFu; });

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	for (const Combination &combination : kCombinations)
	{
		RadixSorter sorter = RadixSorter::Create(device, kCount, combination.method, combination.variant, false).value();
		Fence       fence  = device.createFence(0, "sort pairs").value();
		uint64_t    value  = 0;
		for (const auto &[passes, expected] : {std::pair{4u, &expected4}, std::pair{2u, &expected2}})
		{
			Transfer transfer(device);
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "sort pairs");
			transfer.Upload(list, std::span(pairs), sorter.Pairs());
			transfer.Upload(list, std::span<const uint32_t>(&kCount, 1), sorter.Count());
			list.barrier(std::array{kCopyToCompute});
			sorter.RecordPairs(device, list, passes);
			list.barrier(std::array{kComputeToCopy});
			const Buffer readback = transfer.Readback(list, sorter.SortedPairs(), kCount * sizeof(Pair));
			Submit(device, list, fence, ++value);
			device.wait({fence, value}, UINT64_MAX);
#ifndef MSPLAT_ROJO_NULL
			const std::vector<Pair> actual = transfer.Read<Pair>(readback, kCount);
			for (uint32_t i = 0; i < kCount; ++i)
			{
				if (actual[i].key != (*expected)[i].key || actual[i].value != (*expected)[i].value)
				{
					std::cerr << combination.name << " (" << passes << " passes) at " << i << ": expected (" << (*expected)[i].key << ", " << (*expected)[i].value
					          << "), got (" << actual[i].key << ", " << actual[i].value << ")" << std::endl;
					device.destroy(fence);
					sorter.Destroy(device);
					return false;
				}
			}
#endif
		}
		device.destroy(fence);
		sorter.Destroy(device);
	}
	return true;
}

// Thoroughly validates RecordPairs for 2-pass (16-bit), 3-pass (24-bit), and 4-pass (32-bit) sorts across
// Prescan/IntegratedScan and Portable/SubgroupOptimized (gated on caps.waveOps), including stability on
// equal low bits, partial counts, distinct ScratchPairs()/SortedPairs() aliasing, and sequential pass switching.
ROJO_TEST(RadixSortPairsMultiPassChecksSortedAndScratch)
{
	struct PassCase
	{
		uint32_t passes;
		uint32_t passMask;
	};
	constexpr std::array kPassCases{
	    PassCase{2u, 0x0000FFFFu},
	    PassCase{3u, 0x00FFFFFFu},
	    PassCase{4u, 0xFFFFFFFFu},
	};
	constexpr std::array kCounts{0u, 1u, 255u, 257u, 1025u, 4099u, 65537u};
	constexpr uint32_t   kMaxCount = 65537u;
	constexpr uint32_t   kExtraCap = 64u;
	constexpr uint32_t   kCapacity = kMaxCount + kExtraCap;

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Capabilities &caps = device.capabilities();
	for (const Combination &combination : kCombinations)
	{
		if (!RadixSorter::CheckWaveOps(caps, combination.method, combination.variant).has_value())
		{
			continue;
		}

		RadixSorter sorter = RadixSorter::Create(device, kCapacity, combination.method, combination.variant, false).value();
		Fence       fence  = device.createFence(0, "sort pairs multipass").value();
		uint64_t    value  = 0;

		for (uint32_t count : kCounts)
		{
			const uint32_t          seed = count * 31u + 17u;
			const std::vector<Pair> pairs =
			    (count > 0 && (count & 1u) != 0u) ? RandomPairs(count, seed, 0xFFFFFFFFu) : RandomPairs(count, seed, 0xFF07030Fu);

			for (const PassCase &pc : kPassCases)
			{
				std::vector<Pair> expected(pairs);
				std::ranges::stable_sort(expected, {}, [mask = pc.passMask](const Pair &p) { return p.key & mask; });

				Transfer transfer(device);
				device.beginFrame();
				CommandList list = device.acquireCommandList(QueueType::Graphics, "sort pairs multipass");
				if (!pairs.empty())
				{
					transfer.Upload(list, std::span(pairs), sorter.Pairs());
					// RojoRHI tracks copy writes at whole-buffer granularity; order Upload before tail fillBuffer.
					list.barrier(std::array{GlobalBarrier{
					    .srcStage  = Stage::Copy,
					    .srcAccess = Access::CopyWrite,
					    .dstStage  = Stage::Copy,
					    .dstAccess = Access::CopyWrite}});
				}
				// Sentinel past count verifies nothing beyond count is overwritten in SortedPairs().
				// SortedPairs()/ScratchPairs() reflect the previous call's parity, so pick the non-Pairs() buffer explicitly.
				const Buffer   otherBuf   = (sorter.ScratchPairs().bits != sorter.Pairs().bits) ? sorter.ScratchPairs() : sorter.SortedPairs();
				const uint32_t tailOffset = count * sizeof(Pair);
				const uint32_t tailBytes  = kExtraCap * sizeof(Pair);
				if (count < kCapacity)
				{
					const uint64_t fillBytes = std::min<uint64_t>(tailBytes, uint64_t(kCapacity - count) * sizeof(Pair));
					list.fillBuffer(sorter.Pairs(), tailOffset, fillBytes, kUntouched);
					list.fillBuffer(otherBuf, tailOffset, fillBytes, kUntouched);
				}
				transfer.Upload(list, std::span<const uint32_t>(&count, 1), sorter.Count());
				list.barrier(std::array{kCopyToCompute});
				sorter.RecordPairs(device, list, pc.passes);

				const Buffer sortedBuf  = sorter.SortedPairs();
				const Buffer scratchBuf = sorter.ScratchPairs();
				const Buffer inputBuf   = sorter.Pairs();
				ROJO_ASSERT(sortedBuf.bits != 0 && scratchBuf.bits != 0);
				ROJO_ASSERT(sortedBuf.bits != scratchBuf.bits);
				if ((pc.passes & 1u) == 0u)
				{
					ROJO_ASSERT_EQ(inputBuf.bits, sortedBuf.bits);
					ROJO_ASSERT(inputBuf.bits != scratchBuf.bits);
				}
				else
				{
					ROJO_ASSERT(inputBuf.bits != sortedBuf.bits);
					ROJO_ASSERT_EQ(inputBuf.bits, scratchBuf.bits);
				}

				const uint32_t readCount = count + (count < kCapacity ? std::min(kExtraCap, kCapacity - count) : 0u);
				list.barrier(std::array{kComputeToCopy});
				const Buffer readback = transfer.Readback(list, sortedBuf, uint64_t(readCount) * sizeof(Pair));
				Submit(device, list, fence, ++value);
				device.wait({fence, value}, UINT64_MAX);

#ifndef MSPLAT_ROJO_NULL
				const std::vector<Pair> actual = transfer.Read<Pair>(readback, readCount);
				for (uint32_t i = 0; i < count; ++i)
				{
					if (actual[i].key != expected[i].key || actual[i].value != expected[i].value)
					{
						std::cerr << combination.name << " (" << pc.passes << " passes, count=" << count << ") at " << i
						          << ": expected (" << expected[i].key << ", " << expected[i].value << "), got ("
						          << actual[i].key << ", " << actual[i].value << ")" << std::endl;
						device.destroy(fence);
						sorter.Destroy(device);
						return false;
					}
				}
				if (pc.passes == 3u)
				{
					for (uint32_t i = count; i < readCount; ++i)
					{
						if (actual[i].key != kUntouched || actual[i].value != kUntouched)
						{
							std::cerr << combination.name << " (3 passes, count=" << count << ") overwrote tail at " << i << std::endl;
							device.destroy(fence);
							sorter.Destroy(device);
							return false;
						}
					}
				}
#endif
			}
		}

		// Back-to-back odd -> even -> odd switching on the same sorter verifies m_sortedPairIdx never goes stale.
		const uint32_t          switchCount = 3001u;
		const std::vector<Pair> switchPairs = RandomPairs(switchCount, 991u, 0xFFFFFFFFu);
		for (uint32_t passes : {3u, 2u, 3u, 4u})
		{
			const uint32_t    mask = (passes == 4u) ? 0xFFFFFFFFu : ((1u << (passes * 8u)) - 1u);
			std::vector<Pair> expected(switchPairs);
			std::ranges::stable_sort(expected, {}, [mask](const Pair &p) { return p.key & mask; });

			Transfer transfer(device);
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "sort pairs switch");
			transfer.Upload(list, std::span(switchPairs), sorter.Pairs());
			transfer.Upload(list, std::span<const uint32_t>(&switchCount, 1), sorter.Count());
			list.barrier(std::array{kCopyToCompute});
			sorter.RecordPairs(device, list, passes);
			ROJO_ASSERT(sorter.SortedPairs().bits != sorter.ScratchPairs().bits);
			list.barrier(std::array{kComputeToCopy});
			const Buffer readback = transfer.Readback(list, sorter.SortedPairs(), switchCount * sizeof(Pair));
			Submit(device, list, fence, ++value);
			device.wait({fence, value}, UINT64_MAX);
#ifndef MSPLAT_ROJO_NULL
			const std::vector<Pair> actual = transfer.Read<Pair>(readback, switchCount);
			for (uint32_t i = 0; i < switchCount; ++i)
			{
				if (actual[i].key != expected[i].key || actual[i].value != expected[i].value)
				{
					std::cerr << combination.name << " switch (" << passes << " passes) at " << i << std::endl;
					device.destroy(fence);
					sorter.Destroy(device);
					return false;
				}
			}
#endif
		}

		device.destroy(fence);
		sorter.Destroy(device);
	}
	return true;
}

// Exercises both aligned-4 and unaligned workgroup counts in coalesced IntegratedScan, plus nearly-uniform
// waves (31 matching lanes + 1 outlier) and partial tail waves in histogramWaves.
ROJO_TEST(RadixSortHandlesSkewedAndPartialWaveHistograms)
{
	for (uint32_t count : {768u, 787u, 1024u, 1280u, 1792u, 2048u, 65536u})
	{
		const std::vector<Pair> pairs = KeyedPairs(count, [](uint32_t i) {
			const uint32_t wave = i / 32u;
			const uint32_t lane = i % 32u;
			// 31 lanes share the wave's high bytes while 1 lane differs, and the low byte varies.
			const uint32_t base = (lane == 19u) ? ((wave + 7u) & 0xFFu) : (wave & 0x03u);
			return (base << 24) | ((base ^ 0x5Au) << 16) | ((i * 37u) & 0xFFFFu);
		});
		ROJO_ASSERT(SortsLikeStableSort(pairs, count, count));
	}
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// Only the null backend's limit is small enough to reach: it is D3D12's 536,870,911 bytes per Addr,
// which holds 67,108,863 pairs of 8 bytes.
ROJO_TEST(RadixSortRefusesPairsPastTheReachOfAnAddr)
{
	constexpr uint32_t kLargest = 67'108'863;

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const Combination &combination : kCombinations)
	{
		Result<RadixSorter> largest = RadixSorter::Create(test.device, kLargest, combination.method, combination.variant);
		ROJO_ASSERT(largest.has_value());
		largest->Destroy(test.device);

		Result<RadixSorter> tooLarge = RadixSorter::Create(test.device, kLargest + 1, combination.method, combination.variant);
		ROJO_ASSERT(!tooLarge.has_value());
		ROJO_ASSERT(tooLarge.error().category == ErrorCategory::Unsupported);
	}
	return true;
}
#endif
