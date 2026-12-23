#include "radix_sorter.h"
#include "test_support.h"
#include <algorithm>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;

namespace
{

struct Pair
{
	uint32_t key;
	uint32_t value;
};

constexpr uint32_t kUntouched = 0xDEADBEEF;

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
Buffer RecordSort(Device &device, CommandList &list, Transfer &transfer, RadixSorter &sorter, const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity)
{
	const std::array toCompute{kCopyToCompute};
	const std::array toCopy{kComputeToCopy};

	transfer.Upload(list, std::span(pairs), sorter.Pairs());
	transfer.Upload(list, std::span<const uint32_t>(&count, 1), sorter.Count());
	list.fillBuffer(sorter.SortedValues(), 0, capacity * sizeof(uint32_t), kUntouched);
	list.barrier(toCompute);
	sorter.Record(device, list);
	list.barrier(toCopy);
	return transfer.Readback(list, sorter.SortedValues(), capacity * sizeof(uint32_t));
}

// Sorts on the GPU with a sorter of the given capacity and returns all `capacity` output values.
std::vector<uint32_t> SortOnGpu(Device &device, const std::vector<Pair> &pairs, uint32_t count, uint32_t capacity)
{
	RadixSorter sorter = RadixSorter::Create(device, capacity).value();
	Fence       fence  = device.createFence(0, "sorted").value();

	std::vector<uint32_t> sorted;
	{
		Transfer transfer(device);
		device.beginFrame();
		CommandList list     = device.acquireCommandList(QueueType::Graphics, "sort");
		Buffer      readback = RecordSort(device, list, transfer, sorter, pairs, count, capacity);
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
		RHI_ASSERT_EQ(expected, sorted[i]);
	}
#endif
	return true;
}

bool SortsLikeStableSort(uint32_t count, uint32_t capacity, uint32_t keyMask)
{
	// A count above the capacity sorts only the pairs that fit.
	const std::vector<Pair> pairs = RandomPairs(std::min(count, capacity), count + keyMask, keyMask);

	TestDevice test;
	RHI_ASSERT(test.valid);
	return MatchesStableSort(pairs, SortOnGpu(test.device, pairs, count, capacity));
}

}        // namespace

// Sizes around one workgroup (256), one scan block (1,024) and the 256-workgroup limit (65,536).
RHI_TEST(RadixSortHandlesWorkgroupBoundaries)
{
	for (uint32_t count : {1u, 255u, 256u, 257u, 1024u, 1025u, 65536u, 65537u})
	{
		RHI_ASSERT(SortsLikeStableSort(count, count, 0xFFFFFFFF));
	}
	return true;
}

RHI_TEST(RadixSortHandlesManyElements)
{
	return SortsLikeStableSort(1'000'003, 1'000'003, 0xFFFFFFFF);
}

RHI_TEST(RadixSortKeepsOrderOfEqualKeys)
{
	return SortsLikeStableSort(100'000, 100'000, 0x07000007);
}

RHI_TEST(RadixSortStopsAtCount)
{
	return SortsLikeStableSort(1000, 5000, 0xFFFFFFFF);
}

RHI_TEST(RadixSortOfNothingWritesNothing)
{
	return SortsLikeStableSort(0, 1000, 0xFFFFFFFF);
}

RHI_TEST(RadixSortClampsCountToCapacity)
{
	for (uint32_t count : {1001u, 0xFFFFFFFFu})
	{
		RHI_ASSERT(SortsLikeStableSort(count, 1000, 0xFFFFFFFF));
	}
	return true;
}

// One sorter records a sort in every frame while an earlier one may still be running.
RHI_TEST(RadixSortRunsAgainWhileAnEarlierSortIsInFlight)
{
	constexpr uint32_t   kCapacity = 100'000;
	constexpr std::array counts{100'000u, 257u, 65'537u, 0u, 1u, 70'000u};

	TestDevice test(2);
	RHI_ASSERT(test.valid);
	Device     &device = test.device;
	RadixSorter sorter = RadixSorter::Create(device, kCapacity).value();
	Fence       fence  = device.createFence(0, "sorted").value();

	{
		Transfer                                     transfer(device);
		std::array<std::vector<Pair>, counts.size()> pairs;
		std::array<Buffer, counts.size()>            readbacks;
		// The copies of this frame follow the sort and the copies of the one before.
		const std::array afterPreviousFrame{GlobalBarrier{
		    .srcStage = Stage::ComputeShader | Stage::Copy, .srcAccess = Access::ShaderWrite | Access::CopyWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}};

		for (uint32_t frame = 0; frame < counts.size(); ++frame)
		{
			pairs[frame] = RandomPairs(counts[frame], frame, 0xFFFFFFFF);
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "sort");
			list.barrier(afterPreviousFrame);
			readbacks[frame] = RecordSort(device, list, transfer, sorter, pairs[frame], counts[frame], kCapacity);
			Submit(device, list, fence, frame + 1);
		}
		device.wait({fence, counts.size()}, UINT64_MAX);

		for (uint32_t frame = 0; frame < counts.size(); ++frame)
		{
			RHI_ASSERT(MatchesStableSort(pairs[frame], transfer.Read<uint32_t>(readbacks[frame], kCapacity)));
		}
	}
	device.destroy(fence);
	sorter.Destroy(device);
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// Only the null backend's limit is small enough to reach: it is D3D12's 536,870,911 bytes per Addr,
// which holds 67,108,863 pairs of 8 bytes.
RHI_TEST(RadixSortRefusesPairsPastTheReachOfAnAddr)
{
	constexpr uint32_t kLargest = 67'108'863;

	TestDevice test;
	RHI_ASSERT(test.valid);
	Result<RadixSorter> largest = RadixSorter::Create(test.device, kLargest);
	RHI_ASSERT(largest.has_value());
	largest->Destroy(test.device);

	Result<RadixSorter> tooLarge = RadixSorter::Create(test.device, kLargest + 1);
	RHI_ASSERT(!tooLarge.has_value());
	RHI_ASSERT(tooLarge.error().category == ErrorCategory::Unsupported);
	return true;
}
#endif
