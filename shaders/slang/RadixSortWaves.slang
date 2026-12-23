import RojoRHI;

#include "RadixSortCommon.slang"

// The radix sort entries that use wave operations. histogramWaves, scanBlocksWaves and scanBlockSumsWaves
// replace histogram, scanBlocks and scanBlockSums of RadixSort.slang. The ...Integrated scatters take raw
// histograms, so a pass is one histogram and one of them.
//
// Keep WaveGetLaneCount and WaveGetLaneIndex out of functions that several entries call: in Metal source from
// Slang 2026.14, only one of those entries fills them in.

// ---- Sums with wave operations ----
//
// Nothing ties a thread index to a wave or to a lane, lane counts vary and waves may be partly filled.
// So each wave takes a number from a counter, and threads are ordered by wave number, then by lane.
//
// Call these two only where all threads of the group arrive together. After a branch such as
// if (WaveIsFirstLane()), Vulkan promises only then that a wave is whole again.

groupshared uint blockTotalSum;
groupshared uint waveCounter;
groupshared uint waveSums[WORKGROUP_SIZE]; // By wave number; a wave may hold a single thread

// Returns the number of the thread's wave, below the group's wave count. Includes a group barrier.
uint takeWaveNumber(uint lid)
{
    if (lid == 0)
    {
        waveCounter = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint taken = 0;
    if (WaveIsFirstLane())
    {
        InterlockedAdd(waveCounter, 1u, taken);
    }
    return WaveReadLaneFirst(taken);
}

// Exclusive prefix sum of `value` over the group, in the order above. Leaves the group's total in blockTotalSum.
uint groupExclusiveSum(uint lid, uint wave, uint value)
{
    const uint sumOfWave = WaveActiveSum(value);
    const uint sumOfEarlierLanes = WavePrefixSum(value);
    if (WaveIsFirstLane())
    {
        waveSums[wave] = sumOfWave;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid == 0)
    {
        uint sumOfEarlierWaves = 0;
        for (uint i = 0; i < waveCounter; ++i)
        {
            const uint sum = waveSums[i];
            waveSums[i] = sumOfEarlierWaves;
            sumOfEarlierWaves += sum;
        }
        blockTotalSum = sumOfEarlierWaves;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint result = waveSums[wave] + sumOfEarlierLanes;
    // The next call writes waveSums again
    GroupMemoryBarrierWithGroupSync();
    return result;
}

// ---- Histogram ----

// Waves add into separate histograms to spread the atomics. A group has 8 waves of 32 lanes; more waves share.
#define WAVE_HISTOGRAMS 8

groupshared uint waveHist[RADIX_SORT_BINS * WAVE_HISTOGRAMS];

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void histogramWaves(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    for (uint i = lid; i < RADIX_SORT_BINS * WAVE_HISTOGRAMS; i += WORKGROUP_SIZE)
    {
        waveHist[i] = 0u;
    }
    // Its barrier also covers the zeroes above
    const uint ownHist = takeWaveNumber(lid) % WAVE_HISTOGRAMS;

    const uint wgSpan = args.numBlocksPerWorkgroup * WORKGROUP_SIZE;
    const uint baseElem = wid * wgSpan + lid;

    for (uint block = 0u; block < args.numBlocksPerWorkgroup; ++block)
    {
        const uint elemId = baseElem + block * WORKGROUP_SIZE;
        if (elemId < args.numElements)
        {
            const uint key = rojoRHI::load<uint2>(root.pairs, elemId).x;
            const uint bin = (key >> root.shift) & (RADIX_SORT_BINS - 1);
            InterlockedAdd(waveHist[bin * WAVE_HISTOGRAMS + ownHist], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread `lid` sums bin `lid`
    uint count = 0;
    for (uint i = 0; i < WAVE_HISTOGRAMS; ++i)
    {
        count += waveHist[lid * WAVE_HISTOGRAMS + i];
    }
    rojoRHI::store<uint>(root.histograms, lid * args.numWorkgroups + wid, count);
}

// ---- Prefix scan of the histogram ----

// scanBlock with wave sums. A thread handles the elements at its place in (wave, lane) order, not at its
// thread index, so that the sums run in element order.
void scanBlockWaves(rojoRHI::Addr data, uint numElements, uint lid, uint wid)
{
    const uint wave = takeWaveNumber(lid);
    const uint place = groupExclusiveSum(lid, wave, 1u);
    const uint firstElement = wid * SCAN_BLOCK_SIZE + place * ELEMENTS_PER_THREAD;

    uint values[ELEMENTS_PER_THREAD];
    uint threadSum = 0;

    [unroll]
    for (uint i = 0; i < ELEMENTS_PER_THREAD; ++i)
    {
        const uint idx = firstElement + i;
        values[i] = (idx < numElements) ? rojoRHI::load<uint>(data, idx) : 0;
        threadSum += values[i];
    }

    uint currentPrefix = groupExclusiveSum(lid, wave, threadSum);

    [unroll]
    for (uint i = 0; i < ELEMENTS_PER_THREAD; ++i)
    {
        const uint idx = firstElement + i;
        if (idx < numElements)
        {
            rojoRHI::store<uint>(data, idx, currentPrefix);
            currentPrefix += values[i];
        }
    }
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scanBlocksWaves(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    scanBlockWaves(root.histograms, args.numScanElements, lid, wid);

    if (lid == 0)
    {
        rojoRHI::store<uint>(root.blockSums, wid, blockTotalSum);
    }
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scanBlockSumsWaves(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    scanBlockWaves(root.blockSums, args.numScanWorkgroups, groupThreadId.x, groupId.x);
}

// ---- Scatter with its own scan ----

// The histogram holds raw counts, so each workgroup adds up its own offsets: the elements of all lower
// digits, then those of the same digit in earlier workgroups. There are as many bins as threads.
void scatterIntegrated(uint lid, uint wid, bool valuesOnly)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    // One bin for each thread, in the order in which groupExclusiveSum adds
    const uint wave = takeWaveNumber(lid);
    const uint bin = groupExclusiveSum(lid, wave, 1u);

    uint earlierCount = 0;
    uint binCount = 0;
    for (uint j = 0; j < args.numWorkgroups; ++j)
    {
        const uint count = rojoRHI::load<uint>(root.histograms, bin * args.numWorkgroups + j);
        earlierCount += (j < wid) ? count : 0;
        binCount += count;
    }

    localOffsets[bin] = groupExclusiveSum(lid, wave, binCount) + earlierCount;
    GroupMemoryBarrierWithGroupSync();

    scatterBlocks(lid, wid, root, args, valuesOnly);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scatterPairsIntegrated(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    scatterIntegrated(groupThreadId.x, groupId.x, false);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scatterValuesIntegrated(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    scatterIntegrated(groupThreadId.x, groupId.x, true);
}
