import RojoRHI;

#include "RadixSortCommon.slang"

// The radix sort entries that use wave operations. histogramWaves, scanBlocksWaves and scanBlockSumsWaves
// replace histogram, scanBlocks and scanBlockSums of RadixSort.slang. The ...Integrated scatters take raw
// histograms, so a pass is one histogram and one of them.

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
// Stored wave-major [ownHist * 256 + bin] so distinct bins hit distinct shared-memory banks (zero 8-way conflicts).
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
    const uint histBase = ownHist * RADIX_SORT_BINS;

    const uint wgSpan = args.numBlocksPerWorkgroup * WORKGROUP_SIZE;
    const uint baseElem = wid * wgSpan + lid;

    for (uint block = 0u; block < args.numBlocksPerWorkgroup; ++block)
    {
        const uint elemId = baseElem + block * WORKGROUP_SIZE;
        const bool inBounds = elemId < args.numElements;
        uint bin = 0u;
        if (inBounds)
        {
            const uint key = rojoRHI::load<uint2>(root.pairs, elemId).x;
            bin = (key >> root.shift) & (RADIX_SORT_BINS - 1u);
        }
        // Coalesce lanes matching lane 0's bin into a single wave atomic (huge win on skewed high bytes)
        const uint firstBin = WaveReadLaneFirst(bin);
        const uint matchCount = WaveActiveSum((inBounds && bin == firstBin) ? 1u : 0u);
        if (WaveIsFirstLane() && matchCount > 0u)
        {
            InterlockedAdd(waveHist[histBase + firstBin], matchCount);
        }
        if (inBounds && bin != firstBin)
        {
            InterlockedAdd(waveHist[histBase + bin], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread `lid` sums bin `lid`
    uint count = 0;
    [unroll]
    for (uint i = 0; i < WAVE_HISTOGRAMS; ++i)
    {
        count += waveHist[i * RADIX_SORT_BINS + lid];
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

    // Vectorized uint4 scan when numElements is a multiple of 4 (always true for scanBlocksWaves)
    if ((numElements & 3u) == 0u)
    {
        const uint idx4 = firstElement >> 2;
        const uint num4 = numElements >> 2;
        const uint4 v = (idx4 < num4) ? rojoRHI::load<uint4>(data, idx4) : uint4(0u);
        const uint threadSum = v.x + v.y + v.z + v.w;
        const uint basePrefix = groupExclusiveSum(lid, wave, threadSum);
        if (idx4 < num4)
        {
            const uint p0 = basePrefix;
            const uint p1 = p0 + v.x;
            const uint p2 = p1 + v.y;
            const uint p3 = p2 + v.z;
            rojoRHI::store<uint4>(data, idx4, uint4(p0, p1, p2, p3));
        }
        return;
    }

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

// The histogram holds raw bin-major counts [bin * numWorkgroups + wg]. Each wave cooperatively sums its
// assigned bins along the contiguous workgroup dimension (coalesced uint4 reads when numWorkgroups % 4 == 0),
// then prefix-sums the 256 bin totals and scatters using waveHist as bank-conflict-free bitflags
// [flagsBin * 256 + binID] so this file never instantiates RadixSortCommon's binFlags array on Metal.
void scatterIntegrated(uint lid, uint wid, bool valuesOnly)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    const uint wave = takeWaveNumber(lid);
    GroupMemoryBarrierWithGroupSync();
    const uint numWaves = waveCounter;
    const uint lane = WavePrefixSum(1u);
    const uint waveSize = WaveActiveSum(1u);

    const uint numWorkgroups = args.numWorkgroups;
    const bool aligned4 = (numWorkgroups & 3u) == 0u;
    const uint numWorkgroups4 = numWorkgroups >> 2;

    for (uint b = wave; b < RADIX_SORT_BINS; b += numWaves)
    {
        uint binSum = 0u;
        uint earlier = 0u;
        if (aligned4)
        {
            const uint base4 = b * numWorkgroups4;
            for (uint j4 = lane; j4 < numWorkgroups4; j4 += waveSize)
            {
                const uint4 v = rojoRHI::load<uint4>(root.histograms, base4 + j4);
                const uint j = j4 << 2;
                binSum += v.x + v.y + v.z + v.w;
                earlier += (j + 0u < wid) ? v.x : 0u;
                earlier += (j + 1u < wid) ? v.y : 0u;
                earlier += (j + 2u < wid) ? v.z : 0u;
                earlier += (j + 3u < wid) ? v.w : 0u;
            }
        }
        else
        {
            const uint base = b * numWorkgroups;
            for (uint j = lane; j < numWorkgroups; j += waveSize)
            {
                const uint count = rojoRHI::load<uint>(root.histograms, base + j);
                binSum += count;
                earlier += (j < wid) ? count : 0u;
            }
        }
        const uint total = WaveActiveSum(binSum);
        const uint earlierTotal = WaveActiveSum(earlier);
        if (WaveIsFirstLane())
        {
            waveHist[b] = total;
            localOffsets[b] = earlierTotal;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // One bin per thread in the order in which groupExclusiveSum adds
    const uint bin = groupExclusiveSum(lid, wave, 1u);
    const uint binCount = waveHist[bin];
    const uint earlierCount = localOffsets[bin];
    const uint binPrefix = groupExclusiveSum(lid, wave, binCount);
    localOffsets[bin] = binPrefix + earlierCount;

    // Zero waveHist before reusing it as flagsBin-major bitflags [flagsBin * 256 + binID]
    [unroll]
    for (uint k = 0; k < WORKGROUP_SIZE / 32; ++k)
    {
        waveHist[k * RADIX_SORT_BINS + lid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint flagsBin = lid >> 5;
    const uint flagsBit = 1u << (lid & 31u);
    const uint wgBase = wid * args.numBlocksPerWorkgroup * WORKGROUP_SIZE + lid;

    for (uint index = 0u; index < args.numBlocksPerWorkgroup; ++index)
    {
        const uint elementId = wgBase + index * WORKGROUP_SIZE;
        uint2 pair = uint2(0, 0);
        uint binID = 0u;

        if (elementId < args.numElements)
        {
            pair = rojoRHI::load<uint2>(root.pairs, elementId);
            binID = (pair.x >> root.shift) & (RADIX_SORT_BINS - 1u);
            InterlockedOr(waveHist[flagsBin * RADIX_SORT_BINS + binID], flagsBit);
        }
        GroupMemoryBarrierWithGroupSync();

        if (elementId < args.numElements)
        {
            uint prefix = 0u;
            for (uint i = 0u; i < flagsBin; ++i)
            {
                prefix += countbits(waveHist[i * RADIX_SORT_BINS + binID]);
            }
            prefix += countbits(waveHist[flagsBin * RADIX_SORT_BINS + binID] & (flagsBit - 1u));

            const uint outputIdx = localOffsets[binID] + prefix;
            if (valuesOnly)
            {
                rojoRHI::store<uint>(root.output, outputIdx, pair.y);
            }
            else
            {
                rojoRHI::store<uint2>(root.output, outputIdx, pair);
            }
        }

        uint blockCount = 0u;
        [unroll]
        for (uint k = 0u; k < WORKGROUP_SIZE / 32; ++k)
        {
            blockCount += countbits(waveHist[k * RADIX_SORT_BINS + lid]);
        }
        GroupMemoryBarrierWithGroupSync();

        if (index + 1u < args.numBlocksPerWorkgroup)
        {
            localOffsets[lid] += blockCount;
            [unroll]
            for (uint k = 0u; k < WORKGROUP_SIZE / 32; ++k)
            {
                waveHist[k * RADIX_SORT_BINS + lid] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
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
