import RojoRHI;

// GPU radix sort of (key, value) pairs, 8 bits per pass, without wave operations.
// C++ side: src/rojo/radix_sorter.cpp.
//
// Each pass runs histogram, scanBlocks, scanBlockSums, addBlockOffsets and a scatter.
// The histogram is stored bin-major: [bin0: WG0..WGn | bin1: WG0..WGn | ... ].

#define WORKGROUP_SIZE 256
#define RADIX_SORT_BINS 256
#define MAX_SORT_WORKGROUPS 256
#define ELEMENTS_PER_THREAD 4
#define SCAN_BLOCK_SIZE (WORKGROUP_SIZE * ELEMENTS_PER_THREAD)

// Matches RadixSortRoot in C++. Each entry reads only the fields it needs.
struct RadixSortRoot
{
    rojoRHI::Addr args;       // One SortArgs
    rojoRHI::Addr count;      // One uint: the requested element count
    rojoRHI::Addr pairs;      // uint2(key, value), input of this pass
    rojoRHI::Addr output;     // uint2 pairs, or uint values in the last pass
    rojoRHI::Addr histograms;
    rojoRHI::Addr blockSums;
    uint shift;
    uint maxElements;
    uint pad0;
    uint pad1;
};

// Matches SortArgs in C++. Written by writeSortArgs, then also read as indirect dispatch arguments.
struct SortArgs
{
    uint numElements;
    uint numWorkgroups;
    uint numBlocksPerWorkgroup;
    uint numScanElements;
    uint numScanWorkgroups;
    uint pad0;
    uint pad1;
    uint pad2;
    // Byte 32: histogram and scatter dispatch
    uint sortGroupsX;
    uint sortGroupsY;
    uint sortGroupsZ;
    // Byte 44: scanBlocks and addBlockOffsets dispatch
    uint scanGroupsX;
    uint scanGroupsY;
    uint scanGroupsZ;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void writeSortArgs()
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();

    SortArgs args = {};
    args.numElements = min(rojoRHI::load<uint>(root.count, 0), root.maxElements);

    // An empty sort still dispatches one workgroup, which writes no output.
    args.numWorkgroups = clamp((args.numElements + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, 1u, MAX_SORT_WORKGROUPS);

    const uint elementsPerWorkgroup = (args.numElements + args.numWorkgroups - 1) / args.numWorkgroups;
    args.numBlocksPerWorkgroup = max((elementsPerWorkgroup + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, 1u);

    args.numScanElements = args.numWorkgroups * RADIX_SORT_BINS;
    args.numScanWorkgroups = (args.numScanElements + SCAN_BLOCK_SIZE - 1) / SCAN_BLOCK_SIZE;

    args.sortGroupsX = args.numWorkgroups;
    args.sortGroupsY = 1;
    args.sortGroupsZ = 1;
    args.scanGroupsX = args.numScanWorkgroups;
    args.scanGroupsY = 1;
    args.scanGroupsZ = 1;

    rojoRHI::store<SortArgs>(root.args, 0, args);
}

// ---- Histogram ----

groupshared uint ldsHist[RADIX_SORT_BINS];

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void histogram(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    ldsHist[lid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    const uint wgSpan = args.numBlocksPerWorkgroup * WORKGROUP_SIZE;
    const uint baseElem = wid * wgSpan + lid;

    for (uint block = 0u; block < args.numBlocksPerWorkgroup; ++block)
    {
        const uint elemId = baseElem + block * WORKGROUP_SIZE;
        if (elemId < args.numElements)
        {
            const uint key = rojoRHI::load<uint2>(root.pairs, elemId).x;
            const uint bin = (key >> root.shift) & (RADIX_SORT_BINS - 1);
            InterlockedAdd(ldsHist[bin], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    rojoRHI::store<uint>(root.histograms, lid * args.numWorkgroups + wid, ldsHist[lid]);
}

// ---- Prefix scan of the histogram ----

groupshared uint threadSums[WORKGROUP_SIZE];
groupshared uint scanTemp[WORKGROUP_SIZE];
groupshared uint blockTotalSum;

// Blelloch exclusive scan of threadSums.
void sharedMemoryExclusiveScan(uint lid)
{
    const uint n = WORKGROUP_SIZE;

    scanTemp[lid] = threadSums[lid];
    GroupMemoryBarrierWithGroupSync();

    // Up-sweep
    uint offset = 1;
    for (uint d = n >> 1; d > 0; d >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lid < d)
        {
            const uint ai = offset * (2 * lid + 1) - 1;
            const uint bi = offset * (2 * lid + 2) - 1;
            scanTemp[bi] += scanTemp[ai];
        }
        offset *= 2;
    }

    if (lid == 0)
    {
        blockTotalSum = scanTemp[n - 1];
        scanTemp[n - 1] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // Down-sweep
    for (uint d = 1; d < n; d *= 2)
    {
        offset >>= 1;
        GroupMemoryBarrierWithGroupSync();
        if (lid < d)
        {
            const uint ai = offset * (2 * lid + 1) - 1;
            const uint bi = offset * (2 * lid + 2) - 1;
            const uint temp = scanTemp[ai];
            scanTemp[ai] = scanTemp[bi];
            scanTemp[bi] += temp;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    threadSums[lid] = scanTemp[lid];
    GroupMemoryBarrierWithGroupSync();
}

// Replaces block `wid` of `data` with its exclusive prefix sum. Leaves the block's total in blockTotalSum.
void scanBlock(rojoRHI::Addr data, uint numElements, uint lid, uint wid)
{
    const uint firstElement = wid * SCAN_BLOCK_SIZE + lid * ELEMENTS_PER_THREAD;

    uint values[ELEMENTS_PER_THREAD];
    uint threadSum = 0;

    [unroll]
    for (uint i = 0; i < ELEMENTS_PER_THREAD; ++i)
    {
        const uint idx = firstElement + i;
        values[i] = (idx < numElements) ? rojoRHI::load<uint>(data, idx) : 0;
        threadSum += values[i];
    }

    threadSums[lid] = threadSum;
    GroupMemoryBarrierWithGroupSync();

    sharedMemoryExclusiveScan(lid);

    uint currentPrefix = threadSums[lid];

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
void scanBlocks(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    scanBlock(root.histograms, args.numScanElements, lid, wid);

    if (lid == 0)
    {
        rojoRHI::store<uint>(root.blockSums, wid, blockTotalSum);
    }
}

// There are at most 64 block sums, so one workgroup scans them all.
[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scanBlockSums(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    scanBlock(root.blockSums, args.numScanWorkgroups, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void addBlockOffsets(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    const uint blockStart = wid * SCAN_BLOCK_SIZE;
    const uint offset = rojoRHI::load<uint>(root.blockSums, wid);

    for (uint i = lid; i < SCAN_BLOCK_SIZE; i += WORKGROUP_SIZE)
    {
        const uint idx = blockStart + i;
        if (idx < args.numScanElements)
        {
            rojoRHI::store<uint>(root.histograms, idx, rojoRHI::load<uint>(root.histograms, idx) + offset);
        }
    }
}

// ---- Scatter ----

struct BinFlags
{
    uint flags[WORKGROUP_SIZE / 32];
};
groupshared uint localOffsets[RADIX_SORT_BINS];
groupshared BinFlags binFlags[RADIX_SORT_BINS];

// Moves each element to its place for this digit, one block of 256 at a time to stay stable.
void scatter(uint lid, uint wid, bool valuesOnly)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    localOffsets[lid] = rojoRHI::load<uint>(root.histograms, lid * args.numWorkgroups + wid);
    GroupMemoryBarrierWithGroupSync();

    const uint flagsBin = lid / 32;
    const uint flagsBit = 1u << (lid % 32);

    for (uint index = 0; index < args.numBlocksPerWorkgroup; index++)
    {
        const uint elementId = wid * args.numBlocksPerWorkgroup * WORKGROUP_SIZE + index * WORKGROUP_SIZE + lid;

        [unroll]
        for (int i = 0; i < WORKGROUP_SIZE / 32; i++)
        {
            binFlags[lid].flags[i] = 0U;
        }
        GroupMemoryBarrierWithGroupSync();

        uint2 pair = uint2(0, 0);
        uint binID = 0;

        if (elementId < args.numElements)
        {
            pair = rojoRHI::load<uint2>(root.pairs, elementId);
            binID = (pair.x >> root.shift) & (RADIX_SORT_BINS - 1);
            InterlockedOr(binFlags[binID].flags[flagsBin], flagsBit);
        }
        GroupMemoryBarrierWithGroupSync();

        if (elementId < args.numElements)
        {
            // Rank among the earlier elements of this block with the same digit
            uint prefix = 0;
            for (uint i = 0; i < WORKGROUP_SIZE / 32; i++)
            {
                const uint bits = binFlags[binID].flags[i];
                const uint fullCount = countbits(bits);
                const uint partialCount = countbits(bits & (flagsBit - 1));
                prefix += (i < flagsBin) ? fullCount : 0U;
                prefix += (i == flagsBin) ? partialCount : 0U;
            }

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
        GroupMemoryBarrierWithGroupSync();

        // Thread `lid` advances the offset of bin `lid` for the next block
        uint count = 0;
        for (uint k = 0; k < WORKGROUP_SIZE / 32; k++)
        {
            count += countbits(binFlags[lid].flags[k]);
        }
        localOffsets[lid] += count;
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scatterPairs(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    scatter(groupThreadId.x, groupId.x, false);
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void scatterValues(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    scatter(groupThreadId.x, groupId.x, true);
}
