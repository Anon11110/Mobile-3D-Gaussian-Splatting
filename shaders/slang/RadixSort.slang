import RojoRHI;

#include "RadixSortCommon.slang"

// GPU radix sort of (key, value) pairs, 8 bits per pass, without wave operations.
// RadixSortWaves.slang has the entries that use them.
//
// Each pass runs histogram, scanBlocks, scanBlockSums, addBlockOffsets and a scatter.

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

groupshared Atomic<uint> ldsHist[RADIX_SORT_BINS];

[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void histogram(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lid = groupThreadId.x;
    const uint wid = groupId.x;

    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    ldsHist[lid].store(0u);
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
            ldsHist[bin].add(1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    rojoRHI::store<uint>(root.histograms, lid * args.numWorkgroups + wid, ldsHist[lid].load());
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

// The histogram has been prefix scanned, so it holds the offsets.
void scatter(uint lid, uint wid, bool valuesOnly)
{
    const RadixSortRoot root = rojoRHI::root<RadixSortRoot>();
    const SortArgs args = rojoRHI::load<SortArgs>(root.args, 0);

    localOffsets[lid] = rojoRHI::load<uint>(root.histograms, lid * args.numWorkgroups + wid);
    GroupMemoryBarrierWithGroupSync();

    scatterBlocks(lid, wid, root, args, valuesOnly);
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
