// Heavy-first tile scheduler with empty-tile skipping: buckets non-empty 32x16 super-tiles by splat count into
// 256 log-linear bins, reverse-scans them in one 256-thread workgroup so heaviest super-tiles dispatch first
// (eliminating long-tail latency), scatters active super-tile indices into `tileOrder`, and writes
// DispatchIndirectArgs {groupsX, groupsY, 1} (+ activeTiles in word 3).
// Uses only 32-bit uint atomics and groupshared prefix scan (zero Float16, zero subgroup ops, zero spin-waits).
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint GROUP_SIZE = 256;
static const uint NUM_BINS = 256;

// Matches TileScheduleRoot in src/rojo/compute_raster.cpp.
struct TileScheduleRoot
{
    rojoRHI::Addr ranges;    // int2(first, end) per tile; (-1, -1) for empty tiles
    rojoRHI::Addr histogram; // uint[256]: zeroed before tileHistogram; holds reverse prefix offsets after tileScanReverse
    rojoRHI::Addr tileOrder; // uint[activeTiles]: heavy-first tile indices written by tileScatter
    rojoRHI::Addr tileArgs;  // uint4(groupsX, groupsY, 1, activeTiles): first 12 B are DispatchIndirectArgs
    uint tileCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Monotonic log-linear mapping from len >= 1 into [0, 255]: 32 exponents (MSB) x 8 mantissa sub-bins.
uint tileBin(uint len)
{
    uint e = firstbithigh(len);
    uint shift = e > 3u ? (e - 3u) : 0u;
    uint m = (len >> shift) & 7u;
    return min((e << 3) | m, NUM_BINS - 1u);
}

groupshared uint sBins[NUM_BINS];

// Counts non-empty tiles per log-linear splat-count bin.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void tileHistogram(uint3 dispatchThreadId : SV_DispatchThreadID, uint lid : SV_GroupIndex)
{
    TileScheduleRoot root = rojoRHI::root<TileScheduleRoot>();
    sBins[lid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint tileId = dispatchThreadId.x;
    if (tileId < root.tileCount)
    {
        int2 range = rojoRHI::load<int2>(root.ranges, tileId);
        if (range.x >= 0 && range.y > range.x)
        {
            uint bin = tileBin(uint(range.y - range.x));
            InterlockedAdd(sBins[bin], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = sBins[lid];
    if (count != 0u)
    {
        rojoRHI::atomicAdd(root.histogram, lid, count);
    }
}

// Single-workgroup reverse Blelloch exclusive scan over the 256 histogram bins so bin 255 (heaviest) starts at rank 0.
// Also writes DispatchIndirectArgs { activeTileCount, 1, 1 } for the tile rasterizer.
[shader("compute")]
[numthreads(NUM_BINS, 1, 1)]
void tileScanReverse(uint lid : SV_GroupIndex)
{
    TileScheduleRoot root = rojoRHI::root<TileScheduleRoot>();
    uint revBin = (NUM_BINS - 1u) - lid;
    sBins[lid] = rojoRHI::load<uint>(root.histogram, revBin);

    // Up-sweep reduction
    [unroll]
    for (uint stride = 1u; stride < NUM_BINS; stride <<= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        uint idx = (lid + 1u) * (stride << 1) - 1u;
        if (idx < NUM_BINS)
        {
            sBins[idx] += sBins[idx - stride];
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (lid == 0u)
    {
        uint activeTiles = sBins[NUM_BINS - 1u];
        // Split into a 2D indirect grid whenever activeTiles > 65,535 to stay within Limits::maxDispatchGroups.
        uint groupsY = activeTiles > 0u ? (activeTiles + 65534u) / 65535u : 1u;
        uint groupsX = activeTiles > 0u ? (activeTiles + groupsY - 1u) / groupsY : 0u;
        rojoRHI::store<uint4>(root.tileArgs, 0, uint4(groupsX, groupsY, 1u, activeTiles));
        sBins[NUM_BINS - 1u] = 0u;
    }

    // Down-sweep exclusive prefix sum
    [unroll]
    for (uint stride = NUM_BINS >> 1; stride >= 1u; stride >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        uint idx = (lid + 1u) * (stride << 1) - 1u;
        if (idx < NUM_BINS)
        {
            uint left = sBins[idx - stride];
            sBins[idx - stride] = sBins[idx];
            sBins[idx] += left;
        }
    }

    GroupMemoryBarrierWithGroupSync();
    rojoRHI::store<uint>(root.histogram, revBin, sBins[lid]);
}

// Scatters each non-empty tile index into its heavy-first rank in `tileOrder`, skipping empty tiles completely.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void tileScatter(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TileScheduleRoot root = rojoRHI::root<TileScheduleRoot>();
    uint tileId = dispatchThreadId.x;
    if (tileId >= root.tileCount)
    {
        return;
    }

    int2 range = rojoRHI::load<int2>(root.ranges, tileId);
    if (range.x >= 0 && range.y > range.x)
    {
        uint bin = tileBin(uint(range.y - range.x));
        uint rank = rojoRHI::atomicAdd(root.histogram, bin, 1u);
        rojoRHI::store<uint>(root.tileOrder, rank, tileId);
    }
}
