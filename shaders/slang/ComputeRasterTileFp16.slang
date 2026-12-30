// Tile-based compute rasterization (FP16 32x16 super-tile + zero-divergence foveated 1x1/2x1/2x2 shading +
// clear-free empty-tile fast path + optional per-pixel depth termination + lightweight GPU stats, gated on
// Capabilities::float16):
// 128 threads/WG = four 32-lane SIMD-groups, each owning one 16x8 sub-tile via 2x2 coarsening (8x4 threads x 2x2
// pixels). Uses a single unified 64-splat batch staging loop (~5.0 KB TGSM <= 16 KB Android floor, minimal code
// footprint & register pressure), WaveActiveBallot on Metal / portable InterlockedOr elsewhere (zero
// GroupNonUniform* on Vulkan), dense live half2 pairing, seam-free block-center foveated shading (rate 0 = exact
// 1x1 quad, rate 1 = 2x1 horizontal midpoint, rate 2 = 2x2 quad center with 2x reduced 8-row staging and
// dual-Gaussian packed half2 exp2), and register-resident FP32 accumulators.
// Kept in a file of its own because Slang emits file-level groupshared arrays in every Metal entry point and
// so its Float16 SPIR-V capability stays isolated from the FP32 fallback and preprocess entries.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint GROUP_SIZE = 128;
static const uint TILE_WIDTH = 32;
static const uint TILE_HEIGHT = 16;
static const uint SUBTILE_WIDTH = 16;
static const uint SUBTILE_HEIGHT = 8;
static const uint BATCH_SIZE = 64;
// Slot BATCH_SIZE (64) is a permanent dead sentinel paired with any lone odd active splat per 32-splat word.
// Stride 66 halves (132 bytes = 33 banks = 1 mod 32) prevents bank conflicts across the 4 rows of an 8x4 patch.
static const uint ROW_STRIDE = BATCH_SIZE + 2;

static const uint SUBTILE_MASK_SHIFT = 28;
static const uint SPLAT_INDEX_MASK = (1u << SUBTILE_MASK_SHIFT) - 1u;

static const half LOG2_MAX_ALPHA_H = half(-0.01449957);   // log2(0.99)
static const half HALF_COLOR_SCALE = half(16.0);          // Power-of-2 scale keeping T * alpha strictly normal in FP16
static const float INV_HALF_COLOR_SCALE = 1.0 / 16.0;

static const uint RASTER_FLAG_FOVEATION_VIS = 1u << 0;
static const uint RASTER_FLAG_DEPTH_TEST    = 1u << 1;
static const uint RASTER_FLAG_COUNTERS      = 1u << 2;

static const uint STATS_FOVEATED_0 = 3u;

struct Gaussian2DFp16
{
    float2 screenPos;
    half2 factorXY;
    half2 factorZOpacity;
    half2 colorRG;
    half2 colorBA;
};

// Matches RasterRoot in src/rojo/compute_raster.cpp.
struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedSplats;
    rojoRHI::Addr ranges;
    rojoRHI::Addr tileOrder;
    rojoRHI::Addr tileArgs;
    rojoRHI::Addr stats;
    float4 depthUnproject;
    float2 foveaCenter;
    float foveaInnerRadius;
    float foveaOuterRadius;
    float stopTransmittance;
    float minLog2Alpha;
    uint2 size;
    uint tilesX;
    uint tileCount;
    uint dispatchGroupsX;
    uint output;
    uint depthView;
    uint rasterFlags;
    uint pad0;
    uint pad1;
};

// ~5.0 KB total threadgroup memory (allows up to 6 TGs/core = 768 threads/core on Apple9's 32 KB TGSM!).
groupshared half sPeak[TILE_HEIGHT][ROW_STRIDE];
groupshared half sOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared half sSlope[ROW_STRIDE];
groupshared half sDepth[ROW_STRIDE];
groupshared half2 sColorRG[BATCH_SIZE];
groupshared half2 sColorBNeg1[BATCH_SIZE];
#if defined(ROJORHI_TARGET_METAL)
groupshared uint sSubMask[4][2];
#else
groupshared uint sSubMask[2][4][2];
#endif
groupshared uint sAnyActive[2];

// Tile-uniform aspect-compensated shading rate: 0 = 1x1 (fovea), 1 = 2x1 (mid ring), 2 = 2x2 (periphery).
uint computeTileRate(RasterRoot root, uint tileX, uint tileY)
{
    if (!(root.foveaOuterRadius > 0.0))
    {
        return 0u;
    }
    float w = max(float(root.size.x), 1.0);
    float h = max(float(root.size.y), 1.0);
    float tcX = float(tileX * TILE_WIDTH) + 0.5 * float(TILE_WIDTH);
    float tcY = float(tileY * TILE_HEIGHT) + 0.5 * float(TILE_HEIGHT);
    float gx = root.foveaCenter.x * w;
    float gy = root.foveaCenter.y * h;
    float2 rel = float2((tcX - gx) / (1.15 * h), (tcY - gy) / h);
    float r = length(rel) * 2.0;
    if (r <= root.foveaInnerRadius)
    {
        return 0u;
    }
    if (r <= root.foveaOuterRadius)
    {
        return 1u;
    }
    return 2u;
}

float loadOpaqueLinearZ(RasterRoot root, uint2 px, bool inBounds)
{
    if (!inBounds)
    {
        return 0.0;
    }
    float d = rojoRHI::texture2D<float>(root.depthView).Load(int3(int2(px), 0));
    if (d >= 1.0)
    {
        return 1e30;
    }
    float denom = root.depthUnproject.z - d * root.depthUnproject.w;
    if (abs(denom) < 1e-12)
    {
        return 1e30;
    }
    float z = (root.depthUnproject.x - d * root.depthUnproject.y) / denom;
    return (z > 0.0) ? z : 1e30;
}

// Optional subtle debug tint per foveation ring + crisp thin ring boundary indicator (only when bit 0 is set).
float4 applyFoveationVis(RasterRoot root, uint2 px, uint rate, float4 premul)
{
    float w = max(float(root.size.x), 1.0);
    float h = max(float(root.size.y), 1.0);
    float gx = root.foveaCenter.x * w;
    float gy = root.foveaCenter.y * h;
    float2 rel = float2((float(px.x) + 0.5 - gx) / (1.15 * h), (float(px.y) + 0.5 - gy) / h);
    float rPix = length(rel) * 2.0;

    float4 outVal = premul;
    if (rate == 1u)
    {
        outVal.rgb = outVal.rgb * 0.88 + float3(0.02, 0.11, 0.13);
        outVal.a = max(outVal.a, 0.14);
    }
    else if (rate == 2u)
    {
        outVal.rgb = outVal.rgb * 0.88 + float3(0.15, 0.08, 0.01);
        outVal.a = max(outVal.a, 0.16);
    }
    if (root.foveaInnerRadius > 0.0 && abs(rPix - root.foveaInnerRadius) < 0.008)
    {
        outVal = float4(0.10, 0.95, 1.00, max(outVal.a, 0.90));
    }
    else if (abs(rPix - root.foveaOuterRadius) < 0.008)
    {
        outVal = float4(1.00, 0.65, 0.10, max(outVal.a, 0.90));
    }
    return outVal;
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void rasterizeFp16(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();

    uint rank = group.y * root.dispatchGroupsX + group.x;
    if (rank >= root.tileCount)
    {
        return;
    }

    uint activeTiles = rojoRHI::load<uint4>(root.tileArgs, 0).w;
    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;

    uint subId = lid >> 5;
    uint subX = subId & 1u;
    uint subY = subId >> 1;
    uint lane = lid & 31u;
    uint tx = lane & 7u;
    uint ty = lane >> 3;

    uint localX0 = subX * SUBTILE_WIDTH + tx * 2u;
    uint localY0 = subY * SUBTILE_HEIGHT + ty * 2u;
    uint localY1 = localY0 + 1u;
    uint2 pixel00 = uint2(tileX * TILE_WIDTH + localX0, tileY * TILE_HEIGHT + localY0);

    bool inX0 = pixel00.x < root.size.x;
    bool inX1 = (pixel00.x + 1u) < root.size.x;
    bool inY0 = pixel00.y < root.size.y;
    bool inY1 = (pixel00.y + 1u) < root.size.y;

    uint rate = computeTileRate(root, tileX, tileY);
    bool visEnabled = (root.rasterFlags & RASTER_FLAG_FOVEATION_VIS) != 0u && (root.foveaOuterRadius > 0.0);

    // Clear-free empty-tile fast path: write transparent premultiplied (0, 0, 0, 0) and exit immediately.
    if (rank >= activeTiles)
    {
        float4 empty = float4(0.0, 0.0, 0.0, 0.0);
        if (visEnabled)
        {
            if (inX0 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00, applyFoveationVis(root, pixel00, rate, empty));
            if (inX1 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), applyFoveationVis(root, pixel00 + uint2(1u, 0u), rate, empty));
            if (inX0 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), applyFoveationVis(root, pixel00 + uint2(0u, 1u), rate, empty));
            if (inX1 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), applyFoveationVis(root, pixel00 + uint2(1u, 1u), rate, empty));
        }
        else
        {
            if (inX0 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00, empty);
            if (inX1 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), empty);
            if (inX0 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), empty);
            if (inX1 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), empty);
        }
        return;
    }

    if (lid == 0u && (root.rasterFlags & RASTER_FLAG_COUNTERS) != 0u)
    {
        rojoRHI::atomicAdd(root.stats, STATS_FOVEATED_0 + rate, 1u);
    }

    int2 range = rojoRHI::load<int2>(root.ranges, tileId);
    bool depthEnabled = (root.rasterFlags & RASTER_FLAG_DEPTH_TEST) != 0u;
    half minLog2AlphaH = half(root.minLog2Alpha);
    half stopTScaledH = half(root.stopTransmittance * float(HALF_COLOR_SCALE));

    float4 oz4 = float4(1e30, 1e30, 1e30, 1e30);
    float maxQuadOpaqueZ = 1e30;
    if (depthEnabled)
    {
        oz4.x = loadOpaqueLinearZ(root, pixel00, inX0 && inY0);
        oz4.y = loadOpaqueLinearZ(root, pixel00 + uint2(1u, 0u), inX1 && inY0);
        oz4.z = loadOpaqueLinearZ(root, pixel00 + uint2(0u, 1u), inX0 && inY1);
        oz4.w = loadOpaqueLinearZ(root, pixel00 + uint2(1u, 1u), inX1 && inY1);
        maxQuadOpaqueZ = max(max(oz4.x, oz4.y), max(oz4.z, oz4.w));
    }
    float depthBreakZ = maxQuadOpaqueZ * 1.005;

    // Single shared accumulator set reused across rate 0 (all 4), rate 1 (00=row0, 01=row1), and rate 2 (00=quad).
    float3 acc00 = float3(0.0, 0.0, 0.0);
    float3 acc10 = float3(0.0, 0.0, 0.0);
    float3 acc01 = float3(0.0, 0.0, 0.0);
    float3 acc11 = float3(0.0, 0.0, 0.0);
    bool alive00 = (rate == 0u) ? (inX0 && inY0) : (rate == 1u) ? (inY0 && (inX0 || inX1)) : ((inX0 || inX1) && (inY0 || inY1));
    bool alive10 = (rate == 0u) ? (inX1 && inY0) : false;
    bool alive01 = (rate == 0u) ? (inX0 && inY1) : (rate == 1u) ? (inY1 && (inX0 || inX1)) : false;
    bool alive11 = (rate == 0u) ? (inX1 && inY1) : false;
    half2 rg00 = half2(0.0h, 0.0h), bt00 = half2(0.0h, alive00 ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg10 = half2(0.0h, 0.0h), bt10 = half2(0.0h, alive10 ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg01 = half2(0.0h, 0.0h), bt01 = half2(0.0h, alive01 ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg11 = half2(0.0h, 0.0h), bt11 = half2(0.0h, alive11 ? HALF_COLOR_SCALE : half(0.0h));

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 16.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + ((rate == 2u) ? 1.0 : 0.5);
        half lx0 = half(float(localX0) - 15.5);
        half lxMid = half(float(localX0) - 15.0);
        half2 lx0_2 = half2(lx0, lx0);
        half2 lxMid_2 = half2(lxMid, lxMid);
        uint quadRow = localY0 >> 1;
        float2 oz2 = float2(max(oz4.x, oz4.y), max(oz4.z, oz4.w));

        if (lid < TILE_HEIGHT)
        {
            sPeak[lid][BATCH_SIZE] = half(-100.0h);
            sOffset[lid][BATCH_SIZE] = half(0.0h);
        }
        if (lid == 0u)
        {
            sSlope[BATCH_SIZE] = half(0.0h);
            sDepth[BATCH_SIZE] = half(0.0h);
        }
#if !defined(ROJORHI_TARGET_METAL)
        if (lid < 8u)
        {
            sSubMask[0][lid >> 1][lid & 1u] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
#endif

        uint parity = 0u;
        uint wIdx = lid >> 5;
#if !defined(ROJORHI_TARGET_METAL)
        uint laneBit = 1u << (lid & 31u);
#endif

        for (int batchStart = range.x; batchStart < range.y; batchStart += int(BATCH_SIZE))
        {
            // Single shared staging pass (stages 8 rows on rate == 2, 16 rows on rate 0/1).
            if (lid < BATCH_SIZE)
            {
                int load = batchStart + int(lid);
                uint subMask = 0u;
                if (load < range.y)
                {
                    uint packedVal = rojoRHI::load<uint>(root.sortedSplats, load);
                    subMask = packedVal >> SUBTILE_MASK_SHIFT;
                    uint splatIndex = packedVal & SPLAT_INDEX_MASK;

                    Gaussian2DFp16 g = rojoRHI::load<Gaussian2DFp16>(root.gaussians, splatIndex);
                    float2 fxy = float2(g.factorXY);
                    float2 fzo = float2(g.factorZOpacity);
                    float s = fxy.x;
                    float w = fxy.y;
                    float t = fzo.x;
                    float log2Op = fzo.y;

                    float dxCenter = tileCenterX - g.screenPos.x;
                    float dy0 = tileOriginY - g.screenPos.y;
                    float u0 = fma(s, dxCenter, w * dy0);
                    float v0 = t * dy0;
                    float halfRowSpan = 15.5 * s;

                    if (rate == 2u)
                    {
                        float t2 = 2.0 * t;
                        float w2 = 2.0 * w;
                        if ((subMask & 0x3u) != 0u)
                        {
                            [unroll]
                            for (uint q = 0u; q < 4u; ++q)
                            {
                                float fq = float(q);
                                float vr = fma(t2, fq, v0);
                                float peak = fma(-vr, vr, log2Op);
                                float off = fma(w2, fq, u0);
                                float uMin = max(0.0, abs(off) - halfRowSpan);
                                if (fma(-uMin, uMin, peak) < root.minLog2Alpha)
                                {
                                    sPeak[q][lid] = half(-100.0h);
                                    sOffset[q][lid] = half(0.0h);
                                }
                                else
                                {
                                    sPeak[q][lid] = half(max(peak, -65504.0));
                                    sOffset[q][lid] = half(clamp(off, -65504.0, 65504.0));
                                }
                            }
                        }
                        if ((subMask & 0xCu) != 0u)
                        {
                            [unroll]
                            for (uint q = 4u; q < 8u; ++q)
                            {
                                float fq = float(q);
                                float vr = fma(t2, fq, v0);
                                float peak = fma(-vr, vr, log2Op);
                                float off = fma(w2, fq, u0);
                                float uMin = max(0.0, abs(off) - halfRowSpan);
                                if (fma(-uMin, uMin, peak) < root.minLog2Alpha)
                                {
                                    sPeak[q][lid] = half(-100.0h);
                                    sOffset[q][lid] = half(0.0h);
                                }
                                else
                                {
                                    sPeak[q][lid] = half(max(peak, -65504.0));
                                    sOffset[q][lid] = half(clamp(off, -65504.0, 65504.0));
                                }
                            }
                        }
                    }
                    else
                    {
                        if ((subMask & 0x3u) != 0u)
                        {
                            [unroll]
                            for (uint r = 0u; r < SUBTILE_HEIGHT; ++r)
                            {
                                float fr = float(r);
                                float vr = fma(t, fr, v0);
                                float peak = fma(-vr, vr, log2Op);
                                float off = fma(w, fr, u0);
                                float uMin = max(0.0, abs(off) - halfRowSpan);
                                if (fma(-uMin, uMin, peak) < root.minLog2Alpha)
                                {
                                    sPeak[r][lid] = half(-100.0h);
                                    sOffset[r][lid] = half(0.0h);
                                }
                                else
                                {
                                    sPeak[r][lid] = half(max(peak, -65504.0));
                                    sOffset[r][lid] = half(clamp(off, -65504.0, 65504.0));
                                }
                            }
                        }
                        if ((subMask & 0xCu) != 0u)
                        {
                            [unroll]
                            for (uint r = SUBTILE_HEIGHT; r < TILE_HEIGHT; ++r)
                            {
                                float fr = float(r);
                                float vr = fma(t, fr, v0);
                                float peak = fma(-vr, vr, log2Op);
                                float off = fma(w, fr, u0);
                                float uMin = max(0.0, abs(off) - halfRowSpan);
                                if (fma(-uMin, uMin, peak) < root.minLog2Alpha)
                                {
                                    sPeak[r][lid] = half(-100.0h);
                                    sOffset[r][lid] = half(0.0h);
                                }
                                else
                                {
                                    sPeak[r][lid] = half(max(peak, -65504.0));
                                    sOffset[r][lid] = half(clamp(off, -65504.0, 65504.0));
                                }
                            }
                        }
                    }

                    sSlope[lid] = g.factorXY.x;
                    sColorRG[lid] = g.colorRG;
                    if (depthEnabled)
                    {
                        sDepth[lid] = g.colorBA.y;
                        sColorBNeg1[lid] = half2(g.colorBA.x, half(-1.0h));
                    }
                    else
                    {
                        sColorBNeg1[lid] = g.colorBA;
                    }
                }

#if defined(ROJORHI_TARGET_METAL)
                // Both staging waves (0 and 1) are 100% uniform inside `lid < 64`.
                uint b0 = WaveActiveBallot((subMask & 1u) != 0u).x;
                uint b1 = WaveActiveBallot((subMask & 2u) != 0u).x;
                uint b2 = WaveActiveBallot((subMask & 4u) != 0u).x;
                uint b3 = WaveActiveBallot((subMask & 8u) != 0u).x;
                if ((lid & 31u) == 0u)
                {
                    sSubMask[0][wIdx] = b0;
                    sSubMask[1][wIdx] = b1;
                    sSubMask[2][wIdx] = b2;
                    sSubMask[3][wIdx] = b3;
                }
#else
                if (subMask != 0u)
                {
                    if ((subMask & 1u) != 0u) InterlockedOr(sSubMask[parity][0][wIdx], laneBit);
                    if ((subMask & 2u) != 0u) InterlockedOr(sSubMask[parity][1][wIdx], laneBit);
                    if ((subMask & 4u) != 0u) InterlockedOr(sSubMask[parity][2][wIdx], laneBit);
                    if ((subMask & 8u) != 0u) InterlockedOr(sSubMask[parity][3][wIdx], laneBit);
                }
#endif
            }
            if (lid == 0u)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

#if !defined(ROJORHI_TARGET_METAL)
            if (lid < 8u)
            {
                sSubMask[parity ^ 1u][lid >> 1][lid & 1u] = 0u;
            }
#endif

            bool threadAlive = max(max(bt00.y, bt10.y), max(bt01.y, bt11.y)) >= stopTScaledH;
            if (threadAlive)
            {
#if defined(ROJORHI_TARGET_METAL)
                uint mA = sSubMask[subId][0];
                uint mB = sSubMask[subId][1];
#else
                uint mA = sSubMask[parity][subId][0];
                uint mB = sSubMask[parity][subId][1];
#endif
                if ((mA | mB) != 0u)
                {
                    if (rate == 0u)
                    {
                        [unroll]
                        for (uint subW = 0u; subW < 2u; ++subW)
                        {
                            uint m = (subW == 0u) ? mA : mB;
                            uint baseJ = subW * 32u;
                            while (m != 0u)
                            {
                                uint bit0 = firstbitlow(m);
                                m &= m - 1u;
                                uint j0 = baseJ + bit0;
                                if (depthEnabled && float(sDepth[j0]) > depthBreakZ)
                                {
                                    threadAlive = false;
                                    break;
                                }
                                uint j1 = BATCH_SIZE;
                                if (m != 0u)
                                {
                                    uint bit1 = firstbitlow(m);
                                    m &= m - 1u;
                                    j1 = baseJ + bit1;
                                }

                                half2 slope2 = half2(sSlope[j0], sSlope[j1]);
                                half2 peakR0 = half2(sPeak[localY0][j0], sPeak[localY0][j1]);
                                half2 offR0 = half2(sOffset[localY0][j0], sOffset[localY0][j1]);
                                half2 peakR1 = half2(sPeak[localY1][j0], sPeak[localY1][j1]);
                                half2 offR1 = half2(sOffset[localY1][j0], sOffset[localY1][j1]);

                                half2 u0L = mad(slope2, lx0_2, offR0);
                                half2 u0R = u0L + slope2;
                                half2 p0L = mad(-u0L, u0L, peakR0);
                                half2 p0R = mad(-u0R, u0R, peakR0);

                                half2 u1L = mad(slope2, lx0_2, offR1);
                                half2 u1R = u1L + slope2;
                                half2 p1L = mad(-u1L, u1L, peakR1);
                                half2 p1R = mad(-u1R, u1R, peakR1);

                                half maxS0 = max(max(p0L.x, p0R.x), max(p1L.x, p1R.x));
                                half maxS1 = max(max(p0L.y, p0R.y), max(p1L.y, p1R.y));
                                bool any0 = maxS0 >= minLog2AlphaH;
                                bool any1 = maxS1 >= minLog2AlphaH;
                                if (!(any0 || any1))
                                {
                                    continue;
                                }

                                if (any0)
                                {
                                    half2 cRG = sColorRG[j0];
                                    half2 cBT = sColorBNeg1[j0];
                                    half4 pow0 = half4(p0L.x, p0R.x, p1L.x, p1R.x);
                                    half4 T0 = half4(bt00.y, bt10.y, bt01.y, bt11.y);
                                    half4 a0 = exp2(min(pow0, half4(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                    bool4 live0 = (pow0 >= half4(minLog2AlphaH, minLog2AlphaH, minLog2AlphaH, minLog2AlphaH)) &&
                                                  (T0 >= half4(stopTScaledH, stopTScaledH, stopTScaledH, stopTScaledH));
                                    if (depthEnabled)
                                    {
                                        float z0 = float(sDepth[j0]);
                                        live0 = live0 && (float4(z0, z0, z0, z0) <= oz4);
                                    }
                                    half4 w0 = select(live0, T0 * a0, half4(0.0h, 0.0h, 0.0h, 0.0h));
                                    rg00 = mad(cRG, w0.xx, rg00); bt00 = mad(cBT, w0.xx, bt00);
                                    rg10 = mad(cRG, w0.yy, rg10); bt10 = mad(cBT, w0.yy, bt10);
                                    rg01 = mad(cRG, w0.zz, rg01); bt01 = mad(cBT, w0.zz, bt01);
                                    rg11 = mad(cRG, w0.ww, rg11); bt11 = mad(cBT, w0.ww, bt11);
                                }

                                if (any1)
                                {
                                    half2 cRG = sColorRG[j1];
                                    half2 cBT = sColorBNeg1[j1];
                                    half4 pow1 = half4(p0L.y, p0R.y, p1L.y, p1R.y);
                                    half4 T1 = half4(bt00.y, bt10.y, bt01.y, bt11.y);
                                    half4 a1 = exp2(min(pow1, half4(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                    bool4 live1 = (pow1 >= half4(minLog2AlphaH, minLog2AlphaH, minLog2AlphaH, minLog2AlphaH)) &&
                                                  (T1 >= half4(stopTScaledH, stopTScaledH, stopTScaledH, stopTScaledH));
                                    if (depthEnabled)
                                    {
                                        float z1 = float(sDepth[j1]);
                                        live1 = live1 && (float4(z1, z1, z1, z1) <= oz4);
                                    }
                                    half4 w1 = select(live1, T1 * a1, half4(0.0h, 0.0h, 0.0h, 0.0h));
                                    rg00 = mad(cRG, w1.xx, rg00); bt00 = mad(cBT, w1.xx, bt00);
                                    rg10 = mad(cRG, w1.yy, rg10); bt10 = mad(cBT, w1.yy, bt10);
                                    rg01 = mad(cRG, w1.zz, rg01); bt01 = mad(cBT, w1.zz, bt01);
                                    rg11 = mad(cRG, w1.ww, rg11); bt11 = mad(cBT, w1.ww, bt11);
                                }

                                if (max(max(bt00.y, bt10.y), max(bt01.y, bt11.y)) < stopTScaledH)
                                {
                                    threadAlive = false;
                                    break;
                                }
                            }
                            if (!threadAlive)
                            {
                                break;
                            }
                        }

                        acc00 += float3(float2(rg00), float(bt00.x)); rg00 = half2(0.0h, 0.0h); bt00.x = half(0.0h);
                        acc10 += float3(float2(rg10), float(bt10.x)); rg10 = half2(0.0h, 0.0h); bt10.x = half(0.0h);
                        acc01 += float3(float2(rg01), float(bt01.x)); rg01 = half2(0.0h, 0.0h); bt01.x = half(0.0h);
                        acc11 += float3(float2(rg11), float(bt11.x)); rg11 = half2(0.0h, 0.0h); bt11.x = half(0.0h);
                    }
                    else if (rate == 1u)
                    {
                        [unroll]
                        for (uint subW = 0u; subW < 2u; ++subW)
                        {
                            uint m = (subW == 0u) ? mA : mB;
                            uint baseJ = subW * 32u;
                            while (m != 0u)
                            {
                                uint bit0 = firstbitlow(m);
                                m &= m - 1u;
                                uint j0 = baseJ + bit0;
                                if (depthEnabled && float(sDepth[j0]) > depthBreakZ)
                                {
                                    threadAlive = false;
                                    break;
                                }
                                uint j1 = BATCH_SIZE;
                                if (m != 0u)
                                {
                                    uint bit1 = firstbitlow(m);
                                    m &= m - 1u;
                                    j1 = baseJ + bit1;
                                }

                                half2 slope2 = half2(sSlope[j0], sSlope[j1]);
                                half2 peakR0 = half2(sPeak[localY0][j0], sPeak[localY0][j1]);
                                half2 offR0 = half2(sOffset[localY0][j0], sOffset[localY0][j1]);
                                half2 peakR1 = half2(sPeak[localY1][j0], sPeak[localY1][j1]);
                                half2 offR1 = half2(sOffset[localY1][j0], sOffset[localY1][j1]);

                                half2 u0 = mad(slope2, lxMid_2, offR0);
                                half2 p0 = mad(-u0, u0, peakR0);
                                half2 u1 = mad(slope2, lxMid_2, offR1);
                                half2 p1 = mad(-u1, u1, peakR1);

                                bool any0 = max(p0.x, p1.x) >= minLog2AlphaH;
                                bool any1 = max(p0.y, p1.y) >= minLog2AlphaH;
                                if (!(any0 || any1))
                                {
                                    continue;
                                }

                                if (any0)
                                {
                                    half2 cRG = sColorRG[j0];
                                    half2 cBT = sColorBNeg1[j0];
                                    half2 pow0 = half2(p0.x, p1.x);
                                    half2 T0 = half2(bt00.y, bt01.y);
                                    half2 a0 = exp2(min(pow0, half2(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                    bool2 live0 = (pow0 >= half2(minLog2AlphaH, minLog2AlphaH)) &&
                                                  (T0 >= half2(stopTScaledH, stopTScaledH));
                                    if (depthEnabled)
                                    {
                                        float z0 = float(sDepth[j0]);
                                        live0 = live0 && (float2(z0, z0) <= oz2);
                                    }
                                    half2 w0 = select(live0, T0 * a0, half2(0.0h, 0.0h));
                                    rg00 = mad(cRG, w0.xx, rg00); bt00 = mad(cBT, w0.xx, bt00);
                                    rg01 = mad(cRG, w0.yy, rg01); bt01 = mad(cBT, w0.yy, bt01);
                                }

                                if (any1)
                                {
                                    half2 cRG = sColorRG[j1];
                                    half2 cBT = sColorBNeg1[j1];
                                    half2 pow1 = half2(p0.y, p1.y);
                                    half2 T1 = half2(bt00.y, bt01.y);
                                    half2 a1 = exp2(min(pow1, half2(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                    bool2 live1 = (pow1 >= half2(minLog2AlphaH, minLog2AlphaH)) &&
                                                  (T1 >= half2(stopTScaledH, stopTScaledH));
                                    if (depthEnabled)
                                    {
                                        float z1 = float(sDepth[j1]);
                                        live1 = live1 && (float2(z1, z1) <= oz2);
                                    }
                                    half2 w1 = select(live1, T1 * a1, half2(0.0h, 0.0h));
                                    rg00 = mad(cRG, w1.xx, rg00); bt00 = mad(cBT, w1.xx, bt00);
                                    rg01 = mad(cRG, w1.yy, rg01); bt01 = mad(cBT, w1.yy, bt01);
                                }

                                if (max(bt00.y, bt01.y) < stopTScaledH)
                                {
                                    threadAlive = false;
                                    break;
                                }
                            }
                            if (!threadAlive)
                            {
                                break;
                            }
                        }

                        acc00 += float3(float2(rg00), float(bt00.x)); rg00 = half2(0.0h, 0.0h); bt00.x = half(0.0h);
                        acc01 += float3(float2(rg01), float(bt01.x)); rg01 = half2(0.0h, 0.0h); bt01.x = half(0.0h);
                    }
                    else
                    {
                        [unroll]
                        for (uint subW = 0u; subW < 2u; ++subW)
                        {
                            uint m = (subW == 0u) ? mA : mB;
                            uint baseJ = subW * 32u;
                            while (m != 0u)
                            {
                                uint bit0 = firstbitlow(m);
                                m &= m - 1u;
                                uint j0 = baseJ + bit0;
                                if (depthEnabled && float(sDepth[j0]) > depthBreakZ)
                                {
                                    threadAlive = false;
                                    break;
                                }
                                uint j1 = BATCH_SIZE;
                                if (m != 0u)
                                {
                                    uint bit1 = firstbitlow(m);
                                    m &= m - 1u;
                                    j1 = baseJ + bit1;
                                }

                                half2 slope2 = half2(sSlope[j0], sSlope[j1]);
                                half2 peak2 = half2(sPeak[quadRow][j0], sPeak[quadRow][j1]);
                                half2 off2 = half2(sOffset[quadRow][j0], sOffset[quadRow][j1]);

                                half2 u2 = mad(slope2, lxMid_2, off2);
                                half2 p2 = mad(-u2, u2, peak2);

                                bool any0 = p2.x >= minLog2AlphaH;
                                bool any1 = p2.y >= minLog2AlphaH;
                                if (!(any0 || any1))
                                {
                                    continue;
                                }

                                half2 a2 = exp2(min(p2, half2(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                if (any0 && (!depthEnabled || float(sDepth[j0]) <= maxQuadOpaqueZ))
                                {
                                    half w0 = bt00.y * a2.x;
                                    rg00 = mad(sColorRG[j0], half2(w0, w0), rg00);
                                    bt00 = mad(sColorBNeg1[j0], half2(w0, w0), bt00);
                                }
                                if (any1 && bt00.y >= stopTScaledH && (!depthEnabled || float(sDepth[j1]) <= maxQuadOpaqueZ))
                                {
                                    half w1 = bt00.y * a2.y;
                                    rg00 = mad(sColorRG[j1], half2(w1, w1), rg00);
                                    bt00 = mad(sColorBNeg1[j1], half2(w1, w1), bt00);
                                }
                                if (bt00.y < stopTScaledH)
                                {
                                    threadAlive = false;
                                    break;
                                }
                            }
                            if (!threadAlive)
                            {
                                break;
                            }
                        }

                        acc00 += float3(float2(rg00), float(bt00.x)); rg00 = half2(0.0h, 0.0h); bt00.x = half(0.0h);
                    }
                }
            }

#if defined(ROJORHI_TARGET_METAL)
            if (WaveActiveAnyTrue(threadAlive) && (lid & 31u) == 0u)
            {
                InterlockedOr(sAnyActive[parity], 1u);
            }
#else
            if (threadAlive)
            {
                InterlockedOr(sAnyActive[parity], 1u);
            }
#endif
            GroupMemoryBarrierWithGroupSync();
            if (sAnyActive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    float4 out00 = float4(acc00 * INV_HALF_COLOR_SCALE, 1.0 - float(bt00.y) * INV_HALF_COLOR_SCALE);
    float4 out10 = (rate == 0u) ? float4(acc10 * INV_HALF_COLOR_SCALE, 1.0 - float(bt10.y) * INV_HALF_COLOR_SCALE) : out00;
    float4 out01 = (rate == 2u) ? out00 : float4(acc01 * INV_HALF_COLOR_SCALE, 1.0 - float(bt01.y) * INV_HALF_COLOR_SCALE);
    float4 out11 = (rate == 0u) ? float4(acc11 * INV_HALF_COLOR_SCALE, 1.0 - float(bt11.y) * INV_HALF_COLOR_SCALE) : out01;

    if (visEnabled)
    {
        if (inX0 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00, applyFoveationVis(root, pixel00, rate, out00));
        if (inX1 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), applyFoveationVis(root, pixel00 + uint2(1u, 0u), rate, out10));
        if (inX0 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), applyFoveationVis(root, pixel00 + uint2(0u, 1u), rate, out01));
        if (inX1 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), applyFoveationVis(root, pixel00 + uint2(1u, 1u), rate, out11));
    }
    else
    {
        if (inX0 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00, out00);
        if (inX1 && inY0) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), out10);
        if (inX0 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), out01);
        if (inX1 && inY1) rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), out11);
    }
}
