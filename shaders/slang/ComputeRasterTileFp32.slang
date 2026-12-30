// Tile-based compute rasterization (portable FP32 32x16 super-tile + zero-divergence foveated 1x1/2x1/2x2 shading +
// clear-free empty-tile fast path + optional per-pixel depth termination + lightweight GPU stats,
// zero Float16 / zero subgroup capabilities):
// Uses a single unified 128-splat batch staging loop (1 splat per thread, 0 duplicate global loads, skipping dead
// half-rows and staging only 8 rows for 2x2 foveation), packed 24-byte Gaussian2D input, X-invariant Cholesky
// row-hoisted table (~9.7 KB TGSM <= 16 KB Android floor), uniform per-sub-tile 128-splat bitmasks from
// pair.y[31:28], and double-buffered early transmittance exit as ComputeRasterTileFp16.slang, evaluating in FP32
// via unpackHalf2x16ToFloat so it runs without shaderFloat16.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint GROUP_SIZE = 128;
static const uint TILE_WIDTH = 32;
static const uint TILE_HEIGHT = 16;
static const uint SUBTILE_WIDTH = 16;
static const uint SUBTILE_HEIGHT = 8;
static const uint BATCH_SIZE = 128;
// +1 uint (+4 bytes) per row offsets consecutive rows by 1 TGSM bank, avoiding bank conflicts across 8x4 patches.
static const uint ROW_STRIDE = BATCH_SIZE + 1;

static const uint SUBTILE_MASK_SHIFT = 28;
static const uint SPLAT_INDEX_MASK = (1u << SUBTILE_MASK_SHIFT) - 1u;

static const float LOG2_MAX_ALPHA = -0.01449956969511509; // log2(0.99)

static const uint RASTER_FLAG_FOVEATION_VIS = 1u << 0;
static const uint RASTER_FLAG_DEPTH_TEST    = 1u << 1;
static const uint RASTER_FLAG_COUNTERS      = 1u << 2;

static const uint STATS_FOVEATED_0 = 3u;

// Matches Gaussian2D in src/rojo/compute_raster.h and shaders/slang/ComputeRaster.slang.
struct Gaussian2D
{
    float2 screenPos;
    uint factorXY;       // packHalf2x16(l11, l21) * sqrt(0.5 * log2(e))
    uint factorZOpacity; // packHalf2x16(l22 * sqrt(0.5 * log2(e)), log2(opacity))
    uint colorRG;        // packHalf2x16(r, g)
    uint colorBA;        // packHalf2x16(b, -1.0 or linearDepth when depth occlusion enabled)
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

// ~9.7 KB total threadgroup memory, 100% 32-bit uint/float (zero Float16 / zero subgroup capabilities on SPIR-V).
groupshared uint sRowPeakOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared float sSlope[BATCH_SIZE];
groupshared uint sColorRG[BATCH_SIZE];
groupshared uint sColorBA[BATCH_SIZE];
// Double-buffered per-sub-tile 128-splat bitmasks (4 x 32-bit words per sub-tile = 1 exact bit per splat).
groupshared uint sSubMask[2][4][4];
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
void rasterizeFp32(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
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
    float stopT = root.stopTransmittance;
    float minLog2Alpha = root.minLog2Alpha;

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
    float3 acc00 = float3(0.0, 0.0, 0.0), acc10 = float3(0.0, 0.0, 0.0);
    float3 acc01 = float3(0.0, 0.0, 0.0), acc11 = float3(0.0, 0.0, 0.0);
    bool alive00 = (rate == 0u) ? (inX0 && inY0) : (rate == 1u) ? (inY0 && (inX0 || inX1)) : ((inX0 || inX1) && (inY0 || inY1));
    bool alive10 = (rate == 0u) ? (inX1 && inY0) : false;
    bool alive01 = (rate == 0u) ? (inX0 && inY1) : (rate == 1u) ? (inY1 && (inX0 || inX1)) : false;
    bool alive11 = (rate == 0u) ? (inX1 && inY1) : false;
    float t00 = alive00 ? 1.0 : 0.0;
    float t10 = alive10 ? 1.0 : 0.0;
    float t01 = alive01 ? 1.0 : 0.0;
    float t11 = alive11 ? 1.0 : 0.0;

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 16.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + ((rate == 2u) ? 1.0 : 0.5);
        float lx0 = float(localX0) - 15.5;
        float lxMid = float(localX0) - 15.0;
        uint quadRow = localY0 >> 1;
        float2 oz2 = float2(max(oz4.x, oz4.y), max(oz4.z, oz4.w));

        uint maskWord = lid >> 5;
        uint maskBit = 1u << (lid & 31u);

        if (lid < 16u)
        {
            sSubMask[0][lid >> 2][lid & 3u] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        uint parity = 0u;
        uint deadPacked = packHalf2x16(float2(-100.0, 0.0));

        for (int batchStart = range.x; batchStart < range.y; batchStart += int(BATCH_SIZE))
        {
            int load = batchStart + int(lid);
            if (load < range.y)
            {
                uint packedVal = rojoRHI::load<uint>(root.sortedSplats, load);
                uint subMask = packedVal >> SUBTILE_MASK_SHIFT;
                uint splatIndex = packedVal & SPLAT_INDEX_MASK;

                Gaussian2D g = rojoRHI::load<Gaussian2D>(root.gaussians, splatIndex);
                float2 fxy = unpackHalf2x16ToFloat(g.factorXY);
                float2 fzo = unpackHalf2x16ToFloat(g.factorZOpacity);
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
                            if (fma(-uMin, uMin, peak) < minLog2Alpha)
                            {
                                sRowPeakOffset[q][lid] = deadPacked;
                            }
                            else
                            {
                                sRowPeakOffset[q][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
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
                            if (fma(-uMin, uMin, peak) < minLog2Alpha)
                            {
                                sRowPeakOffset[q][lid] = deadPacked;
                            }
                            else
                            {
                                sRowPeakOffset[q][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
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
                            if (fma(-uMin, uMin, peak) < minLog2Alpha)
                            {
                                sRowPeakOffset[r][lid] = deadPacked;
                            }
                            else
                            {
                                sRowPeakOffset[r][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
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
                            if (fma(-uMin, uMin, peak) < minLog2Alpha)
                            {
                                sRowPeakOffset[r][lid] = deadPacked;
                            }
                            else
                            {
                                sRowPeakOffset[r][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
                            }
                        }
                    }
                }

                sSlope[lid] = s;
                sColorRG[lid] = g.colorRG;
                sColorBA[lid] = g.colorBA;
                if ((subMask & 1u) != 0u) InterlockedOr(sSubMask[parity][0][maskWord], maskBit);
                if ((subMask & 2u) != 0u) InterlockedOr(sSubMask[parity][1][maskWord], maskBit);
                if ((subMask & 4u) != 0u) InterlockedOr(sSubMask[parity][2][maskWord], maskBit);
                if ((subMask & 8u) != 0u) InterlockedOr(sSubMask[parity][3][maskWord], maskBit);
            }
            if (lid == 0u)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            if (lid < 16u)
            {
                sSubMask[parity ^ 1u][lid >> 2][lid & 3u] = 0u;
            }

            bool threadAlive = max(max(t00, t10), max(t01, t11)) >= stopT;
            if (threadAlive)
            {
                if (rate == 0u)
                {
                    [unroll]
                    for (uint wIdx = 0u; wIdx < 4u; ++wIdx)
                    {
                        uint splatMask = sSubMask[parity][subId][wIdx];
                        uint baseJ = wIdx * 32u;
                        while (splatMask != 0u)
                        {
                            uint bit = firstbitlow(splatMask);
                            splatMask &= splatMask - 1u;
                            uint j = baseJ + bit;

                            float2 ba = unpackHalf2x16ToFloat(sColorBA[j]);
                            if (depthEnabled && ba.y > depthBreakZ)
                            {
                                threadAlive = false;
                                break;
                            }

                            float slope = sSlope[j];
                            float2 po0 = unpackHalf2x16ToFloat(sRowPeakOffset[localY0][j]);
                            float2 po1 = unpackHalf2x16ToFloat(sRowPeakOffset[localY1][j]);

                            float u0L = fma(slope, lx0, po0.y);
                            float u0R = u0L + slope;
                            float p0L = fma(-u0L, u0L, po0.x);
                            float p0R = fma(-u0R, u0R, po0.x);

                            float u1L = fma(slope, lx0, po1.y);
                            float u1R = u1L + slope;
                            float p1L = fma(-u1L, u1L, po1.x);
                            float p1R = fma(-u1R, u1R, po1.x);

                            if (max(max(p0L, p0R), max(p1L, p1R)) < minLog2Alpha)
                            {
                                continue;
                            }

                            float3 color = float3(unpackHalf2x16ToFloat(sColorRG[j]), ba.x);
                            float4 pow4 = float4(p0L, p0R, p1L, p1R);
                            float4 T4 = float4(t00, t10, t01, t11);
                            float4 a4 = exp2(min(pow4, float4(LOG2_MAX_ALPHA)));
                            bool4 live4 = (pow4 >= float4(minLog2Alpha)) && (T4 >= float4(stopT));
                            if (depthEnabled)
                            {
                                live4 = live4 && (float4(ba.y, ba.y, ba.y, ba.y) <= oz4);
                            }
                            float4 w4 = select(live4, T4 * a4, float4(0.0));
                            acc00 += w4.x * color; t00 -= w4.x;
                            acc10 += w4.y * color; t10 -= w4.y;
                            acc01 += w4.z * color; t01 -= w4.z;
                            acc11 += w4.w * color; t11 -= w4.w;

                            if (max(max(t00, t10), max(t01, t11)) < stopT)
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
                }
                else if (rate == 1u)
                {
                    [unroll]
                    for (uint wIdx = 0u; wIdx < 4u; ++wIdx)
                    {
                        uint splatMask = sSubMask[parity][subId][wIdx];
                        uint baseJ = wIdx * 32u;
                        while (splatMask != 0u)
                        {
                            uint bit = firstbitlow(splatMask);
                            splatMask &= splatMask - 1u;
                            uint j = baseJ + bit;

                            float2 ba = unpackHalf2x16ToFloat(sColorBA[j]);
                            if (depthEnabled && ba.y > depthBreakZ)
                            {
                                threadAlive = false;
                                break;
                            }

                            float slope = sSlope[j];
                            float2 po0 = unpackHalf2x16ToFloat(sRowPeakOffset[localY0][j]);
                            float2 po1 = unpackHalf2x16ToFloat(sRowPeakOffset[localY1][j]);

                            float u0 = fma(slope, lxMid, po0.y);
                            float p0 = fma(-u0, u0, po0.x);
                            float u1 = fma(slope, lxMid, po1.y);
                            float p1 = fma(-u1, u1, po1.x);

                            if (max(p0, p1) < minLog2Alpha)
                            {
                                continue;
                            }

                            float3 color = float3(unpackHalf2x16ToFloat(sColorRG[j]), ba.x);
                            float2 pow2 = float2(p0, p1);
                            float2 T2 = float2(t00, t01);
                            float2 a2 = exp2(min(pow2, float2(LOG2_MAX_ALPHA)));
                            bool2 live2 = (pow2 >= float2(minLog2Alpha)) && (T2 >= float2(stopT));
                            if (depthEnabled)
                            {
                                live2 = live2 && (float2(ba.y, ba.y) <= oz2);
                            }
                            float2 w2 = select(live2, T2 * a2, float2(0.0));
                            acc00 += w2.x * color; t00 -= w2.x;
                            acc01 += w2.y * color; t01 -= w2.y;

                            if (max(t00, t01) < stopT)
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
                }
                else
                {
                    [unroll]
                    for (uint wIdx = 0u; wIdx < 4u; ++wIdx)
                    {
                        uint splatMask = sSubMask[parity][subId][wIdx];
                        uint baseJ = wIdx * 32u;
                        while (splatMask != 0u)
                        {
                            uint bit = firstbitlow(splatMask);
                            splatMask &= splatMask - 1u;
                            uint j = baseJ + bit;

                            float2 ba = unpackHalf2x16ToFloat(sColorBA[j]);
                            if (depthEnabled && ba.y > depthBreakZ)
                            {
                                threadAlive = false;
                                break;
                            }

                            float slope = sSlope[j];
                            float2 po = unpackHalf2x16ToFloat(sRowPeakOffset[quadRow][j]);
                            float u = fma(slope, lxMid, po.y);
                            float p = fma(-u, u, po.x);
                            if (p < minLog2Alpha)
                            {
                                continue;
                            }
                            if (depthEnabled && ba.y > maxQuadOpaqueZ)
                            {
                                continue;
                            }

                            float3 color = float3(unpackHalf2x16ToFloat(sColorRG[j]), ba.x);
                            float a = exp2(min(p, LOG2_MAX_ALPHA));
                            float w = t00 * a;
                            acc00 += w * color;
                            t00 -= w;

                            if (t00 < stopT)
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
                }
                if (threadAlive)
                {
                    InterlockedOr(sAnyActive[parity], 1u);
                }
            }

            GroupMemoryBarrierWithGroupSync();
            if (sAnyActive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    float4 out00 = float4(acc00, 1.0 - t00);
    float4 out10 = (rate == 0u) ? float4(acc10, 1.0 - t10) : out00;
    float4 out01 = (rate == 2u) ? out00 : float4(acc01, 1.0 - t01);
    float4 out11 = (rate == 0u) ? float4(acc11, 1.0 - t11) : out01;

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
