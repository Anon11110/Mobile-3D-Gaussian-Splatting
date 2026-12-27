// Tile-based compute rasterization (portable FP32 32x16 super-tile + 2x2 coarsening + 4-bit sub-tile mask,
// zero Float16 / zero subgroup capabilities):
// Uses the same 32x16 super-tile geometry (4x 32-lane sub-tiles via 2x2 coarsening), 128-splat batch staging
// (1 splat per thread, 0 duplicate global loads, skipping dead half-rows), packed 24-byte Gaussian2D input,
// X-invariant Cholesky row-hoisted table (~9.9 KB TGSM <= 16 KB Android floor), uniform per-sub-tile 128-splat
// bitmasks from pair.y[31:28], and double-buffered early transmittance exit as ComputeRasterTileFp16.slang,
// evaluating in FP32 via unpackHalf2x16ToFloat so it runs on devices without shaderFloat16.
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

static const float MIN_LOG2_ALPHA = -7.994353436858858;  // log2(1 / 255)
static const float LOG2_MAX_ALPHA = -0.01449956969511509; // log2(0.99)
static const float STOP_TRANSMITTANCE = 1.0 / 255.0;

// Matches Gaussian2D in src/rojo/compute_raster.h and shaders/slang/ComputeRaster.slang.
struct Gaussian2D
{
    float2 screenPos;
    uint factorXY;       // packHalf2x16(l11, l21) * sqrt(0.5 * log2(e))
    uint factorZOpacity; // packHalf2x16(l22 * sqrt(0.5 * log2(e)), log2(opacity))
    uint colorRG;        // packHalf2x16(r, g)
    uint colorBA;        // packHalf2x16(b, -1.0)
};

// Matches RasterRoot in src/rojo/compute_raster.cpp.
struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedSplats; // Compact 4-byte uint32((subMask << 28) | splatIndex) sorted by super-tile and depth
    rojoRHI::Addr ranges;
    rojoRHI::Addr tileOrder;   // uint[activeTiles]: heavy-first active super-tile indices
    rojoRHI::Addr tileArgs;    // uint4(groupsX, groupsY, 1, activeTiles)
    uint2 size;                // Of the output, in pixels
    uint tilesX;
    uint output;               // Storage view
    uint pad0;
    uint pad1;
};

// ~9.9 KB total threadgroup memory, 100% 32-bit uint/float (zero Float16 / zero subgroup capabilities on SPIR-V).
groupshared uint sRowPeakOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared float sSlope[BATCH_SIZE];
groupshared uint sColorRG[BATCH_SIZE];
groupshared uint sColorBA[BATCH_SIZE];
// Double-buffered per-sub-tile 128-splat bitmasks (4 x 32-bit words per sub-tile = 1 exact bit per splat).
groupshared uint sSubMask[2][4][4];
groupshared uint sAnyActive[2];

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void rasterizeFp32(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();

    uint4 dispatchArgs = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * dispatchArgs.x + group.x;
    if (rank >= dispatchArgs.w)
    {
        return;
    }

    uint subId = lid >> 5;
    uint subX = subId & 1u;
    uint subY = subId >> 1;
    uint lane = lid & 31u;
    uint tx = lane & 7u;
    uint ty = lane >> 3;

    uint localX0 = subX * SUBTILE_WIDTH + tx * 2u;
    uint localY0 = subY * SUBTILE_HEIGHT + ty * 2u;
    uint localY1 = localY0 + 1u;

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint2 pixel00 = uint2(tileX * TILE_WIDTH + localX0, tileY * TILE_HEIGHT + localY0);

    bool inX0 = pixel00.x < root.size.x;
    bool inX1 = (pixel00.x + 1u) < root.size.x;
    bool inY0 = pixel00.y < root.size.y;
    bool inY1 = (pixel00.y + 1u) < root.size.y;

    int2 range = rojoRHI::load<int2>(root.ranges, tileId);

    float3 acc00 = float3(0.0, 0.0, 0.0), acc10 = float3(0.0, 0.0, 0.0);
    float3 acc01 = float3(0.0, 0.0, 0.0), acc11 = float3(0.0, 0.0, 0.0);
    float t00 = (inX0 && inY0) ? 1.0 : 0.0;
    float t10 = (inX1 && inY0) ? 1.0 : 0.0;
    float t01 = (inX0 && inY1) ? 1.0 : 0.0;
    float t11 = (inX1 && inY1) ? 1.0 : 0.0;

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 16.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + 0.5;
        float lx0 = float(localX0) - 15.5;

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
                        if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA)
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
                        if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA)
                        {
                            sRowPeakOffset[r][lid] = deadPacked;
                        }
                        else
                        {
                            sRowPeakOffset[r][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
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

            bool threadAlive = max(max(t00, t10), max(t01, t11)) >= STOP_TRANSMITTANCE;
            if (threadAlive)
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

                        if (max(max(p0L, p0R), max(p1L, p1R)) < MIN_LOG2_ALPHA)
                        {
                            continue;
                        }

                        float3 color = float3(unpackHalf2x16ToFloat(sColorRG[j]), unpackHalf2x16ToFloat(sColorBA[j]).x);
                        float4 pow4 = float4(p0L, p0R, p1L, p1R);
                        float4 T4 = float4(t00, t10, t01, t11);
                        float4 a4 = exp2(min(pow4, float4(LOG2_MAX_ALPHA)));
                        bool4 live4 = (pow4 >= float4(MIN_LOG2_ALPHA)) && (T4 >= float4(STOP_TRANSMITTANCE));
                        float4 w4 = select(live4, T4 * a4, float4(0.0));
                        acc00 += w4.x * color; t00 -= w4.x;
                        acc10 += w4.y * color; t10 -= w4.y;
                        acc01 += w4.z * color; t01 -= w4.z;
                        acc11 += w4.w * color; t11 -= w4.w;

                        if (max(max(t00, t10), max(t01, t11)) < STOP_TRANSMITTANCE)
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
                if (threadAlive)
                {
                    InterlockedOr(sAnyActive[parity], 1u);
                }
            }

            // Before the next batch overwrites shared splats, and to make sAnyActive[parity] and zeroed
            // sSubMask[parity ^ 1] visible to the whole workgroup.
            GroupMemoryBarrierWithGroupSync();
            if (sAnyActive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    if (inX0 && inY0)
    {
        rojoRHI::wTexture2D(root.output).Store(pixel00, float4(acc00, 1.0 - t00));
    }
    if (inX1 && inY0)
    {
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), float4(acc10, 1.0 - t10));
    }
    if (inX0 && inY1)
    {
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), float4(acc01, 1.0 - t01));
    }
    if (inX1 && inY1)
    {
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), float4(acc11, 1.0 - t11));
    }
}
