// Tile-based compute rasterization (FP16 dual-Gaussian path, gated on Capabilities::float16):
// Blends each 16x8 tile's sorted splat instances nearest first using Cholesky row-hoisted half2 evaluation,
// 8x4 SIMD-group spatial swizzling, dual-splat empty skipping, and double-buffered early transmittance exit.
// Kept in a file of its own because Slang emits file-level groupshared arrays in every Metal entry point and
// so its Float16 SPIR-V capability stays isolated from the FP32 fallback and preprocess entries.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint TILE_WIDTH = 16;
static const uint TILE_HEIGHT = 8;
static const uint BATCH_SIZE = TILE_WIDTH * TILE_HEIGHT; // 128
// +2 halves (+4 bytes) per row offsets consecutive rows by 1 TGSM bank, preventing 4-way bank conflicts across
// the 4 rows touched simultaneously by an 8x4 SIMD-group.
static const uint ROW_STRIDE = BATCH_SIZE + 2;

static const float MIN_LOG2_ALPHA_F = -7.994353436858858; // log2(1 / 255)
static const half MIN_LOG2_ALPHA_H = half(-7.9943534);
static const half LOG2_MAX_ALPHA_H = half(-0.01449957);   // log2(0.99)
static const half HALF_COLOR_SCALE = half(16.0);          // Power-of-2 scale keeping T * alpha strictly normal in FP16
static const float INV_HALF_COLOR_SCALE = 1.0 / 16.0;
static const half STOP_T_SCALED = half(16.0 / 255.0);

// Matches the 24-byte Gaussian2D layout in src/rojo/compute_raster.h and shaders/slang/ComputeRaster.slang.
struct Gaussian2DFp16
{
    float2 screenPos;
    half2 factorXY;       // (l11, l21) * sqrt(0.5 * log2(e))
    half2 factorZOpacity; // (l22 * sqrt(0.5 * log2(e)), log2(opacity))
    half2 colorRG;        // (r, g)
    half2 colorBA;        // (b, -1.0)
};

// Matches RasterRoot in src/rojo/compute_raster.cpp.
struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedPairs; // uint2(packedKey, splatIndex) sorted by tile and depth
    rojoRHI::Addr ranges;
    rojoRHI::Addr tileOrder;   // uint[activeTiles]: heavy-first active tile indices
    rojoRHI::Addr tileArgs;    // uint4(groupsX, groupsY, 1, activeTiles)
    uint2 size;                // Of the output, in pixels
    uint tilesX;
    uint output;               // Storage view
    uint pad0;
    uint pad1;
};

// ~5.4 KB total threadgroup memory: disjoint per-thread writes during staging, adjacent pair reads during blending.
groupshared half sPeak[TILE_HEIGHT][ROW_STRIDE];
groupshared half sOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared half sSlope[BATCH_SIZE];
groupshared half2 sColorRG[BATCH_SIZE];
groupshared half2 sColorBNeg1[BATCH_SIZE];
// Double-buffered so thread 0 clearing the next batch's flag cannot race with other waves reading the previous flag.
groupshared uint sAnyActive[2];

[shader("compute")]
[numthreads(BATCH_SIZE, 1, 1)]
void rasterizeFp16(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();

    // Map 128 threads into four 8x4 spatial patches (one per 32-lane SIMD-group) without calling WaveGetLaneIndex.
    uint wave = lid >> 5;
    uint lane = lid & 31u;
    uint localX = ((wave & 1u) << 3) | (lane & 7u);
    uint localY = ((wave >> 1) << 2) | (lane >> 3);

    uint4 dispatchArgs = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * dispatchArgs.x + group.x;
    if (rank >= dispatchArgs.w)
    {
        return;
    }

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint2 pixel = uint2(tileX * TILE_WIDTH + localX, tileY * TILE_HEIGHT + localY);
    bool inBounds = all(pixel < root.size);

    int2 range = rojoRHI::load<int2>(root.ranges, tileId);

    float3 accumulated = float3(0.0, 0.0, 0.0);
    half2 colorRG = half2(0.0h, 0.0h);
    half2 colorBT = half2(0.0h, HALF_COLOR_SCALE); // .x = accumulated blue, .y = scaled transmittance

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 8.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + 0.5;
        half lx = half(float(localX) - 7.5);
        half2 lx2 = half2(lx, lx);
        uint parity = 0u;

        for (int batchStart = range.x; batchStart < range.y; batchStart += int(BATCH_SIZE))
        {
            int batchCount = min(int(BATCH_SIZE), range.y - batchStart);
            int load = batchStart + int(lid);
            if (load < range.y)
            {
                uint splatIndex = rojoRHI::load<uint2>(root.sortedPairs, load).y;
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
                float halfRowSpan = 7.5 * s;

                [unroll]
                for (uint r = 0; r < TILE_HEIGHT; ++r)
                {
                    float fr = float(r);
                    float vr = fma(t, fr, v0);
                    float peak = fma(-vr, vr, log2Op);
                    float off = fma(w, fr, u0);
                    // Minimum |u| over lx in [-7.5, +7.5]; rows that cannot reach alpha >= 1/255 clamp to a dead peak.
                    float uMin = max(0.0, abs(off) - halfRowSpan);
                    if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA_F)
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
                sSlope[lid] = g.factorXY.x;
                sColorRG[lid] = g.colorRG;
                sColorBNeg1[lid] = g.colorBA;
            }
            else if ((batchCount & 1) != 0 && int(lid) == batchCount)
            {
                // Pad an odd trailing batch with a dead splat so the inner loop processes clean pairs without tails.
                [unroll]
                for (uint r = 0; r < TILE_HEIGHT; ++r)
                {
                    sPeak[r][lid] = half(-100.0h);
                    sOffset[r][lid] = half(0.0h);
                }
                sSlope[lid] = half(0.0h);
                sColorRG[lid] = half2(0.0h, 0.0h);
                sColorBNeg1[lid] = half2(0.0h, 0.0h);
            }
            if (lid == 0)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            int paddedCount = (batchCount + 1) & ~1;
            if (inBounds && colorBT.y >= STOP_T_SCALED)
            {
                for (int chunkStart = 0; chunkStart < paddedCount; chunkStart += 64)
                {
                    int chunkEnd = min(chunkStart + 64, paddedCount);
                    for (int j = chunkStart; j < chunkEnd; j += 2)
                    {
                        half2 slope2 = half2(sSlope[j], sSlope[j + 1]);
                        half2 peak2 = half2(sPeak[localY][j], sPeak[localY][j + 1]);
                        half2 offset2 = half2(sOffset[localY][j], sOffset[localY][j + 1]);

                        half2 u = fma(slope2, lx2, offset2);
                        half2 rawPower = fma(-u, u, peak2);

                        bool hit0 = rawPower.x >= MIN_LOG2_ALPHA_H;
                        bool hit1 = rawPower.y >= MIN_LOG2_ALPHA_H;
                        if (!(hit0 || hit1))
                        {
                            continue;
                        }

                        half2 alpha = exp2(min(rawPower, half2(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                        if (hit0)
                        {
                            half w0 = colorBT.y * alpha.x;
                            half2 w0v = half2(w0, w0);
                            colorRG = fma(sColorRG[j], w0v, colorRG);
                            colorBT = fma(sColorBNeg1[j], w0v, colorBT);
                            if (colorBT.y < STOP_T_SCALED)
                            {
                                break;
                            }
                        }
                        if (hit1)
                        {
                            half w1 = colorBT.y * alpha.y;
                            half2 w1v = half2(w1, w1);
                            colorRG = fma(sColorRG[j + 1], w1v, colorRG);
                            colorBT = fma(sColorBNeg1[j + 1], w1v, colorBT);
                            if (colorBT.y < STOP_T_SCALED)
                            {
                                break;
                            }
                        }
                    }
                    // Flush FP16 color accumulators to FP32 every 64 splats; transmittance stays in colorBT.y.
                    accumulated += float3(float2(colorRG), float(colorBT.x));
                    colorRG = half2(0.0h, 0.0h);
                    colorBT.x = half(0.0h);
                    if (colorBT.y < STOP_T_SCALED)
                    {
                        break;
                    }
                }
                if (colorBT.y >= STOP_T_SCALED)
                {
                    InterlockedOr(sAnyActive[parity], 1u);
                }
            }

            // Before the next batch overwrites shared splats, and to make sAnyActive[parity] visible to the group.
            GroupMemoryBarrierWithGroupSync();
            if (sAnyActive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    if (inBounds)
    {
        float3 finalColor = accumulated * INV_HALF_COLOR_SCALE;
        float finalTransmittance = float(colorBT.y) * INV_HALF_COLOR_SCALE;
        rojoRHI::wTexture2D(root.output).Store(pixel, float4(finalColor, 1.0 - finalTransmittance));
    }
}
