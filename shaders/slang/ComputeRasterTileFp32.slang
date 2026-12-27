// Tile-based compute rasterization (portable FP32 fallback path, zero Float16 / zero subgroup capabilities):
// Uses the same 16x8 tile geometry, 8x4 thread swizzle, packed 24-byte Gaussian2D input, Cholesky row-hoisted
// ~5.6 KB packed shared-memory table, and double-buffered early transmittance exit as ComputeRasterTileFp16.slang,
// but unpacks halves via unpackHalf2x16ToFloat and evaluates in FP32 so it runs on devices without shaderFloat16.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint TILE_WIDTH = 16;
static const uint TILE_HEIGHT = 8;
static const uint BATCH_SIZE = TILE_WIDTH * TILE_HEIGHT; // 128
// +1 uint (+4 bytes) per row offsets consecutive rows by 1 TGSM bank, avoiding 4-way bank conflicts across 8x4 patches.
static const uint ROW_STRIDE = BATCH_SIZE + 1;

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

// ~5.6 KB total threadgroup memory, 100% 32-bit uint/float (zero Float16 capability on SPIR-V).
groupshared uint sRowPeakOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared float sSlope[BATCH_SIZE];
groupshared uint sColorRG[BATCH_SIZE];
groupshared uint sColorBA[BATCH_SIZE];
// Double-buffered so thread 0 clearing the next batch's flag cannot race with other waves reading the previous flag.
groupshared uint sAnyActive[2];

[shader("compute")]
[numthreads(BATCH_SIZE, 1, 1)]
void rasterizeFp32(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();

    // Map 128 threads into four 8x4 spatial patches for coherent per-tile branch execution.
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
    float transmittance = 1.0;

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 8.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + 0.5;
        float lx = float(localX) - 7.5;
        uint parity = 0u;

        for (int batchStart = range.x; batchStart < range.y; batchStart += int(BATCH_SIZE))
        {
            int batchCount = min(int(BATCH_SIZE), range.y - batchStart);
            int load = batchStart + int(lid);
            if (load < range.y)
            {
                uint splatIndex = rojoRHI::load<uint2>(root.sortedPairs, load).y;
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
                float halfRowSpan = 7.5 * s;

                [unroll]
                for (uint r = 0; r < TILE_HEIGHT; ++r)
                {
                    float fr = float(r);
                    float vr = fma(t, fr, v0);
                    float peak = fma(-vr, vr, log2Op);
                    float off = fma(w, fr, u0);
                    float uMin = max(0.0, abs(off) - halfRowSpan);
                    if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA)
                    {
                        sRowPeakOffset[r][lid] = packHalf2x16(float2(-100.0, 0.0));
                    }
                    else
                    {
                        sRowPeakOffset[r][lid] = packHalf2x16(float2(max(peak, -65504.0), clamp(off, -65504.0, 65504.0)));
                    }
                }
                sSlope[lid] = s;
                sColorRG[lid] = g.colorRG;
                sColorBA[lid] = g.colorBA;
            }
            if (lid == 0)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            if (inBounds && transmittance >= STOP_TRANSMITTANCE)
            {
                for (int j = 0; j < batchCount; ++j)
                {
                    float2 peakOffset = unpackHalf2x16ToFloat(sRowPeakOffset[localY][j]);
                    float u = fma(sSlope[j], lx, peakOffset.y);
                    float rawPower = fma(-u, u, peakOffset.x);
                    if (rawPower < MIN_LOG2_ALPHA)
                    {
                        continue;
                    }

                    float alpha = exp2(min(rawPower, LOG2_MAX_ALPHA));
                    float3 color = float3(unpackHalf2x16ToFloat(sColorRG[j]), unpackHalf2x16ToFloat(sColorBA[j]).x);
                    float weight = transmittance * alpha;
                    accumulated += weight * color;
                    transmittance -= weight;
                    if (transmittance < STOP_TRANSMITTANCE)
                    {
                        break;
                    }
                }
                if (transmittance >= STOP_TRANSMITTANCE)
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
        rojoRHI::wTexture2D(root.output).Store(pixel, float4(accumulated, 1.0 - transmittance));
    }
}
