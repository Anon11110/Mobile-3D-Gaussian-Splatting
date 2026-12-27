// Tile-based compute rasterization: blends each 16x16 tile's sorted splat instances nearest first into the output
// texture. Kept in a file of its own because Slang emits file-level groupshared arrays in every Metal entry point.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint TILE_SIZE = 16;
// Instances a group loads at once, one per thread
static const uint BATCH_SIZE = TILE_SIZE * TILE_SIZE;
// -0.5 * log2(e), so exp2(NEG_HALF_LOG2_E * x) == exp(-0.5 * x)
static const float NEG_HALF_LOG2_E = -0.7213475204444817;

// Matches Gaussian2D in src/rojo/compute_raster.h and shaders/slang/ComputeRaster.slang.
struct Gaussian2D
{
    float2 screenPos;
    uint factorXY;       // packHalf2x16(l11, l21)
    uint factorZOpacity; // packHalf2x16(l22, opacity)
    uint colorRG;        // packHalf2x16(r, g)
    uint colorBA;        // packHalf2x16(b, 1.0)
};

// Matches RasterRoot in src/rojo/compute_raster.cpp.
struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedPairs; // uint2(packedKey, splatIndex) sorted by tile and depth
    rojoRHI::Addr ranges;
    uint2 size;  // Of the output, in pixels
    uint tilesX;
    uint output; // Storage view
    uint pad0;
    uint pad1;
};

groupshared Gaussian2D sharedSplats[BATCH_SIZE];
// Double-buffered so thread 0 clearing the next batch's flag cannot race with other waves reading the previous batch's flag.
groupshared uint sAnyActive[2];

[shader("compute")]
[numthreads(TILE_SIZE, TILE_SIZE, 1)]
void rasterize(uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();
    uint lid = thread.y * TILE_SIZE + thread.x;
    uint2 pixel = group.xy * TILE_SIZE + thread.xy;
    bool inBounds = all(pixel < root.size);

    int2 range = rojoRHI::load<int2>(root.ranges, group.y * root.tilesX + group.x);

    float3 accumulated = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;

    if (range.x >= 0 && range.y > range.x)
    {
        float2 pixelCenter = float2(pixel) + 0.5;
        uint parity = 0u;
        for (int batchStart = range.x; batchStart < range.y; batchStart += BATCH_SIZE)
        {
            int load = batchStart + int(lid);
            if (load < range.y)
            {
                uint splatIndex = rojoRHI::load<uint2>(root.sortedPairs, load).y;
                sharedSplats[lid] = rojoRHI::load<Gaussian2D>(root.gaussians, splatIndex);
            }
            if (lid == 0)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            int batchCount = min(int(BATCH_SIZE), range.y - batchStart);
            if (inBounds && transmittance >= 1.0 / 255.0)
            {
                for (int i = 0; i < batchCount; ++i)
                {
                    Gaussian2D splat = sharedSplats[i];
                    float2 d = pixelCenter - splat.screenPos;
                    float2 factorZOpacity = unpackHalf2x16ToFloat(splat.factorZOpacity);
                    float2 scaled = float2(dot(unpackHalf2x16ToFloat(splat.factorXY), d), factorZOpacity.x * d.y);
                    float alpha = min(0.99, factorZOpacity.y * exp2(NEG_HALF_LOG2_E * dot(scaled, scaled)));
                    if (alpha < 1.0 / 255.0)
                    {
                        continue;
                    }

                    float3 color = float3(unpackHalf2x16ToFloat(splat.colorRG), unpackHalf2x16ToFloat(splat.colorBA).x);
                    accumulated += transmittance * alpha * color;
                    transmittance *= 1.0 - alpha;
                    // Nothing behind shows through any more
                    if (transmittance < 1.0 / 255.0)
                    {
                        break;
                    }
                }
                if (transmittance >= 1.0 / 255.0)
                {
                    InterlockedOr(sAnyActive[parity], 1u);
                }
            }
            // Before the next batch overwrites the shared splats, and to make sAnyActive[parity] visible to the group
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
