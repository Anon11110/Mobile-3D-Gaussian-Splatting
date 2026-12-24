// Tile-based compute rasterization: projects the splats and makes one instance per 16x16 tile a splat touches,
// finds each tile's piece of the instances sorted by tile and depth, and blends each tile in a thread group.
// The C++ side is src/rojo/compute_raster.cpp, which also sorts the instances between these passes.

import RojoRHI;
import SplatProjection;

static const uint GROUP_SIZE = 256;
static const uint TILE_SIZE = 16;
// Splats add no instances once the counter is this far, so that it does not wrap. Threads that read it at the same
// moment still add RESERVE_SIZE each at most, for which 3 * 2^30 is left: that of 786,432 threads. The same number
// as ComputeRaster::kMaxTileInstances.
static const uint INSTANCE_LIMIT = 1u << 30;
static const uint RESERVE_SIZE = 4096;

// Matches Gaussian2D in src/rojo/compute_raster.h: one splat in pixels, y down.
struct Gaussian2D
{
    float4 conicOpacity; // (a, b, c) of the inverse covariance, a x^2 + 2 b x y + c y^2, and the opacity
    float4 color;
    float2 screenPos;
    float radius;        // Of the box of tiles around the centre
    float depth;         // Distance in front of the camera
};

// ---- Preprocess ----

// Matches PreprocessRoot in src/rojo/compute_raster.cpp.
struct PreprocessRoot
{
    rojoRHI::Addr positions;
    rojoRHI::Addr covariances;   // 2 float4 per splat
    rojoRHI::Addr colors;        // uint2 per splat: half RGBA
    rojoRHI::Addr shRest;        // 6 uint4 per splat: half RGB per coefficient
    rojoRHI::Addr meshIndices;
    rojoRHI::Addr modelMatrices; // 4 float4 columns per mesh
    rojoRHI::Addr gaussians;     // Gaussian2D per splat
    rojoRHI::Addr pairs;         // uint2(depth key, instance index) per instance
    rojoRHI::Addr tiles;         // uint per instance
    rojoRHI::Addr splats;        // uint per instance
    rojoRHI::Addr counter;       // One uint: instances of the frame, which can exceed the capacity
    uint splatCount;
    uint capacity;               // Room for instances
    float4 view0;                // Matrix columns
    float4 view1;
    float4 view2;
    float4 view3;
    float4 projection0;
    float4 projection1;
    float4 projection2;
    float4 projection3;
    float4 cameraPos;
    float2 viewport;
    float2 focal;
    uint2 tileCount;
    float splatScale;
    float alphaCullThreshold;
    float maxSplatRadius;
    uint enableSplatFilter;
    uint pad0;
    uint pad1;
};

// What the functions shared with the precompute pass read.
PrecomputeRoot sharedSettings(PreprocessRoot root)
{
    PrecomputeRoot settings = {};
    settings.covariances = root.covariances;
    settings.shRest = root.shRest;
    settings.viewport = root.viewport;
    settings.focal = root.focal;
    settings.enableSplatFilter = root.enableSplatFilter;
    return settings;
}

// Looks at the bits: fast math lets the compiler assume that there are no NaNs or infinities, and rewrite a
// comparison so that they pass it.
bool isFiniteBits(float value)
{
    return (asuint(value) & 0x7f800000u) != 0x7f800000u;
}

// False when the splat is culled, which leaves `result` as it was.
bool projectSplat<let shDegree : int>(PreprocessRoot root, uint splatIndex, inout Gaussian2D result)
{
    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float4 baseColor = float4(halfLo(colorPacked.x), halfHi(colorPacked.x), halfLo(colorPacked.y), halfHi(colorPacked.y));
    float opacity = baseColor.a;
    if (!(opacity >= root.alphaCullThreshold))
    {
        return false;
    }

    float3 localCenter = rojoRHI::load<float4>(root.positions, splatIndex).xyz;
    uint meshColumn = rojoRHI::load<uint>(root.meshIndices, splatIndex) * 4;
    float4x4 modelMat = matrixFromColumns(
        rojoRHI::load<float4>(root.modelMatrices, meshColumn + 0),
        rojoRHI::load<float4>(root.modelMatrices, meshColumn + 1),
        rojoRHI::load<float4>(root.modelMatrices, meshColumn + 2),
        rojoRHI::load<float4>(root.modelMatrices, meshColumn + 3));
    float3 center = mul(modelMat, float4(localCenter, 1.0)).xyz;

    float4x4 view = matrixFromColumns(root.view0, root.view1, root.view2, root.view3);
    float4 viewPos4 = mul(view, float4(center, 1.0));
    float3 viewPos = viewPos4.xyz;
    float linearDepth = -viewPos.z;
    if (!(linearDepth >= 0.1))
    {
        return false;
    }

    // The centre alone decides, with a wide margin
    float4x4 projection = matrixFromColumns(root.projection0, root.projection1, root.projection2, root.projection3);
    float4 clipPos = mul(projection, viewPos4);
    float2 ndcPos = clipPos.xy / clipPos.w;
    if (!(all(ndcPos >= float2(-1.5, -1.5)) && all(ndcPos <= float2(1.5, 1.5))))
    {
        return false;
    }

    PrecomputeRoot settings = sharedSettings(root);
    float3x3 modelRS = float3x3(modelMat[0].xyz, modelMat[1].xyz, modelMat[2].xyz);
    float3x3 cov3D = mul(mul(modelRS, getCovariance3D(settings, splatIndex)), transpose(modelRS));
    Covariance2D projected = projectCovariance3D(settings, view, cov3D, viewPos);
    opacity *= projected.alphaScale;

    // The covariance has y pointing as in NDC, up, and pixels count down, so the term in x y changes sign.
    // The sign of projection[1][1] is in both the centre and the covariance already.
    float a = projected.cov2d.x;
    float b = -projected.cov2d.y;
    float c = projected.cov2d.z;
    float2 screenPos = (ndcPos * float2(0.5, -0.5) + 0.5) * root.viewport;

    float det = a * c - b * b;
    if (det <= 1e-6)
    {
        a += 1e-6;
        c += 1e-6;
        det = a * c - b * b;
    }
    // A covariance that is huge on screen overflows here, and would give a conic of zeros or NaNs
    if (!(det > 0.0) || !isFiniteBits(det))
    {
        return false;
    }
    float invDet = 1.0 / det;
    float3 conic = float3(c * invDet, -b * invDet, a * invDet);

    // The radius of the box: sqrt(8) standard deviations along the longer axis, capped. The Gaussian
    // keeps its size, so a capped box cuts it off.
    float mid = 0.5 * (a + c);
    float discriminant = max(0.1, mid * mid - det);
    float lambda1 = mid + sqrt(discriminant);
    float lambda2 = mid - sqrt(discriminant);
    if (!(lambda2 > 0.0))
    {
        return false;
    }
    // A NaN that the comparisons above let through ends up in one of these
    if (!isFiniteBits(opacity) || !isFiniteBits(linearDepth) || !isFiniteBits(screenPos.x) || !isFiniteBits(screenPos.y))
    {
        return false;
    }
    float radius = min(sqrt(8.0) * sqrt(max(lambda1, 1e-8)) * root.splatScale, root.maxSplatRadius);

    float3 viewDir = normalize(root.cameraPos.xyz - center);
    float3 color = computeSH<shDegree>(settings, splatIndex, viewDir, baseColor.rgb);

    result.conicOpacity = float4(conic, opacity);
    result.color = float4(color, 1.0);
    result.screenPos = screenPos;
    result.radius = radius;
    result.depth = linearDepth;
    return true;
}

// One instance for every tile the splat's box touches, row by row. Up to RESERVE_SIZE of them are next to each other.
void emitInstances(PreprocessRoot root, uint splatIndex, Gaussian2D gaussian)
{
    int2 first = max(int2(floor((gaussian.screenPos - gaussian.radius) / float(TILE_SIZE))), int2(0, 0));
    int2 last = min(int2(floor((gaussian.screenPos + gaussian.radius) / float(TILE_SIZE))), int2(root.tileCount) - 1);
    if (first.x > last.x || first.y > last.y)
    {
        return;
    }

    uint count = uint(last.x - first.x + 1) * uint(last.y - first.y + 1);
    uint depthKey = floatToSortableUint(gaussian.depth, 1); // Nearest first
    int2 tile = first;
    for (uint begin = 0; begin < count; begin += RESERVE_SIZE)
    {
        // An addition of 0 reads the counter: an ordinary load would race with the additions of other threads
        if (rojoRHI::atomicAdd(root.counter, 0, 0) >= INSTANCE_LIMIT)
        {
            return;
        }
        uint reserved = min(count - begin, RESERVE_SIZE);
        uint instance = rojoRHI::atomicAdd(root.counter, 0, reserved);
        // Those that do not fit are counted all the same, which is how the CPU learns of the room to make. After
        // one of them no other fits, as the counter only grows.
        uint end = min(instance + reserved, root.capacity);
        for (; instance < end; ++instance)
        {
            rojoRHI::store<uint2>(root.pairs, instance, uint2(depthKey, instance));
            rojoRHI::store<uint>(root.tiles, instance, uint(tile.y) * root.tileCount.x + uint(tile.x));
            rojoRHI::store<uint>(root.splats, instance, splatIndex);
            if (++tile.x > last.x)
            {
                tile = int2(first.x, tile.y + 1);
            }
        }
    }
}

void preprocess<let shDegree : int>(uint splatIndex)
{
    PreprocessRoot root = rojoRHI::root<PreprocessRoot>();
    if (splatIndex >= root.splatCount)
    {
        return;
    }

    Gaussian2D gaussian = {};
    gaussian.screenPos = float2(-10000.0, -10000.0); // What a culled splat keeps
    bool visible = projectSplat<shDegree>(root, splatIndex, gaussian);
    rojoRHI::store<Gaussian2D>(root.gaussians, splatIndex, gaussian);
    if (visible)
    {
        emitInstances(root, splatIndex, gaussian);
    }
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh0(uint3 thread : SV_DispatchThreadID)
{
    preprocess<0>(thread.x);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh1(uint3 thread : SV_DispatchThreadID)
{
    preprocess<1>(thread.x);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh2(uint3 thread : SV_DispatchThreadID)
{
    preprocess<2>(thread.x);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh3(uint3 thread : SV_DispatchThreadID)
{
    preprocess<3>(thread.x);
}

// ---- The instances ----

// Matches InstanceArgsRoot in src/rojo/compute_raster.cpp.
struct InstanceArgsRoot
{
    rojoRHI::Addr counter;
    rojoRHI::Addr count;  // One uint: the instances that are there
    rojoRHI::Addr groups; // rojoRHI::DispatchIndirectArgs over them
    uint capacity;
    uint pad;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void writeInstanceArgs()
{
    InstanceArgsRoot root = rojoRHI::root<InstanceArgsRoot>();
    uint count = min(rojoRHI::load<uint>(root.counter, 0), root.capacity);
    rojoRHI::store<uint>(root.count, 0, count);
    // No instances, no groups
    rojoRHI::store<uint3>(root.groups, 0, uint3((count + GROUP_SIZE - 1) / GROUP_SIZE, 1, 1));
}

// Matches RekeyRoot in src/rojo/compute_raster.cpp.
struct RekeyRoot
{
    rojoRHI::Addr sortedInstances; // By depth
    rojoRHI::Addr tiles;
    rojoRHI::Addr count;
    rojoRHI::Addr pairs;
};

// Writes the pairs of the second sort: the instances in depth order, keyed by tile.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void rekey(uint3 thread : SV_DispatchThreadID)
{
    RekeyRoot root = rojoRHI::root<RekeyRoot>();
    if (thread.x >= rojoRHI::load<uint>(root.count, 0))
    {
        return;
    }
    uint instance = rojoRHI::load<uint>(root.sortedInstances, thread.x);
    rojoRHI::store<uint2>(root.pairs, thread.x, uint2(rojoRHI::load<uint>(root.tiles, instance), instance));
}

// Matches RangesRoot in src/rojo/compute_raster.cpp.
struct RangesRoot
{
    rojoRHI::Addr sortedInstances; // By tile, and by depth within a tile
    rojoRHI::Addr tiles;
    rojoRHI::Addr count;
    rojoRHI::Addr ranges;          // int2(first, end) per tile, filled with -1 before
    uint tileCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Where the tile changes, one range ends and the next begins.
[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void identifyRanges(uint3 thread : SV_DispatchThreadID)
{
    RangesRoot root = rojoRHI::root<RangesRoot>();
    uint index = thread.x;
    uint count = rojoRHI::load<uint>(root.count, 0);
    if (index >= count)
    {
        return;
    }

    uint tile = rojoRHI::load<uint>(root.tiles, rojoRHI::load<uint>(root.sortedInstances, index));
    if (tile >= root.tileCount)
    {
        return;
    }
    if (index == 0)
    {
        rojoRHI::store<int>(root.ranges, tile * 2, 0);
    }
    else
    {
        uint previous = rojoRHI::load<uint>(root.tiles, rojoRHI::load<uint>(root.sortedInstances, index - 1));
        if (tile != previous)
        {
            rojoRHI::store<int>(root.ranges, tile * 2, int(index));
            if (previous < root.tileCount)
            {
                rojoRHI::store<int>(root.ranges, previous * 2 + 1, int(index));
            }
        }
    }
    if (index == count - 1)
    {
        rojoRHI::store<int>(root.ranges, tile * 2 + 1, int(index + 1));
    }
}

// ---- Tiles ----

// Matches RasterRoot in src/rojo/compute_raster.cpp.
struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedInstances;
    rojoRHI::Addr splats;
    rojoRHI::Addr ranges;
    uint2 size;  // Of the output, in pixels
    uint tilesX;
    uint output; // Storage view
};

// Instances a group loads at once, one per thread
static const uint BATCH_SIZE = TILE_SIZE * TILE_SIZE;

// The part of a Gaussian2D the blend needs, packed to 16 bits except the position.
struct GaussianShared
{
    float2 screenPos;
    uint conicXY;
    uint conicZOpacity;
    uint colorRG;
    uint colorBA;
};

groupshared GaussianShared sharedSplats[BATCH_SIZE];

uint packFloat16x2(float2 v)
{
    return f32tof16(v.x) | (f32tof16(v.y) << 16);
}

float2 unpackFloat16x2(uint packed)
{
    return float2(halfLo(packed), halfHi(packed));
}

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
        for (int batchStart = range.x; batchStart < range.y; batchStart += BATCH_SIZE)
        {
            int load = batchStart + int(lid);
            if (load < range.y)
            {
                uint instance = rojoRHI::load<uint>(root.sortedInstances, load);
                Gaussian2D gaussian = rojoRHI::load<Gaussian2D>(root.gaussians, rojoRHI::load<uint>(root.splats, instance));

                GaussianShared packed;
                packed.screenPos = gaussian.screenPos;
                packed.conicXY = packFloat16x2(gaussian.conicOpacity.xy);
                packed.conicZOpacity = packFloat16x2(gaussian.conicOpacity.zw);
                packed.colorRG = packFloat16x2(gaussian.color.rg);
                packed.colorBA = packFloat16x2(gaussian.color.ba);
                sharedSplats[lid] = packed;
            }
            GroupMemoryBarrierWithGroupSync();

            int batchCount = min(int(BATCH_SIZE), range.y - batchStart);
            if (inBounds)
            {
                float2 pixelCenter = float2(pixel) + 0.5;
                for (int i = 0; i < batchCount; ++i)
                {
                    // Nothing behind shows through any more
                    if (transmittance < 1.0 / 255.0)
                    {
                        break;
                    }

                    GaussianShared splat = sharedSplats[i];
                    float2 d = pixelCenter - splat.screenPos;
                    float2 conicXY = unpackFloat16x2(splat.conicXY);
                    float2 conicZOpacity = unpackFloat16x2(splat.conicZOpacity);
                    float power = -0.5 * (conicXY.x * d.x * d.x + 2.0 * conicXY.y * d.x * d.y + conicZOpacity.x * d.y * d.y);
                    if (power > 0.0)
                    {
                        continue;
                    }

                    float alpha = min(0.99, conicZOpacity.y * exp(power));
                    if (alpha < 1.0 / 255.0)
                    {
                        continue;
                    }

                    float3 color = float3(unpackFloat16x2(splat.colorRG), unpackFloat16x2(splat.colorBA).x);
                    accumulated += transmittance * alpha * color;
                    transmittance *= 1.0 - alpha;
                }
            }
            // Before the next batch overwrites the shared splats
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (inBounds)
    {
        rojoRHI::wTexture2D(root.output).Store(pixel, float4(accumulated, 1.0 - transmittance));
    }
}
