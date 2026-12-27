// Tile-based compute rasterization: projects the splats and makes one instance per 16x16 tile a splat touches,
// finds each tile's piece of the instances sorted by tile and depth, and blends each tile in a thread group.
// The C++ side is src/rojo/compute_raster.cpp, which also sorts the instances between these passes.

import RojoRHI;
import SplatProjection;

static const uint GROUP_SIZE = 256;
static const uint TILE_SIZE = 16;
// No instances are reserved once the counter is this far, so that it does not wrap. A reservation is for a piece of a
// large splat or for all small splats of a thread group, RESERVE_SIZE instances at most. Threads that read the counter
// at the same moment still add that much each at most, for which 3 * 2^30 is left: that of 786,432 threads. The same
// number as ComputeRaster::kMaxTileInstances.
static const uint INSTANCE_LIMIT = 1u << 30;
static const uint RESERVE_SIZE = 4096;
// A splat with at most this many tiles is small, and its group reserves for it. A whole group of them takes no more
// than RESERVE_SIZE.
static const uint SMALL_SPLAT_TILES = RESERVE_SIZE / GROUP_SIZE;
// What a refused reservation gives. No reserved instance is as high.
static const uint NOT_RESERVED = 0xffffffffu;
static const float MAX_HALF = 65504.0;

// Matches Gaussian2D in src/rojo/compute_raster.h: one splat in pixels, y down.
struct Gaussian2D
{
    // (l11, l21, l22) and the opacity. The exponent of the Gaussian is -0.5 ((l11 x + l21 y)^2 + (l22 y)^2): L is the
    // Cholesky factor of the inverse covariance. All fit in a half.
    float4 factorOpacity;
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
    // A covariance that is huge on screen overflows here, and would give a factor of zeros or NaNs
    if (!(det > 0.0) || !isFiniteBits(det))
    {
        return false;
    }
    // Straight from the covariance, as l22 from the inverse would be a small difference of large numbers for a thin splat
    float sqrtDet = sqrt(det);
    float sqrtC = sqrt(c);
    float3 factor = float3(sqrtC / sqrtDet, -b / (sqrtC * sqrtDet), 1.0 / sqrtC);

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
    // A NaN or infinity that the comparisons above let through ends up in one of these. Before any more arithmetic on
    // them, which fast math may turn into finite numbers.
    if (!isFiniteBits(opacity) || !isFiniteBits(linearDepth) || !isFiniteBits(screenPos.x) || !isFiniteBits(screenPos.y) ||
        !isFiniteBits(factor.x) || !isFiniteBits(factor.y) || !isFiniteBits(factor.z))
    {
        return false;
    }
    // All by the same scale, which keeps the direction of the splat
    float largest = max(max(factor.x, abs(factor.y)), factor.z);
    if (largest > MAX_HALF)
    {
        factor *= MAX_HALF / largest;
    }
    float radius = min(sqrt(8.0) * sqrt(max(lambda1, 1e-8)) * root.splatScale, root.maxSplatRadius);

    float3 viewDir = normalize(root.cameraPos.xyz - center);
    float3 color = computeSH<shDegree>(settings, splatIndex, viewDir, baseColor.rgb);

    result.factorOpacity = float4(factor, opacity);
    result.color = float4(color, 1.0);
    result.screenPos = screenPos;
    result.radius = radius;
    result.depth = linearDepth;
    return true;
}

// The tiles a splat's box touches, from `first` to `last`. A count of 0 when it misses the target.
struct TileBox
{
    int2 first;
    int2 last;
    uint count;
};

TileBox touchedTiles(PreprocessRoot root, Gaussian2D gaussian)
{
    TileBox box = {};
    box.first = max(int2(floor((gaussian.screenPos - gaussian.radius) / float(TILE_SIZE))), int2(0, 0));
    box.last = min(int2(floor((gaussian.screenPos + gaussian.radius) / float(TILE_SIZE))), int2(root.tileCount) - 1);
    if (box.first.x <= box.last.x && box.first.y <= box.last.y)
    {
        box.count = uint(box.last.x - box.first.x + 1) * uint(box.last.y - box.first.y + 1);
    }
    return box;
}

// Adds `count` instances, RESERVE_SIZE at most, to the counter and returns the first, or NOT_RESERVED at the limit.
uint reserveInstances(PreprocessRoot root, uint count)
{
    // An addition of 0 reads the counter: an ordinary load would race with the additions of other threads
    if (rojoRHI::atomicAdd(root.counter, 0, 0) >= INSTANCE_LIMIT)
    {
        return NOT_RESERVED;
    }
    return rojoRHI::atomicAdd(root.counter, 0, count);
}

// One instance for every tile of the box, row by row. A small splat's are all next to each other, from `smallFirst`
// on. A large one reserves its own here, up to RESERVE_SIZE next to each other.
void emitInstances(PreprocessRoot root, uint splatIndex, float depth, TileBox box, uint smallFirst)
{
    uint depthKey = floatToSortableUint(depth, 1); // Nearest first
    int2 tile = box.first;
    for (uint begin = 0; begin < box.count; begin += RESERVE_SIZE)
    {
        uint reserved = min(box.count - begin, RESERVE_SIZE);
        uint instance = smallFirst;
        if (box.count > SMALL_SPLAT_TILES)
        {
            instance = reserveInstances(root, reserved);
        }
        if (instance == NOT_RESERVED)
        {
            return;
        }
        // Those that do not fit are counted all the same, which is how the CPU learns of the room to make. After
        // one of them no other fits, as the counter only grows.
        uint end = min(instance + reserved, root.capacity);
        for (; instance < end; ++instance)
        {
            rojoRHI::store<uint2>(root.pairs, instance, uint2(depthKey, instance));
            rojoRHI::store<uint>(root.tiles, instance, uint(tile.y) * root.tileCount.x + uint(tile.x));
            rojoRHI::store<uint>(root.splats, instance, splatIndex);
            if (++tile.x > box.last.x)
            {
                tile = int2(box.first.x, tile.y + 1);
            }
        }
    }
}

groupshared Atomic<uint> sSmallCount; // Instances of the group's small splats
groupshared uint sSmallFirst; // The first of them, or NOT_RESERVED

// So that fewer atomics meet on the counter, small splats reserve once per thread group: each takes its place among
// them with a groupshared atomic, and the first thread reserves their sum.
void preprocess<let shDegree : int>(uint splatIndex, uint threadIndex)
{
    PreprocessRoot root = rojoRHI::root<PreprocessRoot>();

    // Cleared before any thread adds to it
    if (threadIndex == 0)
    {
        sSmallCount.store(0);
    }
    GroupMemoryBarrierWithGroupSync();

    Gaussian2D gaussian = {};
    gaussian.screenPos = float2(-10000.0, -10000.0); // What a culled splat keeps
    TileBox box = {};                                // No tiles, unless the splat is visible
    if (splatIndex < root.splatCount)
    {
        bool visible = projectSplat<shDegree>(root, splatIndex, gaussian);
        rojoRHI::store<Gaussian2D>(root.gaussians, splatIndex, gaussian);
        if (visible)
        {
            box = touchedTiles(root, gaussian);
        }
    }

    uint offset = 0;
    if (box.count > 0 && box.count <= SMALL_SPLAT_TILES)
    {
        offset = sSmallCount.add(box.count);
    }
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex == 0)
    {
        sSmallFirst = NOT_RESERVED;
        const uint smallCount = sSmallCount.load();
        // A group without small splats leaves the counter alone
        if (smallCount > 0)
        {
            sSmallFirst = reserveInstances(root, smallCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // NOT_RESERVED stays as it is: with an offset added, it would wrap to the first instances
    uint smallFirst = sSmallFirst;
    if (smallFirst != NOT_RESERVED)
    {
        smallFirst += offset;
    }
    emitInstances(root, splatIndex, gaussian.depth, box, smallFirst);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh0(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    preprocess<0>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh1(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    preprocess<1>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh2(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    preprocess<2>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void preprocessSh3(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    preprocess<3>(thread.x, threadIndex);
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

// The part of a Gaussian2D the blend needs, packed to 16 bits except the position. That is why the ellipse is a factor:
// the inverse covariance itself falls below the normal range of a half when a splat is hundreds of pixels wide, and
// rounding it can make the exponent positive along a thin one.
struct GaussianShared
{
    float2 screenPos;
    uint factorXY;       // l11, l21
    uint factorZOpacity; // l22, opacity
    uint colorRG;
    uint colorBA;
};

groupshared GaussianShared sharedSplats[BATCH_SIZE];

uint packFloat16x2(float2 v)
{
    return packHalf2x16(v);
}

float2 unpackFloat16x2(uint packed)
{
    return unpackHalf2x16ToFloat(packed);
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
                packed.factorXY = packFloat16x2(gaussian.factorOpacity.xy);
                packed.factorZOpacity = packFloat16x2(gaussian.factorOpacity.zw);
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
                    float2 factorZOpacity = unpackFloat16x2(splat.factorZOpacity);
                    float2 scaled = float2(dot(unpackFloat16x2(splat.factorXY), d), factorZOpacity.x * d.y);
                    float alpha = min(0.99, factorZOpacity.y * exp(-0.5 * dot(scaled, scaled)));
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
