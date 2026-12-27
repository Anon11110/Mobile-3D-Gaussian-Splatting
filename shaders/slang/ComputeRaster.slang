// Tile-based compute rasterization: projects the splats and makes one instance per 16x8 tile a splat touches,
// and finds each tile's piece of the instances sorted by tile and depth. The tile rasterize passes live in
// ComputeRasterTileFp16.slang and ComputeRasterTileFp32.slang so their groupshared arrays are not declared in
// these entries on Metal and so Float16 stays isolated to the FP16 entry.
// The C++ side is src/rojo/compute_raster.cpp, which also sorts the instances between these passes.

import RojoRHI;
import SplatProjection;

static const uint GROUP_SIZE = 256;
static const uint TILE_WIDTH = 16;
static const uint TILE_HEIGHT = 8;
// sqrt(0.5 * log2(e)), so squaring the pre-scaled Cholesky factor yields the base-2 Gaussian falloff directly.
static const float SQRT_HALF_LOG2_E = 0.849321800288019;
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

// Matches Gaussian2D in src/rojo/compute_raster.h and ComputeRasterTileFp{16,32}.slang: one splat in pixels,
// y down, pre-packed to 16-bit halves except the position.
// That is why the ellipse is a factor: the inverse covariance itself falls below the normal range of a half when
// a splat is hundreds of pixels wide, and rounding it can make the exponent positive along a thin one.
struct Gaussian2D
{
    float2 screenPos;
    uint factorXY;       // packHalf2x16(l11, l21) * sqrt(0.5 * log2(e))
    uint factorZOpacity; // packHalf2x16(l22 * sqrt(0.5 * log2(e)), log2(opacity))
    uint colorRG;        // packHalf2x16(r, g)
    uint colorBA;        // packHalf2x16(b, -1.0)
};

// Exact tile coverage of a splat's opacity-adaptive ellipse d^T cov^-1 d <= t, clamped to its tight AABB.
// Small AABBs (<= 16 tiles) store an exact 16-bit overlap mask; larger AABBs use an exact slab walk along the
// shorter tile axis.
struct TileBounds
{
    int2 first;
    int2 last;
    uint count;
    uint aabbTiles;
    uint smallMask;
    bool walkY;
    float2 screenUV;
    float2 tileStepUV;
    float slope;
    float widthScale;
    float invSqrtCovVV;
    float t;
    float ruEll;
    float vAtRu;
};

// ---- Preprocess ----

// Matches PreprocessRoot in src/rojo/compute_raster.cpp.
struct PreprocessRoot
{
    rojoRHI::Addr positions;     // uint4 per splat: float3 pos + (half opacity | uint16 meshIndex)
    rojoRHI::Addr quatScale;     // uint4 per splat: float3 scale + uint32 smallest-three unit quat
    rojoRHI::Addr colors;        // uint2 per splat: half RGBA
    rojoRHI::Addr shRest;        // MXINT8 AoSoA-32 blocks per 32 splats
    rojoRHI::Addr modelMatrices; // 4 float4 columns per mesh
    rojoRHI::Addr gaussians;     // Gaussian2D per splat
    rojoRHI::Addr pairs;         // uint2((tile << depthBits) | quantizedDepth, splatIndex) per instance
    rojoRHI::Addr counter;       // One uint: instances of the frame, which can exceed the capacity
    uint splatCount;
    uint capacity;               // Room for instances
    uint enableSplatFilter;
    uint depthBits;              // Low bits of the sort key holding quantized depth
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
    float depthScale;            // Monotonic depth mapping scale: q = z / (z + depthScale)
    uint pad0;
    uint pad1;
};

// What the functions shared with the precompute pass read.
PrecomputeRoot sharedSettings(PreprocessRoot root)
{
    PrecomputeRoot settings = {};
    settings.quatScale = root.quatScale;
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

// Evaluates d^T cov^-1 d = (l11 x + l21 y)^2 + (l22 y)^2 using the unclamped Cholesky factor.
float evalQuadraticForm(float3 factor, float x, float y)
{
    float u = factor.x * x + factor.y * y;
    float v = factor.z * y;
    return u * u + v * v;
}

// Exact FlashGS 4-edge + center-inside test for whether ellipse d^T cov^-1 d <= t overlaps tile (tx, ty).
// Note -qb/qa = b/c and -qb/qc = b/a, independent of det.
bool ellipseOverlapsTile(int2 tile, float2 screenPos, float3 factor, float bOverC, float bOverA, float t)
{
    float rx0 = float(tile.x * int(TILE_WIDTH)) - screenPos.x;
    float rx1 = rx0 + float(TILE_WIDTH);
    float ry0 = float(tile.y * int(TILE_HEIGHT)) - screenPos.y;
    float ry1 = ry0 + float(TILE_HEIGHT);

    if (rx0 <= 0.0 && 0.0 <= rx1 && ry0 <= 0.0 && 0.0 <= ry1)
    {
        return true;
    }

    float x0 = clamp(bOverC * ry0, rx0, rx1);
    float x1 = clamp(bOverC * ry1, rx0, rx1);
    float y0 = clamp(bOverA * rx0, ry0, ry1);
    float y1 = clamp(bOverA * rx1, ry0, ry1);

    float d0 = evalQuadraticForm(factor, x0, ry0);
    float d1 = evalQuadraticForm(factor, x1, ry1);
    float d2 = evalQuadraticForm(factor, rx0, y0);
    float d3 = evalQuadraticForm(factor, rx1, y1);
    return min(min(d0, d1), min(d2, d3)) <= t;
}

// Exact interval [uLo, uHi] where ellipse intersects line v = rv (relative to center). False when it misses.
bool evalEllipseLine(TileBounds bounds, float rv, out float uLo, out float uHi)
{
    float vNorm = rv * bounds.invSqrtCovVV;
    float disc = bounds.t - vNorm * vNorm;
    if (disc < 0.0)
    {
        uLo = 0.0;
        uHi = 0.0;
        return false;
    }
    float uc = bounds.slope * rv;
    float du = bounds.widthScale * sqrt(disc);
    uLo = uc - du;
    uHi = uc + du;
    return true;
}

// Tile range [tuFirst, tuLast] along u overlapped by the ellipse in slab tileV (updates prev line state).
bool nextSlabRange(TileBounds bounds, int tileV, int uFirst, int uLast,
                   inout bool validPrev, inout float uPrevLo, inout float uPrevHi,
                   out int tuFirst, out int tuLast)
{
    float rv0 = float(tileV) * bounds.tileStepUV.y - bounds.screenUV.y;
    float rv1 = rv0 + bounds.tileStepUV.y;

    float uNextLo, uNextHi;
    bool validNext = evalEllipseLine(bounds, rv1, uNextLo, uNextHi);

    bool hit = false;
    float uLo = 1e30;
    float uHi = -1e30;
    if (validPrev)
    {
        uLo = min(uLo, uPrevLo);
        uHi = max(uHi, uPrevHi);
        hit = true;
    }
    if (validNext)
    {
        uLo = min(uLo, uNextLo);
        uHi = max(uHi, uNextHi);
        hit = true;
    }
    if (rv0 <= bounds.vAtRu && bounds.vAtRu <= rv1)
    {
        uLo = min(uLo, bounds.ruEll);
        uHi = max(uHi, bounds.ruEll);
        hit = true;
    }
    if (rv0 <= -bounds.vAtRu && -bounds.vAtRu <= rv1)
    {
        uLo = min(uLo, -bounds.ruEll);
        uHi = max(uHi, -bounds.ruEll);
        hit = true;
    }

    validPrev = validNext;
    uPrevLo = uNextLo;
    uPrevHi = uNextHi;

    if (!hit)
    {
        tuFirst = 1;
        tuLast = 0;
        return false;
    }
    tuFirst = max(uFirst, int(floor((bounds.screenUV.x + uLo) / bounds.tileStepUV.x)));
    tuLast = min(uLast, int(floor((bounds.screenUV.x + uHi) / bounds.tileStepUV.x)));
    return tuFirst <= tuLast;
}

TileBounds computeTileBounds(PreprocessRoot root, float2 screenPos, float a, float b, float c, float sqrtDet, float3 rawFactor, float t)
{
    TileBounds bounds = {};
    float sqrtT = sqrt(t);
    float sqrtA = sqrt(a);
    float sqrtC = sqrt(c);
    float rxEll = sqrtT * sqrtA;
    float ryEll = sqrtT * sqrtC;
    float rx = min(rxEll, root.maxSplatRadius);
    float ry = min(ryEll, root.maxSplatRadius);
    if (!isFiniteBits(rx) || !isFiniteBits(ry))
    {
        return bounds;
    }

    bounds.first = max(int2(floor((screenPos - float2(rx, ry)) / float2(TILE_WIDTH, TILE_HEIGHT))), int2(0, 0));
    bounds.last = min(int2(floor((screenPos + float2(rx, ry)) / float2(TILE_WIDTH, TILE_HEIGHT))), int2(root.tileCount) - 1);
    if (bounds.first.x > bounds.last.x || bounds.first.y > bounds.last.y)
    {
        return bounds;
    }

    uint boxW = uint(bounds.last.x - bounds.first.x + 1);
    uint boxH = uint(bounds.last.y - bounds.first.y + 1);
    bounds.aabbTiles = boxW * boxH;

    if (bounds.aabbTiles <= SMALL_SPLAT_TILES)
    {
        float bOverC = b / c;
        float bOverA = b / a;
        uint mask = 0u;
        uint bit = 0u;
        for (int ty = bounds.first.y; ty <= bounds.last.y; ++ty)
        {
            for (int tx = bounds.first.x; tx <= bounds.last.x; ++tx)
            {
                if (ellipseOverlapsTile(int2(tx, ty), screenPos, rawFactor, bOverC, bOverA, t))
                {
                    mask |= (1u << bit);
                }
                ++bit;
            }
        }
        bounds.smallMask = mask;
        bounds.count = countbits(mask);
        return bounds;
    }

    // Larger AABBs: walk slabs along the shorter tile axis (reusing each shared edge intersection).
    bounds.walkY = boxH <= boxW;
    bounds.t = t;
    int vFirst, vLast, uFirst, uLast;
    if (bounds.walkY)
    {
        bounds.screenUV = screenPos;
        bounds.tileStepUV = float2(TILE_WIDTH, TILE_HEIGHT);
        bounds.slope = b / c;
        bounds.invSqrtCovVV = 1.0 / sqrtC;
        bounds.widthScale = sqrtDet * bounds.invSqrtCovVV;
        bounds.ruEll = rxEll;
        bounds.vAtRu = (b / sqrtA) * sqrtT;
        vFirst = bounds.first.y;
        vLast = bounds.last.y;
        uFirst = bounds.first.x;
        uLast = bounds.last.x;
    }
    else
    {
        bounds.screenUV = screenPos.yx;
        bounds.tileStepUV = float2(TILE_HEIGHT, TILE_WIDTH);
        bounds.slope = b / a;
        bounds.invSqrtCovVV = 1.0 / sqrtA;
        bounds.widthScale = sqrtDet * bounds.invSqrtCovVV;
        bounds.ruEll = ryEll;
        bounds.vAtRu = (b / sqrtC) * sqrtT;
        vFirst = bounds.first.x;
        vLast = bounds.last.x;
        uFirst = bounds.first.y;
        uLast = bounds.last.y;
    }

    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * bounds.tileStepUV.y - bounds.screenUV.y, uPrevLo, uPrevHi);
    uint count = 0u;
    for (int tileV = vFirst; tileV <= vLast; ++tileV)
    {
        int tuFirst, tuLast;
        if (nextSlabRange(bounds, tileV, uFirst, uLast, validPrev, uPrevLo, uPrevHi, tuFirst, tuLast))
        {
            count += uint(tuLast - tuFirst + 1);
        }
    }
    bounds.count = count;
    return bounds;
}

// False when the splat is culled or misses the target, leaving `result` and `bounds` untouched.
bool projectSplat<let shDegree : int>(PreprocessRoot root, uint splatIndex, out Gaussian2D result, out TileBounds bounds, out float depth)
{
    result = {};
    bounds = {};
    depth = 0.0;

    // Load position, raw opacity and mesh index in one 16-byte uint4 load (avoids float-register NaN/FTZ hazards).
    uint4 posRaw = rojoRHI::load<uint4>(root.positions, splatIndex);
    float opacity = halfLo(posRaw.w & 0xFFFFu);
    if (!(opacity >= root.alphaCullThreshold))
    {
        return false;
    }

    float3 localCenter = asfloat(posRaw.xyz);
    uint meshColumn = (posRaw.w >> 16) * 4u;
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

    float3 scale;
    float4 quat;
    loadQuatScale(root.quatScale, splatIndex, scale, quat);
    if (!isFiniteBits(scale.x) || !isFiniteBits(scale.y) || !isFiniteBits(scale.z))
    {
        return false;
    }

    PrecomputeRoot settings = sharedSettings(root);
    float3x3 modelRS = float3x3(modelMat[0].xyz, modelMat[1].xyz, modelMat[2].xyz);
    Covariance2D projected = projectQuatScaleToCov2D(settings, view, modelRS, scale, quat, viewPos);
    opacity *= projected.alphaScale;
    if (!(opacity >= root.alphaCullThreshold))
    {
        return false;
    }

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
    float3 rawFactor = float3(sqrtC / sqrtDet, -b / (sqrtC * sqrtDet), 1.0 / sqrtC);

    // Check positive definiteness of the 2x2 covariance
    float mid = 0.5 * (a + c);
    float discriminant = max(0.1, mid * mid - det);
    float lambda2 = mid - sqrt(discriminant);
    if (!(lambda2 > 0.0))
    {
        return false;
    }
    // A NaN or infinity that the comparisons above let through ends up in one of these. Before any more arithmetic on
    // them, which fast math may turn into finite numbers.
    if (!isFiniteBits(opacity) || !isFiniteBits(linearDepth) || !isFiniteBits(screenPos.x) || !isFiniteBits(screenPos.y) ||
        !isFiniteBits(rawFactor.x) || !isFiniteBits(rawFactor.y) || !isFiniteBits(rawFactor.z))
    {
        return false;
    }

    // Opacity-adaptive Mahalanobis threshold: skip pixels where alpha = opacity * exp(-0.5 * t) < 1/255, capped at 8.0.
    float tBase = min(8.0, 2.0 * log(max(opacity * 255.0, 1.0)));
    float t = tBase * root.splatScale * root.splatScale;
    if (!(t > 0.0))
    {
        return false;
    }

    bounds = computeTileBounds(root, screenPos, a, b, c, sqrtDet, rawFactor, t);
    if (bounds.count == 0)
    {
        return false;
    }

    // Pre-scale the Cholesky factor by sqrt(0.5 * log2(e)) so the tile rasterizer evaluates base-2 exp2 directly.
    // Scaling all three components together keeps the direction of the ellipse when clamping to MAX_HALF.
    float3 factor = rawFactor * SQRT_HALF_LOG2_E;
    float largest = max(max(factor.x, abs(factor.y)), factor.z);
    if (largest > MAX_HALF)
    {
        factor *= MAX_HALF / largest;
    }

    // Load DC color and evaluate SH only for splats that overlap at least one tile
    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float3 baseRgb = float3(unpackHalf2x16ToFloat(colorPacked.x), halfLo(colorPacked.y));
    float log2Opacity = log2(opacity);
    float3 viewDir = normalize(root.cameraPos.xyz - center);
    float3 color = computeSH<shDegree>(settings, splatIndex, viewDir, baseRgb);

    result.screenPos = screenPos;
    result.factorXY = packHalf2x16(factor.xy);
    result.factorZOpacity = packHalf2x16(float2(factor.z, log2Opacity));
    result.colorRG = packHalf2x16(color.rg);
    result.colorBA = packHalf2x16(float2(color.b, -1.0));
    depth = linearDepth;
    return true;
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

// Quantizes linear depth z > 0 monotonically into [0, (1 << min(depthBits, 24)) - 1] without far-plane clipping.
uint quantizeDepth(float depth, uint depthBits, float depthScale)
{
    uint quantBits = min(depthBits, 24u);
    uint maxKey = (1u << quantBits) - 1u;
    float q = depth / (depth + depthScale);
    return min(uint(round(q * float(maxKey))), maxKey);
}

// Reserves any remaining large-splat instances past `capacity` so `counter` still reports the true total needed.
void reserveOverflow(PreprocessRoot root, uint remaining)
{
    while (remaining > 0u)
    {
        uint chunk = min(remaining, RESERVE_SIZE);
        if (reserveInstances(root, chunk) == NOT_RESERVED)
        {
            return;
        }
        remaining -= chunk;
    }
}

// One instance for every tile overlapped by the splat's ellipse. A small splat's are all next to each other, from
// `smallFirst` on. A large one reserves its own here, up to RESERVE_SIZE next to each other.
void emitInstances(PreprocessRoot root, uint splatIndex, float depth, TileBounds bounds, uint smallFirst)
{
    if (bounds.count == 0u)
    {
        return;
    }

    uint depthKey = quantizeDepth(depth, root.depthBits, root.depthScale); // Nearest first

    if (bounds.aabbTiles <= SMALL_SPLAT_TILES)
    {
        if (smallFirst == NOT_RESERVED)
        {
            return;
        }
        uint boxW = uint(bounds.last.x - bounds.first.x + 1);
        uint mask = bounds.smallMask;
        uint instance = smallFirst;
        while (mask != 0u && instance < root.capacity)
        {
            uint bit = firstbitlow(mask);
            mask &= mask - 1u;
            uint tx = uint(bounds.first.x) + (bit % boxW);
            uint ty = uint(bounds.first.y) + (bit / boxW);
            uint tileId = ty * root.tileCount.x + tx;
            uint packedKey = (tileId << root.depthBits) | depthKey;
            rojoRHI::store<uint2>(root.pairs, instance, uint2(packedKey, splatIndex));
            ++instance;
        }
        return;
    }

    bool isSmall = bounds.count <= SMALL_SPLAT_TILES;
    if (isSmall && smallFirst == NOT_RESERVED)
    {
        return;
    }
    uint instance = isSmall ? smallFirst : 0u;
    uint remainingInChunk = isSmall ? bounds.count : 0u;
    uint totalRemaining = bounds.count;

    int vFirst = bounds.walkY ? bounds.first.y : bounds.first.x;
    int vLast = bounds.walkY ? bounds.last.y : bounds.last.x;
    int uFirst = bounds.walkY ? bounds.first.x : bounds.first.y;
    int uLast = bounds.walkY ? bounds.last.x : bounds.last.y;

    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * bounds.tileStepUV.y - bounds.screenUV.y, uPrevLo, uPrevHi);

    for (int tileV = vFirst; tileV <= vLast && totalRemaining > 0u; ++tileV)
    {
        int tuFirst, tuLast;
        if (!nextSlabRange(bounds, tileV, uFirst, uLast, validPrev, uPrevLo, uPrevHi, tuFirst, tuLast))
        {
            continue;
        }
        for (int tileU = tuFirst; tileU <= tuLast && totalRemaining > 0u; ++tileU)
        {
            if (remainingInChunk == 0u)
            {
                uint chunk = min(totalRemaining, RESERVE_SIZE);
                instance = reserveInstances(root, chunk);
                if (instance == NOT_RESERVED)
                {
                    return;
                }
                remainingInChunk = chunk;
                if (instance >= root.capacity)
                {
                    reserveOverflow(root, totalRemaining - chunk);
                    return;
                }
            }
            if (instance < root.capacity)
            {
                uint tx = uint(bounds.walkY ? tileU : tileV);
                uint ty = uint(bounds.walkY ? tileV : tileU);
                uint tileId = ty * root.tileCount.x + tx;
                uint packedKey = (tileId << root.depthBits) | depthKey;
                rojoRHI::store<uint2>(root.pairs, instance, uint2(packedKey, splatIndex));
            }
            ++instance;
            --remainingInChunk;
            --totalRemaining;
        }
    }
}

groupshared uint sSmallCount; // Instances of the group's small splats
groupshared uint sSmallFirst; // The first of them, or NOT_RESERVED

// So that fewer atomics meet on the counter, small splats reserve once per thread group: each takes its place among
// them with a groupshared atomic, and the first thread reserves their sum.
void preprocess<let shDegree : int>(uint splatIndex, uint threadIndex)
{
    PreprocessRoot root = rojoRHI::root<PreprocessRoot>();

    // Cleared before any thread adds to it
    if (threadIndex == 0)
    {
        sSmallCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    TileBounds bounds = {};
    float depth = 0.0;
    if (splatIndex < root.splatCount)
    {
        Gaussian2D gaussian;
        if (projectSplat<shDegree>(root, splatIndex, gaussian, bounds, depth))
        {
            rojoRHI::store<Gaussian2D>(root.gaussians, splatIndex, gaussian);
        }
    }

    uint offset = 0;
    if (bounds.count > 0 && bounds.count <= SMALL_SPLAT_TILES)
    {
        InterlockedAdd(sSmallCount, bounds.count, offset);
    }
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex == 0)
    {
        sSmallFirst = NOT_RESERVED;
        // A group without small splats leaves the counter alone
        if (sSmallCount > 0)
        {
            sSmallFirst = reserveInstances(root, sSmallCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // NOT_RESERVED stays as it is: with an offset added, it would wrap to the first instances
    uint smallFirst = sSmallFirst;
    if (smallFirst != NOT_RESERVED)
    {
        smallFirst += offset;
    }
    emitInstances(root, splatIndex, depth, bounds, smallFirst);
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

// Matches RangesRoot in src/rojo/compute_raster.cpp.
struct RangesRoot
{
    rojoRHI::Addr sortedPairs; // uint2((tile << depthBits) | quantizedDepth, splatIndex) sorted ascending
    rojoRHI::Addr count;
    rojoRHI::Addr ranges;      // int2(first, end) per tile, filled with -1 before
    uint tileCount;
    uint depthBits;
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

    uint tile = rojoRHI::load<uint2>(root.sortedPairs, index).x >> root.depthBits;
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
        uint previous = rojoRHI::load<uint2>(root.sortedPairs, index - 1).x >> root.depthBits;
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
