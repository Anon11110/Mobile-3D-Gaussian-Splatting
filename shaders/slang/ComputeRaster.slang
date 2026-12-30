// Tile-based compute rasterization: projects the splats and makes one instance per 32x16 super-tile a splat
// touches (packing the 4-bit 16x8 sub-tile overlap mask in pair.y[31:28] and splatIndex in pair.y[27:0]), and
// finds each super-tile's piece of the instances sorted by super-tile and depth. The tile rasterize passes live
// in ComputeRasterTileFp16.slang and ComputeRasterTileFp32.slang so their groupshared arrays are not declared in
// these entries on Metal and so Float16 stays isolated to the FP16 entry.
// The C++ side is src/rojo/compute_raster.cpp, which also sorts the instances between these passes.

import RojoRHI;
import SplatProjection;

static const uint GROUP_SIZE = 256;
static const uint TILE_WIDTH = 32;
static const uint TILE_HEIGHT = 16;
static const uint SUBTILE_WIDTH = 16;
static const uint SUBTILE_HEIGHT = 8;
static const uint SUBTILE_MASK_SHIFT = 28;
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

static const uint PREPROCESS_FLAG_DEPTH_OCCLUSION = 1u << 0;
static const uint PREPROCESS_FLAG_COUNTERS        = 1u << 1;

static const uint STATS_VISIBLE_SPLATS  = 0u;
static const uint STATS_SH_EVAL_SPLATS  = 1u;
static const uint STATS_OCCLUDED_SPLATS = 2u;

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

// Exact 32x16 super-tile coverage of a splat's opacity-adaptive ellipse d^T cov^-1 d <= t, clamped to its tight
// AABB. Small AABBs (<= 16 super-tiles) store both an exact 16-bit super-tile mask and all 16 4-bit 16x8 sub-tile
// masks in uint2; larger AABBs use an exact slab walk along the shorter tile axis.
struct TileBounds
{
    int2 first;
    int2 last;
    uint count;
    uint aabbTiles;
    uint smallMask;
    uint2 smallSubMasks;
    bool walkY;
    float2 screenPos;
    float3 rawFactor;
    float bOverC;
    float bOverA;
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
    rojoRHI::Addr tileMaxDepth;  // float[tileCount]: 32x16 Hi-Z linear max-depth (when PREPROCESS_FLAG_DEPTH_OCCLUSION)
    rojoRHI::Addr stats;         // uint[8]: lightweight GPU counters (when PREPROCESS_FLAG_COUNTERS)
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
    float shLodPixels;           // Adaptive SH degree LOD threshold in pixels; 0 disables (full SH degree)
    float ellipseTightness;      // Mahalanobis threshold multiplier in [0.05, 1.0] (1.0 = reference)
    uint preFlags;               // bit 0: depth occlusion (Hi-Z cull + pack linearDepth), bit 1: GPU counters
    uint pad0;
    uint pad1;
    uint pad2;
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

// Evaluates d^T cov^-1 d = (l11 x + l21 y)^2 + (l22 y)^2 on a horizontal line with precomputed wy = l21*y and vSq = (l22*y)^2.
float evalQuadraticH(float l11, float x, float wy, float vSq)
{
    float u = fma(l11, x, wy);
    return fma(u, u, vSq);
}

// Evaluates d^T cov^-1 d on a vertical line with precomputed ux = l11*x.
float evalQuadraticV(float3 factor, float ux, float y)
{
    float u = fma(factor.y, y, ux);
    float v = factor.z * y;
    return fma(u, u, v * v);
}

// Bitmask of the four 16x8 sub-tiles of super-tile `tile` that lie at least partly inside `viewport`.
// Bit layout: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1). Sub-tile (0,0) is always on-target for valid super-tiles.
uint validSubTileMask(int2 tile, float2 viewport)
{
    bool hasR = float(tile.x * int(TILE_WIDTH) + int(SUBTILE_WIDTH)) < viewport.x;
    bool hasB = float(tile.y * int(TILE_HEIGHT) + int(SUBTILE_HEIGHT)) < viewport.y;
    return 1u | (hasR ? 2u : 0u) | (hasB ? 4u : 0u) | ((hasR && hasB) ? 8u : 0u);
}

// Exact FlashGS 4-edge + center-inside test across all four 16x8 sub-tiles of 32x16 super-tile `tile`, reusing
// the shared interior horizontal (yM) and vertical (xM) split edges. Note -qb/qa = b/c and -qb/qc = b/a.
uint ellipseSubTileMask(int2 tile, float2 screenPos, float3 factor, float bOverC, float bOverA, float t, float2 viewport)
{
    float x0 = float(tile.x * int(TILE_WIDTH)) - screenPos.x;
    float xM = x0 + float(SUBTILE_WIDTH);
    float x1 = x0 + float(TILE_WIDTH);
    float y0 = float(tile.y * int(TILE_HEIGHT)) - screenPos.y;
    float yM = y0 + float(SUBTILE_HEIGHT);
    float y1 = y0 + float(TILE_HEIGHT);

    // Three horizontal lines y = y0, yM, y1 split into left [x0, xM] and right [xM, x1] segments
    float cx0 = bOverC * y0;
    float wy0 = factor.y * y0;
    float v0 = factor.z * y0;
    float v0Sq = v0 * v0;
    float h0L = evalQuadraticH(factor.x, clamp(cx0, x0, xM), wy0, v0Sq);
    float h0R = evalQuadraticH(factor.x, clamp(cx0, xM, x1), wy0, v0Sq);

    float cxM = bOverC * yM;
    float wyM = factor.y * yM;
    float vM = factor.z * yM;
    float vMSq = vM * vM;
    float hML = evalQuadraticH(factor.x, clamp(cxM, x0, xM), wyM, vMSq);
    float hMR = evalQuadraticH(factor.x, clamp(cxM, xM, x1), wyM, vMSq);

    float cx1 = bOverC * y1;
    float wy1 = factor.y * y1;
    float v1 = factor.z * y1;
    float v1Sq = v1 * v1;
    float h1L = evalQuadraticH(factor.x, clamp(cx1, x0, xM), wy1, v1Sq);
    float h1R = evalQuadraticH(factor.x, clamp(cx1, xM, x1), wy1, v1Sq);

    // Three vertical lines x = x0, xM, x1 split into top [y0, yM] and bottom [yM, y1] segments
    float cy0 = bOverA * x0;
    float ux0 = factor.x * x0;
    float v0T = evalQuadraticV(factor, ux0, clamp(cy0, y0, yM));
    float v0B = evalQuadraticV(factor, ux0, clamp(cy0, yM, y1));

    float cyM = bOverA * xM;
    float uxM = factor.x * xM;
    float vMT = evalQuadraticV(factor, uxM, clamp(cyM, y0, yM));
    float vMB = evalQuadraticV(factor, uxM, clamp(cyM, yM, y1));

    float cy1 = bOverA * x1;
    float ux1 = factor.x * x1;
    float v1T = evalQuadraticV(factor, ux1, clamp(cy1, y0, yM));
    float v1B = evalQuadraticV(factor, ux1, clamp(cy1, yM, y1));

    bool inXL = (x0 <= 0.0 && 0.0 <= xM);
    bool inXR = (xM <= 0.0 && 0.0 <= x1);
    bool inYT = (y0 <= 0.0 && 0.0 <= yM);
    bool inYB = (yM <= 0.0 && 0.0 <= y1);

    bool hit0 = (inXL && inYT) || (min(min(h0L, hML), min(v0T, vMT)) <= t);
    bool hit1 = (inXR && inYT) || (min(min(h0R, hMR), min(vMT, v1T)) <= t);
    bool hit2 = (inXL && inYB) || (min(min(hML, h1L), min(v0B, vMB)) <= t);
    bool hit3 = (inXR && inYB) || (min(min(hMR, h1R), min(vMB, v1B)) <= t);

    uint mask = (hit0 ? 1u : 0u) | (hit1 ? 2u : 0u) | (hit2 ? 4u : 0u) | (hit3 ? 8u : 0u);
    return mask & validSubTileMask(tile, viewport);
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
    float slope = bounds.walkY ? bounds.bOverC : bounds.bOverA;
    float uc = slope * rv;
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
    float2 screenUV = bounds.walkY ? bounds.screenPos : bounds.screenPos.yx;
    float2 tileStepUV = bounds.walkY ? float2(TILE_WIDTH, TILE_HEIGHT) : float2(TILE_HEIGHT, TILE_WIDTH);
    float rv0 = float(tileV) * tileStepUV.y - screenUV.y;
    float rv1 = rv0 + tileStepUV.y;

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
    tuFirst = max(uFirst, int(floor((screenUV.x + uLo) / tileStepUV.x)));
    tuLast = min(uLast, int(floor((screenUV.x + uHi) / tileStepUV.x)));
    return tuFirst <= tuLast;
}

// Conservative Hi-Z tile occlusion test against 32x16 tileMaxLinearDepth (0.1% margin > 2x FP16 rounding).
bool isTileOccluded(PreprocessRoot root, uint tileId, float linearDepth)
{
    float tileMaxZ = rojoRHI::load<float>(root.tileMaxDepth, tileId);
    return linearDepth > tileMaxZ * 1.001;
}

TileBounds computeTileBounds(PreprocessRoot root, float2 screenPos, float a, float b, float c, float sqrtDet, float3 rawFactor, float t,
                             float linearDepth, bool useDepth, out bool fullyOccluded)
{
    TileBounds bounds = {};
    fullyOccluded = false;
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

    // Fast path (~60-75% of splats in real 3DGS scenes): the tight ellipse AABB lies entirely within one 16x8
    // sub-tile, so the center is guaranteed inside it and zero edge-quadratic evaluations or divisions are needed.
    int2 subFirst = int2(floor((screenPos - float2(rx, ry)) / float2(SUBTILE_WIDTH, SUBTILE_HEIGHT)));
    int2 subLast = int2(floor((screenPos + float2(rx, ry)) / float2(SUBTILE_WIDTH, SUBTILE_HEIGHT)));
    if (all(subFirst == subLast))
    {
        if (subFirst.x < 0 || subFirst.y < 0 ||
            float(subFirst.x * int(SUBTILE_WIDTH)) >= root.viewport.x ||
            float(subFirst.y * int(SUBTILE_HEIGHT)) >= root.viewport.y)
        {
            return bounds;
        }
        int2 superTile = subFirst >> 1;
        if (useDepth)
        {
            uint tileId = uint(superTile.y) * root.tileCount.x + uint(superTile.x);
            if (isTileOccluded(root, tileId, linearDepth))
            {
                fullyOccluded = true;
                return bounds;
            }
        }
        uint subMask = 1u << (((uint(subFirst.y) & 1u) << 1) | (uint(subFirst.x) & 1u));
        bounds.first = superTile;
        bounds.last = superTile;
        bounds.aabbTiles = 1u;
        bounds.smallMask = 1u;
        bounds.smallSubMasks = uint2(subMask, 0u);
        bounds.count = 1u;
        return bounds;
    }

    bounds.first = max(subFirst >> 1, int2(0, 0));
    bounds.last = min(subLast >> 1, int2(root.tileCount) - 1);
    if (bounds.first.x > bounds.last.x || bounds.first.y > bounds.last.y)
    {
        return bounds;
    }

    uint boxW = uint(bounds.last.x - bounds.first.x + 1);
    uint boxH = uint(bounds.last.y - bounds.first.y + 1);
    bounds.aabbTiles = boxW * boxH;
    bounds.screenPos = screenPos;
    bounds.rawFactor = rawFactor;
    bounds.bOverC = b / c;
    bounds.bOverA = b / a;
    bounds.t = t;

    if (bounds.aabbTiles <= SMALL_SPLAT_TILES)
    {
        uint mask = 0u;
        uint2 subMasks = uint2(0u, 0u);
        uint bit = 0u;
        bool touchedAny = false;
        for (int ty = bounds.first.y; ty <= bounds.last.y; ++ty)
        {
            for (int tx = bounds.first.x; tx <= bounds.last.x; ++tx)
            {
                uint subMask = ellipseSubTileMask(int2(tx, ty), screenPos, rawFactor, bounds.bOverC, bounds.bOverA, t, root.viewport);
                if (subMask != 0u)
                {
                    touchedAny = true;
                    uint tileId = uint(ty) * root.tileCount.x + uint(tx);
                    if (!useDepth || !isTileOccluded(root, tileId, linearDepth))
                    {
                        mask |= (1u << bit);
                        if (bit < 8u)
                        {
                            subMasks.x |= (subMask << (bit * 4u));
                        }
                        else
                        {
                            subMasks.y |= (subMask << ((bit - 8u) * 4u));
                        }
                    }
                }
                ++bit;
            }
        }
        bounds.smallMask = mask;
        bounds.smallSubMasks = subMasks;
        bounds.count = countbits(mask);
        if (useDepth && touchedAny && bounds.count == 0u)
        {
            fullyOccluded = true;
        }
        return bounds;
    }

    // Larger AABBs: walk slabs along the shorter tile axis (reusing each shared edge intersection).
    bounds.walkY = boxH <= boxW;
    int vFirst, vLast, uFirst, uLast;
    float vStep, vOrigin;
    if (bounds.walkY)
    {
        bounds.invSqrtCovVV = 1.0 / sqrtC;
        bounds.widthScale = sqrtDet * bounds.invSqrtCovVV;
        bounds.ruEll = rxEll;
        bounds.vAtRu = (b / sqrtA) * sqrtT;
        vFirst = bounds.first.y;
        vLast = bounds.last.y;
        uFirst = bounds.first.x;
        uLast = bounds.last.x;
        vStep = float(TILE_HEIGHT);
        vOrigin = screenPos.y;
    }
    else
    {
        bounds.invSqrtCovVV = 1.0 / sqrtA;
        bounds.widthScale = sqrtDet * bounds.invSqrtCovVV;
        bounds.ruEll = ryEll;
        bounds.vAtRu = (b / sqrtC) * sqrtT;
        vFirst = bounds.first.x;
        vLast = bounds.last.x;
        uFirst = bounds.first.y;
        uLast = bounds.last.y;
        vStep = float(TILE_WIDTH);
        vOrigin = screenPos.x;
    }

    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * vStep - vOrigin, uPrevLo, uPrevHi);
    uint count = 0u;
    bool touchedAny = false;
    for (int tileV = vFirst; tileV <= vLast; ++tileV)
    {
        int tuFirst, tuLast;
        if (nextSlabRange(bounds, tileV, uFirst, uLast, validPrev, uPrevLo, uPrevHi, tuFirst, tuLast))
        {
            touchedAny = true;
            if (useDepth)
            {
                for (int tileU = tuFirst; tileU <= tuLast; ++tileU)
                {
                    uint tx = uint(bounds.walkY ? tileU : tileV);
                    uint ty = uint(bounds.walkY ? tileV : tileU);
                    uint tileId = ty * root.tileCount.x + tx;
                    if (!isTileOccluded(root, tileId, linearDepth))
                    {
                        ++count;
                    }
                }
            }
            else
            {
                count += uint(tuLast - tuFirst + 1);
            }
        }
    }
    bounds.count = count;
    if (useDepth && touchedAny && count == 0u)
    {
        fullyOccluded = true;
    }
    return bounds;
}

// Evaluates SH up to `effDegree` while indexing the buffer with its true `shDegree` block stride
// and exponent table offset (avoiding out-of-bounds/misaligned reads when downgrading SH3 to SH1/SH2).
float3 computeSHWithLod<let shDegree : int>(PrecomputeRoot root, uint splatIndex, float3 dir, float3 baseColor, uint effDegree)
{
    if (shDegree == 0 || effDegree == 0u)
    {
        return max(baseColor, float3(0.0, 0.0, 0.0));
    }

    float x = dir.x, y = dir.y, z = dir.z;
    float3 result = baseColor;

    uint block = splatIndex >> 5;
    uint lane = splatIndex & 31u;
    uint laneWord = lane >> 2;
    uint laneByte = lane & 3u;

    uint numRows = (shDegree == 1) ? 9u : (shDegree == 2) ? 24u : 45u;
    uint blockWords = (shDegree == 1) ? 80u : (shDegree == 2) ? 200u : 376u;
    uint blockWordBase = block * blockWords;
    uint expWordBase = blockWordBase + numRows * SH_ROW_WORDS;
    uint expUint4Base = expWordBase >> 2;

    uint4 exp0 = rojoRHI::load<uint4>(root.shRest, expUint4Base + 0u);
    float3 s0 = float3(shScale(exp0.x, 0u), shScale(exp0.x, 1u), shScale(exp0.x, 2u));
    float3 s1 = float3(shScale(exp0.x, 3u), shScale(exp0.y, 0u), shScale(exp0.y, 1u));
    float3 s2 = float3(shScale(exp0.y, 2u), shScale(exp0.y, 3u), shScale(exp0.z, 0u));

    result += SH_C1 * (-y * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 0u, s0)
                       + z * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 1u, s1)
                       - x * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 2u, s2));

    if (shDegree >= 2 && effDegree >= 2u)
    {
        uint2 exp1xy = rojoRHI::load<uint2>(root.shRest, (expWordBase >> 1) + 2u);

        float3 s3 = float3(shScale(exp0.z, 1u), shScale(exp0.z, 2u), shScale(exp0.z, 3u));
        float3 s4 = float3(shScale(exp0.w, 0u), shScale(exp0.w, 1u), shScale(exp0.w, 2u));
        float3 s5 = float3(shScale(exp0.w, 3u), shScale(exp1xy.x, 0u), shScale(exp1xy.x, 1u));
        float3 s6 = float3(shScale(exp1xy.x, 2u), shScale(exp1xy.x, 3u), shScale(exp1xy.y, 0u));
        float3 s7 = float3(shScale(exp1xy.y, 1u), shScale(exp1xy.y, 2u), shScale(exp1xy.y, 3u));

        float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;

        result += SH_C2_0 * xy * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 3u, s3) +
                  SH_C2_1 * yz * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 4u, s4) +
                  SH_C2_2 * (2.0 * zz - xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 5u, s5) +
                  SH_C2_3 * xz * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 6u, s6) +
                  SH_C2_4 * (xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 7u, s7);

        if (shDegree >= 3 && effDegree >= 3u)
        {
            uint2 exp1zw = rojoRHI::load<uint2>(root.shRest, (expWordBase >> 1) + 3u);
            uint4 exp2 = rojoRHI::load<uint4>(root.shRest, expUint4Base + 2u);

            float3 s8  = float3(shScale(exp1zw.x, 0u), shScale(exp1zw.x, 1u), shScale(exp1zw.x, 2u));
            float3 s9  = float3(shScale(exp1zw.x, 3u), shScale(exp1zw.y, 0u), shScale(exp1zw.y, 1u));
            float3 s10 = float3(shScale(exp1zw.y, 2u), shScale(exp1zw.y, 3u), shScale(exp2.x, 0u));
            float3 s11 = float3(shScale(exp2.x, 1u), shScale(exp2.x, 2u), shScale(exp2.x, 3u));
            float3 s12 = float3(shScale(exp2.y, 0u), shScale(exp2.y, 1u), shScale(exp2.y, 2u));
            float3 s13 = float3(shScale(exp2.y, 3u), shScale(exp2.z, 0u), shScale(exp2.z, 1u));
            float3 s14 = float3(shScale(exp2.z, 2u), shScale(exp2.z, 3u), shScale(exp2.w, 0u));

            result += SH_C3_0 * y * (3.0 * xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 8u, s8) +
                      SH_C3_1 * xy * z * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 9u, s9) +
                      SH_C3_2 * y * (4.0 * zz - xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 10u, s10) +
                      SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 11u, s11) +
                      SH_C3_4 * x * (4.0 * zz - xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 12u, s12) +
                      SH_C3_5 * z * (xx - yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 13u, s13) +
                      SH_C3_6 * x * (xx - 3.0 * yy) * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 14u, s14);
        }
    }

    return max(result, float3(0.0, 0.0, 0.0));
}

// False when the splat is culled or misses the target, leaving `result` and `bounds` untouched.
bool projectSplat<let shDegree : int>(PreprocessRoot root, uint splatIndex, out Gaussian2D result, out TileBounds bounds,
                                      out float depth, out bool didShEval, out bool fullyOccluded)
{
    result = {};
    bounds = {};
    depth = 0.0;
    didShEval = false;
    fullyOccluded = false;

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
    float halfSpan = sqrt(discriminant);
    float lambda2 = mid - halfSpan;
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

    // Opacity-adaptive Mahalanobis threshold: skip pixels where alpha = opacity * exp(-0.5 * t) < alphaFloor, capped at 8.0.
    float alphaFloor = max(root.alphaCullThreshold, 1.0 / 255.0);
    float tBase = min(8.0, 2.0 * log(max(opacity / alphaFloor, 1.0)));
    float tightness = clamp(root.ellipseTightness, 0.05, 1.0);
    float t = tBase * tightness * root.splatScale * root.splatScale;
    if (!(t > 0.0))
    {
        return false;
    }

    bool useDepth = (root.preFlags & PREPROCESS_FLAG_DEPTH_OCCLUSION) != 0u;
    bounds = computeTileBounds(root, screenPos, a, b, c, sqrtDet, rawFactor, t, linearDepth, useDepth, fullyOccluded);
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

    // Load DC color and evaluate SH only for splats that overlap at least one unoccluded tile
    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float3 baseRgb = float3(unpackHalf2x16ToFloat(colorPacked.x), halfLo(colorPacked.y));
    float log2Opacity = log2(opacity);
    float3 color;
    if (shDegree == 0)
    {
        color = max(baseRgb, float3(0.0, 0.0, 0.0));
    }
    else if (root.shLodPixels > 0.0)
    {
        float lambda1 = max(mid + halfSpan, 1e-8);
        float rPix = min(sqrt(t * lambda1), root.maxSplatRadius);
        if (rPix < 0.5 * root.shLodPixels)
        {
            color = max(baseRgb, float3(0.0, 0.0, 0.0));
        }
        else
        {
            uint effDegree = (rPix < root.shLodPixels) ? 1u : (rPix < 2.0 * root.shLodPixels) ? min(uint(shDegree), 2u) : uint(shDegree);
            float3 viewDir = normalize(root.cameraPos.xyz - center);
            color = computeSHWithLod<shDegree>(settings, splatIndex, viewDir, baseRgb, effDegree);
            didShEval = true;
        }
    }
    else
    {
        float3 viewDir = normalize(root.cameraPos.xyz - center);
        color = computeSH<shDegree>(settings, splatIndex, viewDir, baseRgb);
        didShEval = true;
    }

    result.screenPos = screenPos;
    result.factorXY = packHalf2x16(factor.xy);
    result.factorZOpacity = packHalf2x16(float2(factor.z, log2Opacity));
    result.colorRG = packHalf2x16(color.rg);
    float colorBA_y = useDepth ? min(linearDepth, MAX_HALF) : -1.0;
    result.colorBA = packHalf2x16(float2(color.b, colorBA_y));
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
            uint subMask = (bit < 8u ? (bounds.smallSubMasks.x >> (bit * 4u)) : (bounds.smallSubMasks.y >> ((bit - 8u) * 4u))) & 0xFu;
            uint tileId = ty * root.tileCount.x + tx;
            uint packedKey = (tileId << root.depthBits) | depthKey;
            uint packedVal = (subMask << SUBTILE_MASK_SHIFT) | splatIndex;
            rojoRHI::store<uint2>(root.pairs, instance, uint2(packedKey, packedVal));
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

    float vStep = bounds.walkY ? float(TILE_HEIGHT) : float(TILE_WIDTH);
    float vOrigin = bounds.walkY ? bounds.screenPos.y : bounds.screenPos.x;
    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * vStep - vOrigin, uPrevLo, uPrevHi);

    bool useDepth = (root.preFlags & PREPROCESS_FLAG_DEPTH_OCCLUSION) != 0u;
    for (int tileV = vFirst; tileV <= vLast && totalRemaining > 0u; ++tileV)
    {
        int tuFirst, tuLast;
        if (!nextSlabRange(bounds, tileV, uFirst, uLast, validPrev, uPrevLo, uPrevHi, tuFirst, tuLast))
        {
            continue;
        }
        for (int tileU = tuFirst; tileU <= tuLast && totalRemaining > 0u; ++tileU)
        {
            uint tx = uint(bounds.walkY ? tileU : tileV);
            uint ty = uint(bounds.walkY ? tileV : tileU);
            uint tileId = ty * root.tileCount.x + tx;
            if (useDepth && isTileOccluded(root, tileId, depth))
            {
                continue;
            }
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
                int2 superTile = int2(int(tx), int(ty));
                uint subMask = ellipseSubTileMask(superTile, bounds.screenPos, bounds.rawFactor, bounds.bOverC, bounds.bOverA, bounds.t, root.viewport);
                if (subMask == 0u)
                {
                    // Grazing FP edge vs nextSlabRange or off-screen edge sub-tile: mark valid on-screen sub-tiles
                    // conservatively so emitted instances match bounds.count with zero uninitialized holes.
                    subMask = validSubTileMask(superTile, root.viewport);
                }
                uint packedKey = (tileId << root.depthBits) | depthKey;
                uint packedVal = (subMask << SUBTILE_MASK_SHIFT) | splatIndex;
                rojoRHI::store<uint2>(root.pairs, instance, uint2(packedKey, packedVal));
            }
            ++instance;
            --remainingInChunk;
            --totalRemaining;
        }
    }
}

groupshared uint sSmallCount;    // Instances of the group's small splats
groupshared uint sSmallFirst;    // The first of them, or NOT_RESERVED
groupshared uint sVisibleCount;  // Visible splats in this workgroup
groupshared uint sShEvalCount;   // Visible splats that evaluated SH >= 1 in this workgroup
groupshared uint sOccludedCount; // Splats fully culled by Hi-Z depth in this workgroup

// So that fewer atomics meet on the counter, small splats reserve once per thread group: each takes its place among
// them with a groupshared atomic, and the first thread reserves their sum.
void preprocess<let shDegree : int>(uint splatIndex, uint threadIndex)
{
    PreprocessRoot root = rojoRHI::root<PreprocessRoot>();
    bool countersEnabled = (root.preFlags & PREPROCESS_FLAG_COUNTERS) != 0u;

    // Cleared before any thread adds to it
    if (threadIndex == 0)
    {
        sSmallCount = 0;
        sVisibleCount = 0;
        sShEvalCount = 0;
        sOccludedCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    TileBounds bounds = {};
    float depth = 0.0;
    bool didShEval = false;
    bool fullyOccluded = false;
    bool visible = false;
    if (splatIndex < root.splatCount)
    {
        Gaussian2D gaussian;
        if (projectSplat<shDegree>(root, splatIndex, gaussian, bounds, depth, didShEval, fullyOccluded))
        {
            rojoRHI::store<Gaussian2D>(root.gaussians, splatIndex, gaussian);
            visible = true;
        }
    }

    uint offset = 0;
    if (bounds.count > 0 && bounds.count <= SMALL_SPLAT_TILES)
    {
        InterlockedAdd(sSmallCount, bounds.count, offset);
    }
    if (countersEnabled)
    {
#if defined(ROJORHI_TARGET_METAL)
        // Wave-reduce before TGSM atomicAdd: 8 wave atomics instead of 256-way contended thread atomics!
        uint visWave = WaveActiveSum(visible ? 1u : 0u);
        uint shWave = WaveActiveSum((visible && didShEval) ? 1u : 0u);
        uint occWave = WaveActiveSum((!visible && fullyOccluded) ? 1u : 0u);
        if (WaveIsFirstLane())
        {
            if (visWave > 0u) InterlockedAdd(sVisibleCount, visWave);
            if (shWave > 0u) InterlockedAdd(sShEvalCount, shWave);
            if (occWave > 0u) InterlockedAdd(sOccludedCount, occWave);
        }
#else
        if (visible)
        {
            InterlockedAdd(sVisibleCount, 1u);
            if (didShEval)
            {
                InterlockedAdd(sShEvalCount, 1u);
            }
        }
        else if (fullyOccluded)
        {
            InterlockedAdd(sOccludedCount, 1u);
        }
#endif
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
        if (countersEnabled)
        {
            if (sVisibleCount > 0u)
            {
                rojoRHI::atomicAdd(root.stats, STATS_VISIBLE_SPLATS, sVisibleCount);
            }
            if (sShEvalCount > 0u)
            {
                rojoRHI::atomicAdd(root.stats, STATS_SH_EVAL_SPLATS, sShEvalCount);
            }
            if (sOccludedCount > 0u)
            {
                rojoRHI::atomicAdd(root.stats, STATS_OCCLUDED_SPLATS, sOccludedCount);
            }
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
    rojoRHI::Addr sortedPairs;  // uint2((tile << depthBits) | quantizedDepth, (subMask << 28) | splatIndex) sorted ascending
    rojoRHI::Addr sortedSplats; // Compact 4-byte uint32((subMask << 28) | splatIndex) aliasing scratch pairs
    rojoRHI::Addr count;
    rojoRHI::Addr ranges;       // int2(first, end) per tile, filled with -1 before
    uint tileCount;
    uint depthBits;
    uint pad0;
    uint pad1;
};

// Where the tile changes, one range ends and the next begins; simultaneously compacts sortedPairs.y to 4 B/instance.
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

    uint2 pair = rojoRHI::load<uint2>(root.sortedPairs, index);
    rojoRHI::store<uint>(root.sortedSplats, index, pair.y);

    uint tile = pair.x >> root.depthBits;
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
