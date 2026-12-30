// Differentiable 3DGS preprocessing, exact 16x8 ellipse-vs-tile binning, and range building for msplat-train.
// Owned by Track 1 (train-kernels-author).

import RojoRHI;
import SplatProjection;
import TrainTypes;

static const uint RESERVE_SIZE      = 4096u;
static const uint SMALL_SPLAT_TILES = RESERVE_SIZE / TRAIN_GROUP_SIZE; // 16 tiles
static const uint NOT_RESERVED      = 0xFFFFFFFFu;

struct TrainTileBounds
{
    int2   first;
    int2   last;
    uint   count;
    uint   aabbTiles;
    uint   smallMask;
    bool   walkY;
    float2 screenPos;
    float3 rawFactor;
    float  bOverC;
    float  bOverA;
    float  widthScale;
    float  invSqrtCovVV;
    float  t;
    float  ruEll;
    float  vAtRu;
};

float evalQuadraticH(float l11, float x, float wy, float vSq)
{
    float u = fma(l11, x, wy);
    return fma(u, u, vSq);
}

float evalQuadraticV(float3 factor, float ux, float y)
{
    float u = fma(factor.y, y, ux);
    float v = factor.z * y;
    return fma(u, u, v * v);
}

// Exact 4-edge + center-inside intersection test between ellipse d^T Q d <= t and 16x8 tile `tile`.
bool ellipseHitsTile(int2 tile, float2 screenPos, float3 factor, float bOverC, float bOverA, float t)
{
    float x0 = float(tile.x * int(TRAIN_TILE_WIDTH)) - screenPos.x;
    float x1 = x0 + float(TRAIN_TILE_WIDTH);
    float y0 = float(tile.y * int(TRAIN_TILE_HEIGHT)) - screenPos.y;
    float y1 = y0 + float(TRAIN_TILE_HEIGHT);

    if (x0 <= 0.0 && 0.0 <= x1 && y0 <= 0.0 && 0.0 <= y1)
    {
        return true;
    }

    // Horizontal edges y = y0 and y = y1
    float h0 = evalQuadraticH(factor.x, clamp(bOverC * y0, x0, x1), factor.y * y0, (factor.z * y0) * (factor.z * y0));
    float h1 = evalQuadraticH(factor.x, clamp(bOverC * y1, x0, x1), factor.y * y1, (factor.z * y1) * (factor.z * y1));
    // Vertical edges x = x0 and x = x1
    float v0 = evalQuadraticV(factor, factor.x * x0, clamp(bOverA * x0, y0, y1));
    float v1 = evalQuadraticV(factor, factor.x * x1, clamp(bOverA * x1, y0, y1));

    return min(min(h0, h1), min(v0, v1)) <= t;
}

bool evalEllipseLine(TrainTileBounds bounds, float rv, out float uLo, out float uHi)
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

bool nextSlabRange(TrainTileBounds bounds, int tileV, int uFirst, int uLast,
                   inout bool validPrev, inout float uPrevLo, inout float uPrevHi,
                   out int tuFirst, out int tuLast)
{
    float2 screenUV = bounds.walkY ? bounds.screenPos : bounds.screenPos.yx;
    float2 tileStepUV = bounds.walkY ? float2(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT) : float2(TRAIN_TILE_HEIGHT, TRAIN_TILE_WIDTH);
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

TrainTileBounds computeTrainTileBounds(TrainPreprocessRoot root, float2 screenPos,
                                       float a, float b, float c, float sqrtDet, float3 rawFactor, float t)
{
    TrainTileBounds bounds = {};
    float sqrtT = sqrt(t);
    float sqrtA = sqrt(a);
    float sqrtC = sqrt(c);
    float rxEll = sqrtT * sqrtA;
    float ryEll = sqrtT * sqrtC;
    float rx = min(rxEll, root.maxSplatRadius);
    float ry = min(ryEll, root.maxSplatRadius);
    if (!trainIsFinite(rx) || !trainIsFinite(ry))
    {
        return bounds;
    }

    int2 tileFirst = int2(floor((screenPos - float2(rx, ry)) / float2(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT)));
    int2 tileLast  = int2(floor((screenPos + float2(rx, ry)) / float2(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT)));

    // Fast path: entire ellipse AABB fits inside one 16x8 tile
    if (all(tileFirst == tileLast))
    {
        if (tileFirst.x < 0 || tileFirst.y < 0 ||
            tileFirst.x >= int(root.tileCount.x) || tileFirst.y >= int(root.tileCount.y))
        {
            return bounds;
        }
        bounds.first = tileFirst;
        bounds.last = tileFirst;
        bounds.aabbTiles = 1u;
        bounds.smallMask = 1u;
        bounds.count = 1u;
        return bounds;
    }

    bounds.first = max(tileFirst, int2(0, 0));
    bounds.last  = min(tileLast, int2(root.tileCount) - 1);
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
        uint bit = 0u;
        for (int ty = bounds.first.y; ty <= bounds.last.y; ++ty)
        {
            for (int tx = bounds.first.x; tx <= bounds.last.x; ++tx)
            {
                if (ellipseHitsTile(int2(tx, ty), screenPos, rawFactor, bounds.bOverC, bounds.bOverA, t))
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

    // Large splats: walk slabs along shorter tile axis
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
        vLast  = bounds.last.y;
        uFirst = bounds.first.x;
        uLast  = bounds.last.x;
        vStep  = float(TRAIN_TILE_HEIGHT);
        vOrigin = screenPos.y;
    }
    else
    {
        bounds.invSqrtCovVV = 1.0 / sqrtA;
        bounds.widthScale = sqrtDet * bounds.invSqrtCovVV;
        bounds.ruEll = ryEll;
        bounds.vAtRu = (b / sqrtC) * sqrtT;
        vFirst = bounds.first.x;
        vLast  = bounds.last.x;
        uFirst = bounds.first.y;
        uLast  = bounds.last.y;
        vStep  = float(TRAIN_TILE_WIDTH);
        vOrigin = screenPos.x;
    }

    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * vStep - vOrigin, uPrevLo, uPrevHi);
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

float3 loadTrainShRestCoeff(rojoRHI::Addr shRest, uint splatBase, uint coeff)
{
    uint idx = splatBase + coeff * 3u;
    return float3(
        rojoRHI::load<float>(shRest, idx + 0u),
        rojoRHI::load<float>(shRest, idx + 1u),
        rojoRHI::load<float>(shRest, idx + 2u)
    );
}

// Evaluates SH degree 0..activeShDegree matching SplatProjection.slang exactly (dir = normalize(cameraPos - pos)).
// Returns unclamped RGB so caller records exact per-channel ReLU clamp bits before max(rgb, 0).
float3 evaluateTrainSH(TrainPreprocessRoot root, uint splatIndex, float3 shDC, float3 dir)
{
    float3 result = TRAIN_SH_C0 * shDC + float3(0.5, 0.5, 0.5);
    if (root.activeShDegree == 0u)
    {
        return result;
    }

    uint base = splatIndex * TRAIN_SH_REST_STRIDE;
    float x = dir.x, y = dir.y, z = dir.z;

    // Degree 1 (coeffs 0..2)
    result += SH_C1 * (
        -y * loadTrainShRestCoeff(root.shRest, base, 0u)
        + z * loadTrainShRestCoeff(root.shRest, base, 1u)
        - x * loadTrainShRestCoeff(root.shRest, base, 2u)
    );

    if (root.activeShDegree >= 2u)
    {
        float xx = x * x, yy = y * y, zz = z * z;
        float xy = x * y, yz = y * z, xz = x * z;
        result +=
            (SH_C2_0 * xy) * loadTrainShRestCoeff(root.shRest, base, 3u) +
            (SH_C2_1 * yz) * loadTrainShRestCoeff(root.shRest, base, 4u) +
            (SH_C2_2 * (2.0 * zz - xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 5u) +
            (SH_C2_3 * xz) * loadTrainShRestCoeff(root.shRest, base, 6u) +
            (SH_C2_4 * (xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 7u);

        if (root.activeShDegree >= 3u)
        {
            result +=
                (SH_C3_0 * y * (3.0 * xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 8u) +
                (SH_C3_1 * xy * z) * loadTrainShRestCoeff(root.shRest, base, 9u) +
                (SH_C3_2 * y * (4.0 * zz - xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 10u) +
                (SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) * loadTrainShRestCoeff(root.shRest, base, 11u) +
                (SH_C3_4 * x * (4.0 * zz - xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 12u) +
                (SH_C3_5 * z * (xx - yy)) * loadTrainShRestCoeff(root.shRest, base, 13u) +
                (SH_C3_6 * x * (xx - 3.0 * yy)) * loadTrainShRestCoeff(root.shRest, base, 14u);
        }
    }

    return result;
}

bool projectTrainSplat(TrainPreprocessRoot root, uint splatIndex,
                       out TrainGaussian2D result, out TrainTileBounds bounds, out float depth)
{
    result = {};
    bounds = {};
    depth = 0.0;

    float4 posOp = rojoRHI::load<float4>(root.posOpacity, splatIndex);
    float3 pos = posOp.xyz;
    float opacityLogit = posOp.w;
    if (!trainIsFinite(pos.x) || !trainIsFinite(pos.y) || !trainIsFinite(pos.z) || !trainIsFinite(opacityLogit))
    {
        return false;
    }

    float baseOpacity = trainSigmoid(opacityLogit);
    if (!(baseOpacity >= root.alphaCullThreshold))
    {
        return false;
    }

    float4x4 view = matrixFromColumns(root.view0, root.view1, root.view2, root.view3);
    float4 viewPos4 = mul(view, float4(pos, 1.0));
    float3 viewPos = viewPos4.xyz;
    float linearDepth = -viewPos.z;
    if (!(linearDepth >= 0.1))
    {
        return false;
    }

    float4x4 projection = matrixFromColumns(root.projection0, root.projection1, root.projection2, root.projection3);
    float4 clipPos = mul(projection, viewPos4);
    if (!trainIsFinite(clipPos.w) || abs(clipPos.w) < 1e-8)
    {
        return false;
    }
    float2 ndcPos = clipPos.xy / clipPos.w;
    if (!(all(ndcPos >= float2(-1.5, -1.5)) && all(ndcPos <= float2(1.5, 1.5))))
    {
        return false;
    }

    float4 logScaleRaw = rojoRHI::load<float4>(root.logScale, splatIndex);
    float4 quatRaw = rojoRHI::load<float4>(root.quat, splatIndex);
    if (!trainIsFinite(logScaleRaw.x) || !trainIsFinite(logScaleRaw.y) || !trainIsFinite(logScaleRaw.z) ||
        !trainIsFinite(quatRaw.x) || !trainIsFinite(quatRaw.y) || !trainIsFinite(quatRaw.z) || !trainIsFinite(quatRaw.w))
    {
        return false;
    }

    float qNormSq = dot(quatRaw, quatRaw);
    if (!(qNormSq > 1e-20))
    {
        return false;
    }
    float4 q = quatRaw * rsqrt(qNormSq);
    float3 lsClamped = clamp(logScaleRaw.xyz, float3(root.minLogScale), float3(root.maxLogScale));
    float3 scale = exp(lsClamped);

    // Pixel Y-down factored 2x3 projection: K = J_pix * W * R * diag(scale), Sigma_raw = K * K^T.
    float rz = 1.0 / viewPos.z;
    float2 lim = 1.3 * 0.5 * root.viewport / max(abs(root.focal), float2(1e-6, 1e-6));
    float tx = clamp(viewPos.x * rz, -lim.x, lim.x);
    float ty = clamp(viewPos.y * rz, -lim.y, lim.y);

    float3 jw0 = (-root.focal.x * rz) * (view[0].xyz - tx * view[2].xyz);
    float3 jw1 = (+root.focal.y * rz) * (view[1].xyz - ty * view[2].xyz);
    float3x3 R = quatToMatrix(q);
    float3 k0 = mul(jw0, R) * scale;
    float3 k1 = mul(jw1, R) * scale;

    float aRaw = dot(k0, k0);
    float bRaw = dot(k0, k1);
    float cRaw = dot(k1, k1);

    float a = aRaw;
    float b = bRaw;
    float c = cRaw;
    float alphaScale = 1.0;
    if (root.enableSplatFilter != 0u)
    {
        a += TRAIN_EWA_EPS;
        c += TRAIN_EWA_EPS;
        float detOrig = max(aRaw * cRaw - bRaw * bRaw, 0.0);
        float detBlur = max(a * c - b * b, 1e-20);
        alphaScale = clamp(sqrt(detOrig / detBlur), 0.0, 1.0);
    }

    float effOpacity = baseOpacity * alphaScale;
    if (!(effOpacity >= root.alphaCullThreshold))
    {
        return false;
    }

    float2 screenPos = (ndcPos * float2(0.5, -0.5) + 0.5) * root.viewport;
    float det = a * c - b * b;
    if (det <= 1e-6)
    {
        a += 1e-6;
        c += 1e-6;
        det = a * c - b * b;
    }
    if (!(det > 0.0) || !trainIsFinite(det))
    {
        return false;
    }

    float sqrtDet = sqrt(det);
    float sqrtC = sqrt(c);
    float3 rawFactor = float3(sqrtC / sqrtDet, -b / (sqrtC * sqrtDet), 1.0 / sqrtC);

    float mid = 0.5 * (a + c);
    float discriminant = max(0.0, mid * mid - det);
    float lambda2 = mid - sqrt(discriminant);
    if (!(lambda2 > 0.0))
    {
        return false;
    }

    if (!trainIsFinite(effOpacity) || !trainIsFinite(linearDepth) ||
        !trainIsFinite(screenPos.x) || !trainIsFinite(screenPos.y) ||
        !trainIsFinite(rawFactor.x) || !trainIsFinite(rawFactor.y) || !trainIsFinite(rawFactor.z))
    {
        return false;
    }

    // Exact opacity-adaptive Mahalanobis threshold matching TRAIN_MIN_ALPHA = 1/255 (up to 2*ln(255) ~ 11.08),
    // so tile culling never clips pixels where alpha = effOpacity * exp(-0.5 * d^T Q d) >= 1/255.
    float t = 2.0 * log(max(effOpacity * 255.0, 1.0));
    if (!(t > 0.0))
    {
        return false;
    }

    bounds = computeTrainTileBounds(root, screenPos, a, b, c, sqrtDet, rawFactor, t);
    if (bounds.count == 0u)
    {
        return false;
    }

    float3 factor = rawFactor * TRAIN_SQRT_HALF_LOG2_E;

    float4 shDC = rojoRHI::load<float4>(root.shDC, splatIndex);
    float3 diff = root.cameraPos.xyz - pos;
    float invDirLen = rsqrt(max(dot(diff, diff), 1e-24));
    float3 viewDir = diff * invDirLen;
    float3 rgbRaw = evaluateTrainSH(root, splatIndex, shDC.xyz, viewDir);

    uint flags = TRAIN_FLAG_VISIBLE;
    if (rgbRaw.x > 0.0) flags |= TRAIN_FLAG_POS_R;
    if (rgbRaw.y > 0.0) flags |= TRAIN_FLAG_POS_G;
    if (rgbRaw.z > 0.0) flags |= TRAIN_FLAG_POS_B;
    float3 rgb = max(rgbRaw, float3(0.0, 0.0, 0.0));

    result.screenPos  = screenPos;
    result.s          = factor.x;
    result.w          = factor.y;
    result.t          = factor.z;
    result.opacity    = effOpacity;
    result.alphaScale = alphaScale;
    result.flags      = flags;
    result.colorDepth = float4(rgb, linearDepth);
    depth = linearDepth;
    return true;
}

uint reserveInstances(TrainPreprocessRoot root, uint count)
{
    if (rojoRHI::atomicAdd(root.counter, 0u, 0u) >= TRAIN_INSTANCE_LIMIT)
    {
        return NOT_RESERVED;
    }
    return rojoRHI::atomicAdd(root.counter, 0u, count);
}

uint quantizeDepth(float depth, uint depthBits, float depthScale)
{
    uint quantBits = min(depthBits, 24u);
    uint maxKey = (1u << quantBits) - 1u;
    float q = depth / (depth + depthScale);
    return min(uint(round(q * float(maxKey))), maxKey);
}

void reserveOverflow(TrainPreprocessRoot root, uint remaining)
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

void emitTrainInstances(TrainPreprocessRoot root, uint splatIndex, float depth,
                        TrainTileBounds bounds, uint smallFirst)
{
    if (bounds.count == 0u)
    {
        return;
    }

    uint depthKey = quantizeDepth(depth, root.depthBits, root.depthScale);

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
    int vLast  = bounds.walkY ? bounds.last.y : bounds.last.x;
    int uFirst = bounds.walkY ? bounds.first.x : bounds.first.y;
    int uLast  = bounds.walkY ? bounds.last.x : bounds.last.y;

    float vStep   = bounds.walkY ? float(TRAIN_TILE_HEIGHT) : float(TRAIN_TILE_WIDTH);
    float vOrigin = bounds.walkY ? bounds.screenPos.y : bounds.screenPos.x;
    float uPrevLo, uPrevHi;
    bool validPrev = evalEllipseLine(bounds, float(vFirst) * vStep - vOrigin, uPrevLo, uPrevHi);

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

groupshared uint sSmallCount;
groupshared uint sSmallFirst;

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainPreprocess(uint3 dispatchThreadId : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    TrainPreprocessRoot root = rojoRHI::root<TrainPreprocessRoot>();
    uint splatIndex = dispatchThreadId.x;

    if (threadIndex == 0u)
    {
        sSmallCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    TrainTileBounds bounds = {};
    float depth = 0.0;
    if (splatIndex < root.splatCount)
    {
        TrainGaussian2D gaussian;
        if (projectTrainSplat(root, splatIndex, gaussian, bounds, depth))
        {
            rojoRHI::store<TrainGaussian2D>(root.gaussians, splatIndex, gaussian);
        }
        else
        {
            TrainGaussian2D emptyG = {};
            rojoRHI::store<TrainGaussian2D>(root.gaussians, splatIndex, emptyG);
        }
    }

    uint offset = 0u;
    if (bounds.count > 0u && bounds.count <= SMALL_SPLAT_TILES)
    {
        InterlockedAdd(sSmallCount, bounds.count, offset);
    }
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex == 0u)
    {
        sSmallFirst = NOT_RESERVED;
        if (sSmallCount > 0u)
        {
            sSmallFirst = reserveInstances(root, sSmallCount);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint smallFirst = sSmallFirst;
    if (smallFirst != NOT_RESERVED)
    {
        smallFirst += offset;
    }
    emitTrainInstances(root, splatIndex, depth, bounds, smallFirst);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void trainWriteInstanceArgs()
{
    TrainInstanceArgsRoot root = rojoRHI::root<TrainInstanceArgsRoot>();
    uint total = min(rojoRHI::load<uint>(root.counter, 0u), root.capacity);
    rojoRHI::store<uint>(root.count, 0u, total);
    uint groups = total > 0u ? (total + TRAIN_GROUP_SIZE - 1u) / TRAIN_GROUP_SIZE : 0u;
    rojoRHI::store<uint4>(root.groups, 0u, uint4(groups, 1u, 1u, 0u));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainIdentifyRanges(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainRangesRoot root = rojoRHI::root<TrainRangesRoot>();
    uint index = dispatchThreadId.x;
    uint count = rojoRHI::load<uint>(root.count, 0u);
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
    if (index == 0u)
    {
        rojoRHI::store<int>(root.ranges, tile * 2u, 0);
    }
    else
    {
        uint previous = rojoRHI::load<uint2>(root.sortedPairs, index - 1u).x >> root.depthBits;
        if (tile != previous)
        {
            rojoRHI::store<int>(root.ranges, tile * 2u, int(index));
            if (previous < root.tileCount)
            {
                rojoRHI::store<int>(root.ranges, previous * 2u + 1u, int(index));
            }
        }
    }
    if (index == count - 1u)
    {
        rojoRHI::store<int>(root.ranges, tile * 2u + 1u, int(index + 1u));
    }
}
