// Differentiable 3DGS preprocessing, exact 32x16 super-tile + 4-bit 16x8 sub-tile ellipse binning,
// dynamic 2/3/4-pass radix key packing, and tile range building for msplat-train (full FP32, zero Float16).

import RojoRHI;
import SplatProjection;
import TrainTypes;

static const uint RESERVE_SIZE      = 4096u;
static const uint SMALL_SPLAT_TILES = RESERVE_SIZE / TRAIN_GROUP_SIZE; // 16 super-tiles
static const uint NOT_RESERVED      = 0xFFFFFFFFu;

struct TrainTileBounds
{
    int2   first;
    int2   last;
    uint   count;
    uint   aabbTiles;
    uint   smallMask;
    uint2  smallSubMasks;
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

// Matches DepthBits(tileCount) in src/rojo/train/train_forward.cpp for 2/3/4-pass RadixSorter:
//   tileCount <= 64    -> 10 depth bits (16-bit key, 2 passes)
//   tileCount <= 4096  -> 12 depth bits (24-bit key, 3 passes)
//   tileCount <= 65536 -> 16 depth bits (32-bit key, 4 passes)
uint trainDepthBits(uint tileCount)
{
    if (tileCount <= 64u)
    {
        return 10u;
    }
    if (tileCount <= 4096u)
    {
        return 12u;
    }
    if (tileCount <= 65536u)
    {
        return 16u;
    }
    uint tileBits = firstbithigh(tileCount - 1u) + 1u;
    return 32u - tileBits;
}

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

// Bitmask of the four 16x8 sub-tiles of super-tile `tile` that lie at least partly inside `viewport`.
// Bit layout: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1). Sub-tile (0,0) is always on-target for valid super-tiles.
uint validSubTileMask(int2 tile, float2 viewport)
{
    bool hasR = float(tile.x * int(TRAIN_SUPERTILE_WIDTH) + int(TRAIN_SUBTILE_WIDTH)) < viewport.x;
    bool hasB = float(tile.y * int(TRAIN_SUPERTILE_HEIGHT) + int(TRAIN_SUBTILE_HEIGHT)) < viewport.y;
    return 1u | (hasR ? 2u : 0u) | (hasB ? 4u : 0u) | ((hasR && hasB) ? 8u : 0u);
}

// Exact FlashGS 4-edge + center-inside intersection test across all four 16x8 sub-tiles of 32x16 super-tile `tile`,
// reusing the shared interior horizontal (yM) and vertical (xM) split edges.
uint ellipseSubTileMask(int2 tile, float2 screenPos, float3 factor, float bOverC, float bOverA, float t, float2 viewport)
{
    float x0 = float(tile.x * int(TRAIN_SUPERTILE_WIDTH)) - screenPos.x;
    float xM = x0 + float(TRAIN_SUBTILE_WIDTH);
    float x1 = x0 + float(TRAIN_SUPERTILE_WIDTH);
    float y0 = float(tile.y * int(TRAIN_SUPERTILE_HEIGHT)) - screenPos.y;
    float yM = y0 + float(TRAIN_SUBTILE_HEIGHT);
    float y1 = y0 + float(TRAIN_SUPERTILE_HEIGHT);

    // Three horizontal lines y = y0, yM, y1 split into left [x0, xM] and right [xM, x1] segments.
    float cx0  = bOverC * y0;
    float wy0  = factor.y * y0;
    float v0   = factor.z * y0;
    float v0Sq = v0 * v0;
    float h0L  = evalQuadraticH(factor.x, clamp(cx0, x0, xM), wy0, v0Sq);
    float h0R  = evalQuadraticH(factor.x, clamp(cx0, xM, x1), wy0, v0Sq);

    float cxM  = bOverC * yM;
    float wyM  = factor.y * yM;
    float vM   = factor.z * yM;
    float vMSq = vM * vM;
    float hML  = evalQuadraticH(factor.x, clamp(cxM, x0, xM), wyM, vMSq);
    float hMR  = evalQuadraticH(factor.x, clamp(cxM, xM, x1), wyM, vMSq);

    float cx1  = bOverC * y1;
    float wy1  = factor.y * y1;
    float v1   = factor.z * y1;
    float v1Sq = v1 * v1;
    float h1L  = evalQuadraticH(factor.x, clamp(cx1, x0, xM), wy1, v1Sq);
    float h1R  = evalQuadraticH(factor.x, clamp(cx1, xM, x1), wy1, v1Sq);

    // Three vertical lines x = x0, xM, x1 split into top [y0, yM] and bottom [yM, y1] segments.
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
    float2 tileStepUV = bounds.walkY ? float2(TRAIN_SUPERTILE_WIDTH, TRAIN_SUPERTILE_HEIGHT)
                                     : float2(TRAIN_SUPERTILE_HEIGHT, TRAIN_SUPERTILE_WIDTH);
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

    // Fast path (~60-75% of splats): entire tight ellipse AABB lies within one 16x8 sub-tile.
    int2 subFirst = int2(floor((screenPos - float2(rx, ry)) / float2(TRAIN_SUBTILE_WIDTH, TRAIN_SUBTILE_HEIGHT)));
    int2 subLast  = int2(floor((screenPos + float2(rx, ry)) / float2(TRAIN_SUBTILE_WIDTH, TRAIN_SUBTILE_HEIGHT)));
    if (all(subFirst == subLast))
    {
        if (subFirst.x < 0 || subFirst.y < 0 ||
            float(subFirst.x * int(TRAIN_SUBTILE_WIDTH)) >= root.viewport.x ||
            float(subFirst.y * int(TRAIN_SUBTILE_HEIGHT)) >= root.viewport.y)
        {
            return bounds;
        }
        int2 superTile = subFirst >> 1;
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
    bounds.last  = min(subLast >> 1, int2(root.tileCount) - 1);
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
        for (int ty = bounds.first.y; ty <= bounds.last.y; ++ty)
        {
            for (int tx = bounds.first.x; tx <= bounds.last.x; ++tx)
            {
                uint subMask = ellipseSubTileMask(int2(tx, ty), screenPos, rawFactor,
                                                  bounds.bOverC, bounds.bOverA, t, root.viewport);
                if (subMask != 0u)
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
                ++bit;
            }
        }
        bounds.smallMask = mask;
        bounds.smallSubMasks = subMasks;
        bounds.count = countbits(mask);
        return bounds;
    }

    // Large splats: walk slabs along shorter super-tile axis.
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
        vStep  = float(TRAIN_SUPERTILE_HEIGHT);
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
        vStep  = float(TRAIN_SUPERTILE_WIDTH);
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

// Vectorized 16-byte float4 SH evaluation (3 / 6 / 12 float4 loads for SH degrees 1 / 2 / 3)
// matching SplatProjection.slang exactly (dir = normalize(cameraPos - pos)).
// Returns unclamped RGB so caller records exact per-channel ReLU clamp bits before max(rgb, 0).
float3 evaluateTrainSH(TrainPreprocessRoot root, uint splatIndex, float3 shDC, float3 dir)
{
    float3 result = TRAIN_SH_C0 * shDC + float3(0.5, 0.5, 0.5);
    if (root.activeShDegree == 0u)
    {
        return result;
    }

    // TRAIN_SH_REST_STRIDE = 48 floats = 12 x float4 (192 B, 16-byte aligned).
    uint base4 = splatIndex * 12u;
    float x = dir.x, y = dir.y, z = dir.z;

    // Degree 1 (coeffs 0..2 packed across v0..v2; v2.yzw also holds coeff 3 for degree 2).
    float4 v0 = rojoRHI::load<float4>(root.shRest, base4 + 0u);
    float4 v1 = rojoRHI::load<float4>(root.shRest, base4 + 1u);
    float4 v2 = rojoRHI::load<float4>(root.shRest, base4 + 2u);
    float3 c0 = v0.xyz;
    float3 c1 = float3(v0.w, v1.xy);
    float3 c2 = float3(v1.zw, v2.x);

    result += SH_C1 * (-y * c0 + z * c1 - x * c2);

    if (root.activeShDegree >= 2u)
    {
        float4 v3 = rojoRHI::load<float4>(root.shRest, base4 + 3u);
        float4 v4 = rojoRHI::load<float4>(root.shRest, base4 + 4u);
        float4 v5 = rojoRHI::load<float4>(root.shRest, base4 + 5u);
        float3 c3 = v2.yzw;
        float3 c4 = v3.xyz;
        float3 c5 = float3(v3.w, v4.xy);
        float3 c6 = float3(v4.zw, v5.x);
        float3 c7 = v5.yzw;

        float xx = x * x, yy = y * y, zz = z * z;
        float xy = x * y, yz = y * z, xz = x * z;
        result +=
            (SH_C2_0 * xy) * c3 +
            (SH_C2_1 * yz) * c4 +
            (SH_C2_2 * (2.0 * zz - xx - yy)) * c5 +
            (SH_C2_3 * xz) * c6 +
            (SH_C2_4 * (xx - yy)) * c7;

        if (root.activeShDegree >= 3u)
        {
            float4 v6  = rojoRHI::load<float4>(root.shRest, base4 + 6u);
            float4 v7  = rojoRHI::load<float4>(root.shRest, base4 + 7u);
            float4 v8  = rojoRHI::load<float4>(root.shRest, base4 + 8u);
            float4 v9  = rojoRHI::load<float4>(root.shRest, base4 + 9u);
            float4 v10 = rojoRHI::load<float4>(root.shRest, base4 + 10u);
            float4 v11 = rojoRHI::load<float4>(root.shRest, base4 + 11u);
            float3 c8  = v6.xyz;
            float3 c9  = float3(v6.w, v7.xy);
            float3 c10 = float3(v7.zw, v8.x);
            float3 c11 = v8.yzw;
            float3 c12 = v9.xyz;
            float3 c13 = float3(v9.w, v10.xy);
            float3 c14 = float3(v10.zw, v11.x);

            result +=
                (SH_C3_0 * y * (3.0 * xx - yy)) * c8 +
                (SH_C3_1 * xy * z) * c9 +
                (SH_C3_2 * y * (4.0 * zz - xx - yy)) * c10 +
                (SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) * c11 +
                (SH_C3_4 * x * (4.0 * zz - xx - yy)) * c12 +
                (SH_C3_5 * z * (xx - yy)) * c13 +
                (SH_C3_6 * x * (xx - 3.0 * yy)) * c14;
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

    // Opacity-adaptive Mahalanobis threshold: uncapped 2*ln(effOp*255) for exact FD/eval,
    // or capped at 8.0 * compactBoxMult during training to slash tail super-tile pairs.
    float tExact = 2.0 * log(max(effOpacity * 255.0, 1.0));
    float t = ((root.preFlags & TRAIN_PRE_FLAG_UNCAPPED_T) != 0u)
                  ? tExact
                  : (min(8.0, tExact) * max(root.compactBoxMult, 0.1));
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

    uint tileCount = root.tileCount.x * root.tileCount.y;
    uint depthBits = trainDepthBits(tileCount);
    uint depthKey = quantizeDepth(depth, depthBits, root.depthScale);
    uint maskedSplatIdx = splatIndex & TRAIN_SPLAT_INDEX_MASK;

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
            uint subMask = (bit < 8u ? (bounds.smallSubMasks.x >> (bit * 4u))
                                     : (bounds.smallSubMasks.y >> ((bit - 8u) * 4u))) & 0xFu;
            uint tileId = ty * root.tileCount.x + tx;
            uint packedKey = (tileId << depthBits) | depthKey;
            uint packedVal = (subMask << TRAIN_SUBTILE_SHIFT) | maskedSplatIdx;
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
    int vLast  = bounds.walkY ? bounds.last.y : bounds.last.x;
    int uFirst = bounds.walkY ? bounds.first.x : bounds.first.y;
    int uLast  = bounds.walkY ? bounds.last.x : bounds.last.y;

    float vStep   = bounds.walkY ? float(TRAIN_SUPERTILE_HEIGHT) : float(TRAIN_SUPERTILE_WIDTH);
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
                int2 superTile = int2(int(tx), int(ty));
                uint subMask = ellipseSubTileMask(superTile, bounds.screenPos, bounds.rawFactor,
                                                  bounds.bOverC, bounds.bOverA, bounds.t, root.viewport);
                if (subMask == 0u)
                {
                    // Grazing FP edge vs nextSlabRange: mark valid on-screen sub-tiles conservatively
                    // so emitted instances match bounds.count with zero uninitialized holes.
                    subMask = validSubTileMask(superTile, root.viewport);
                }
                uint tileId = ty * root.tileCount.x + tx;
                uint packedKey = (tileId << depthBits) | depthKey;
                uint packedVal = (subMask << TRAIN_SUBTILE_SHIFT) | maskedSplatIdx;
                rojoRHI::store<uint2>(root.pairs, instance, uint2(packedKey, packedVal));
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

    uint depthBits = trainDepthBits(root.tileCount);
    uint2 pair = rojoRHI::load<uint2>(root.sortedPairs, index);
    rojoRHI::store<uint>(root.sortedSplats, index, pair.y);

    uint tile = pair.x >> depthBits;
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
        uint previous = rojoRHI::load<uint2>(root.sortedPairs, index - 1u).x >> depthBits;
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
