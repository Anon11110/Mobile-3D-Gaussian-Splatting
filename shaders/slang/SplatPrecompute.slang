// Culls and projects splats, compacts the visible ones and writes their sort pairs, then the draw arguments.
// With keepSplatOrder, record i is that of splat i and there are no pairs: for an order sorted on the CPU.
// The C++ side is src/rojo/splat_precompute.cpp.

import RojoRHI;
import SplatProjection;
import SplatTypes;

// Matches DrawArgsRoot in src/rojo/splat_precompute.cpp.
struct DrawArgsRoot
{
    rojoRHI::Addr count;
    rojoRHI::Addr drawArgs;
};

// rojoRHI::DrawIndexedIndirectArgs
struct DrawIndexedArgs
{
    uint drawId;
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int baseVertex;
    uint firstInstance;
};

static const uint GROUP_SIZE = 256;
// -4.0 * log2(e) = -0.5 * 8.0 * log2(e)
static const float NEG_FOUR_LOG2_E = -5.770780163555854;
// 2.0 * ln(2.0) / 8.0
static const float T_OVER_8_LOG2_SCALE = 0.17328679514;
// Conservative pre-covariance NDC extent multiplier: sqrt(2) * 2 (covers ellipse and screen rotation)
static const float PRE_COV_NDC_MARGIN_SCALE = 2.84;

groupshared uint sVisibleCount;
groupshared uint sBaseIndex;

// Basis vectors and capped radii of the 2D ellipse. False when the ellipse is degenerate.
bool getEllipseBasis(PrecomputeRoot root, float3 cov2d, out float2 axis1, out float2 axis2, out float radius1, out float radius2)
{
    axis1 = float2(0, 0);
    axis2 = float2(0, 0);
    radius1 = 0;
    radius2 = 0;

    float a = cov2d.x;
    float b = cov2d.y;
    float c = cov2d.z;

    float det = a * c - b * b;

    if (det <= 1e-6)
    {
        // A small epsilon on the diagonal makes it invertible
        a += 1e-6;
        c += 1e-6;
        det = a * c - b * b;
    }
    if (det <= 0.0)
    {
        return false;
    }

    // Eigendecomposition
    float mid = 0.5 * (a + c);
    float discriminant = max(0.1, mid * mid - det);
    float lambda1 = mid + sqrt(discriminant);
    float lambda2 = mid - sqrt(discriminant);

    if (lambda2 <= 0.0)
    {
        return false;
    }

    lambda1 = max(lambda1, 1e-8);
    lambda2 = max(lambda2, 1e-8);

    // Radii in pixels, sqrt(8) * sigma, so the Gaussian fades to about 1.8% at the edge
    radius1 = sqrt(8.0) * sqrt(lambda1);
    radius2 = sqrt(8.0) * sqrt(lambda2);

    radius1 *= root.splatScale;
    radius2 *= root.splatScale;

    // Cap the radius to prevent huge splats
    float maxPix = root.maxSplatRadius;
    radius1 = min(radius1, maxPix);
    radius2 = min(radius2, maxPix);

    float twoB = 2.0 * b;
    float diff = a - c;
    float r = length(float2(twoB, diff));
    r = max(r, 1e-20);

    float inv2R = 0.5 / r;
    float cosT = sqrt(max(0.0, (r + diff) * inv2R));
    float sinT = sqrt(max(0.0, (r - diff) * inv2R));
    sinT = (b >= 0.0) ? sinT : -sinT;

    axis1 = float2(cosT, sinT);
    axis2 = float2(-axis1.y, axis1.x);

    return true;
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

struct Projected
{
    RasterSplat splat;
    float depth;
};

// False when the splat is culled.
bool projectSplat<let shDegree : int>(PrecomputeRoot root, uint splatIndex, out Projected result)
{
    result = {};

    // Load position, raw opacity and mesh index in one 16-byte uint4 load (asuint/asfloat avoids float-register NaN/FTZ hazards).
    uint4 posRaw = rojoRHI::load<uint4>(root.positions, splatIndex);
    float rawAlpha = halfLo(posRaw.w & 0xFFFFu);
    if (!(rawAlpha >= root.alphaCullThreshold))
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
    if (!(viewPos.z <= -0.1))
    {
        return false;
    }

    // Clip-space depth check matches RojoRHI [0, 1] NDC depth convention before touching quatScale, colors or SH.
    float4x4 projection = matrixFromColumns(root.projection0, root.projection1, root.projection2, root.projection3);
    float4 centerClip = mul(projection, viewPos4);
    if (!(centerClip.w > 0.0) || centerClip.z < 0.0 || centerClip.z > centerClip.w)
    {
        return false;
    }
    float invW = 1.0 / centerClip.w;
    float2 centerNDC = centerClip.xy * invW;
    float depthNDC = centerClip.z * invW;

    // Conservative pre-covariance guard using maxSplatRadius (covers arbitrary ellipse and screen rotations).
    float2 maxNdcMargin = abs(root.basisViewport) * (root.maxSplatRadius * PRE_COV_NDC_MARGIN_SCALE * abs(root.inverseFocalAdj));
    if (abs(centerNDC.x) > 1.0 + maxNdcMargin.x || abs(centerNDC.y) > 1.0 + maxNdcMargin.y)
    {
        return false;
    }

    // Factored 2x3 projection from compact 16-byte (scale, smallest-three quat)
    float3 scale;
    float4 quat;
    loadQuatScale(root.quatScale, splatIndex, scale, quat);
    float3x3 modelRS = float3x3(modelMat[0].xyz, modelMat[1].xyz, modelMat[2].xyz);
    Covariance2D projected = projectQuatScaleToCov2D(root, view, modelRS, scale, quat, viewPos);
    float effectiveAlpha = rawAlpha * projected.alphaScale;
    if (!(effectiveAlpha >= root.alphaCullThreshold))
    {
        return false;
    }

    float2 axis1, axis2;
    float radius1, radius2;
    if (!getEllipseBasis(root, projected.cov2d, axis1, axis2, radius1, radius2))
    {
        return false;
    }

    // Precompute opacity-adaptive shrink and Gaussian exponent once per splat (eliminates 4x log2+sqrt in VS).
    float tOver8 = min(1.0, T_OVER_8_LOG2_SCALE * log2(max(effectiveAlpha * 510.0, 1.0)));
    float shrink = sqrt(tOver8);
    float negK = NEG_FOUR_LOG2_E * tOver8;

    float2 basisScale = root.basisViewport * (2.0 * root.inverseFocalAdj * shrink);
    float2x2 rotMat = float2x2(root.screenRotation.xy, root.screenRotation.zw);
    float2 ndcBasis1 = mul(rotMat, radius1 * axis1) * basisScale;
    float2 ndcBasis2 = mul(rotMat, radius2 * axis2) * basisScale;

    // Exact tight NDC frustum cull against [-1.0, 1.0] using the shrunk quad's exact AABB half-extent.
    float2 ndcHalfExtent = abs(ndcBasis1) + abs(ndcBasis2);
    if (abs(centerNDC.x) > 1.0 + ndcHalfExtent.x || abs(centerNDC.y) > 1.0 + ndcHalfExtent.y)
    {
        return false;
    }

    // Load DC color and evaluate SH only for splats that survive every culling test.
    // PrecomputeRoot::pad0 carries optional shLodPixels (> 0 enables screen-size adaptive SH degree LOD).
    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float3 baseRgb = float3(unpackHalf2x16ToFloat(colorPacked.x), halfLo(colorPacked.y));
    float shLodPixels = asfloat(root.pad0);
    float3 rgb;
    if (shDegree == 0)
    {
        rgb = max(baseRgb, float3(0.0, 0.0, 0.0));
    }
    else if (shLodPixels > 0.0)
    {
        float rPix = max(radius1, radius2) * shrink;
        if (rPix < 0.5 * shLodPixels)
        {
            rgb = max(baseRgb, float3(0.0, 0.0, 0.0));
        }
        else
        {
            uint effDegree = (rPix < shLodPixels) ? 1u : (rPix < 2.0 * shLodPixels) ? min(uint(shDegree), 2u) : uint(shDegree);
            float3 viewDir = normalize(root.cameraPos.xyz - center);
            rgb = computeSHWithLod<shDegree>(root, splatIndex, viewDir, baseRgb, effDegree);
        }
    }
    else
    {
        float3 viewDir = normalize(root.cameraPos.xyz - center);
        rgb = computeSH<shDegree>(root, splatIndex, viewDir, baseRgb);
    }

    result.splat.centerNDC = centerNDC;
    result.splat.depthNDC = depthNDC;
    result.splat.negK = negK;
    result.splat.ndcBasis12 = uint2(packHalf2x16(ndcBasis1), packHalf2x16(ndcBasis2));
    result.splat.colorRGBA = uint2(packHalf2x16(rgb.rg), packHalf2x16(float2(rgb.b, effectiveAlpha)));
    result.depth = -viewPos.z;
    return true;
}

void precompute<let shDegree : int>(uint splatIndex, uint threadIndex)
{
    PrecomputeRoot root = rojoRHI::root<PrecomputeRoot>();

    // Cleared before any thread adds to it
    if (threadIndex == 0)
    {
        sVisibleCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    Projected projected = {};
    bool visible = false;
    bool inRange = splatIndex < root.splatCount;
    if (inRange)
    {
        visible = projectSplat<shDegree>(root, splatIndex, projected);
    }

    // Stream compaction: on Metal 4 and D3D12 SM 6.6 (where subgroup arithmetic/ballot are part of the
    // backend floor), each wave reserves one contiguous range in sVisibleCount with a single atomic. On
    // Vulkan, fall back to portable per-thread shared atomics until RojoRHI checks subgroup capabilities.
    // The group then reserves one range of the output with a single device atomic. In splat order every
    // splat counts.
    bool counted = root.keepSplatOrder != 0 ? inRange : visible;
#if defined(ROJORHI_TARGET_METAL) || defined(ROJORHI_TARGET_HLSL)
    uint active = counted ? 1u : 0u;
    uint waveCount = WaveActiveSum(active);
    uint laneOffset = WavePrefixSum(active);
    uint waveBase = 0;
    if (WaveIsFirstLane() && waveCount > 0)
    {
        InterlockedAdd(sVisibleCount, waveCount, waveBase);
    }
    uint slot = WaveReadLaneFirst(waveBase) + laneOffset;
#else
    uint slot = 0;
    if (counted)
    {
        InterlockedAdd(sVisibleCount, 1, slot);
    }
#endif
    GroupMemoryBarrierWithGroupSync();

    if (sVisibleCount == 0)
    {
        return;
    }

    if (threadIndex == 0)
    {
        sBaseIndex = rojoRHI::atomicAdd(root.count, 0, sVisibleCount);
    }
    GroupMemoryBarrierWithGroupSync();

    if (root.keepSplatOrder != 0)
    {
        if (inRange)
        {
            // A culled splat's quad has no area and lies behind the far plane
            if (!visible)
            {
                projected.splat = {};
                projected.splat.depthNDC = 2.0;
            }
            rojoRHI::store<RasterSplat>(root.rasterSplats, splatIndex, projected.splat);
        }
        return;
    }

    if (visible)
    {
        uint outputIndex = sBaseIndex + slot;
        rojoRHI::store<RasterSplat>(root.rasterSplats, outputIndex, projected.splat);

        uint depthKey = floatToSortableUint(projected.depth, root.sortAscending);
        rojoRHI::store<uint2>(root.pairs, outputIndex, uint2(depthKey, outputIndex));
    }
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void splatPrecomputeSh0(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    precompute<0>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void splatPrecomputeSh1(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    precompute<1>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void splatPrecomputeSh2(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    precompute<2>(thread.x, threadIndex);
}

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void splatPrecomputeSh3(uint3 thread : SV_DispatchThreadID, uint threadIndex : SV_GroupIndex)
{
    precompute<3>(thread.x, threadIndex);
}

// Runs once, after the count is complete.
[shader("compute")]
[numthreads(1, 1, 1)]
void writeDrawArgs()
{
    DrawArgsRoot root = rojoRHI::root<DrawArgsRoot>();

    DrawIndexedArgs args = {};
    args.indexCount = 4;
    args.instanceCount = rojoRHI::load<uint>(root.count, 0);
    rojoRHI::store<DrawIndexedArgs>(root.drawArgs, 0, args);
}
