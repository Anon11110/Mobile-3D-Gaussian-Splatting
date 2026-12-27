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

bool isCulledByFrustum(PrecomputeRoot root, float2 centerNDC, float radius1, float radius2)
{
    float maxRadius = max(radius1, radius2);
    float2 ndcMargin = (maxRadius / root.viewport) * 2.0;

    return any(centerNDC < float2(-1.3, -1.3) - ndcMargin) ||
           any(centerNDC > float2(1.3, 1.3) + ndcMargin);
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

    // Conservative frustum cull using the capped maximum radius before touching quatScale, colors or SH
    float4x4 projection = matrixFromColumns(root.projection0, root.projection1, root.projection2, root.projection3);
    float4 centerClip = mul(projection, viewPos4);
    float2 centerNDC = centerClip.xy / centerClip.w;
    if (isCulledByFrustum(root, centerNDC, root.maxSplatRadius, root.maxSplatRadius))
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

    // Tight frustum cull with the opacity-adaptive radius (0.5/255 cutoff) before loading colors or SH coefficients
    float tOver8 = min(1.0, 0.17328679514 * log2(max(effectiveAlpha * 510.0, 1.0)));
    float shrink = sqrt(tOver8);
    if (isCulledByFrustum(root, centerNDC, radius1 * shrink, radius2 * shrink))
    {
        return false;
    }

    // Load DC color and evaluate SH only for splats that survive every culling test
    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float3 baseRgb = float3(unpackHalf2x16ToFloat(colorPacked.x), halfLo(colorPacked.y));
    float3 viewDir = normalize(root.cameraPos.xyz - center);
    float3 rgb = computeSH<shDegree>(root, splatIndex, viewDir, baseRgb);

    // NDC basis vectors at canonical sqrt(8)*sigma; the vertex shader applies the opacity-adaptive shrink
    float2 basis1 = radius1 * axis1;
    float2 basis2 = radius2 * axis2;
    float2x2 rotMat = float2x2(root.screenRotation.xy, root.screenRotation.zw);
    float2 ndcBasis1 = mul(rotMat, basis1) * root.basisViewport * 2.0 * root.inverseFocalAdj;
    float2 ndcBasis2 = mul(rotMat, basis2) * root.basisViewport * 2.0 * root.inverseFocalAdj;

    result.splat.centerClip = centerClip;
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
                projected.splat.centerClip = float4(0.0, 0.0, 2.0, 1.0);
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
