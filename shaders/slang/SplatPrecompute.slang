// Culls and projects splats, compacts the visible ones and writes their sort pairs, then the draw arguments.
// The C++ side is src/rojo/splat_precompute.cpp.

import RojoRHI;
import SplatTypes;

// Matches PrecomputeRoot in src/rojo/splat_precompute.cpp.
struct PrecomputeRoot
{
    rojoRHI::Addr positions;
    rojoRHI::Addr covariances;   // 2 float4 per splat
    rojoRHI::Addr colors;        // uint2 per splat: half RGBA
    rojoRHI::Addr shRest;        // 6 uint4 per splat: half RGB per coefficient
    rojoRHI::Addr meshIndices;
    rojoRHI::Addr modelMatrices; // 4 float4 columns per mesh
    rojoRHI::Addr rasterSplats;
    rojoRHI::Addr pairs;
    rojoRHI::Addr count;
    uint splatCount;
    uint sortAscending;          // 0 = far-to-near, 1 = near-to-far
    float4 view0;                // Matrix columns
    float4 view1;
    float4 view2;
    float4 view3;
    float4 projection0;
    float4 projection1;
    float4 projection2;
    float4 projection3;
    float4 cameraPos;
    float4 screenRotation;       // Rows of a 2x2 matrix
    float2 viewport;
    float2 focal;
    float2 basisViewport;
    float splatScale;
    float alphaCullThreshold;
    float maxSplatRadius;
    float inverseFocalAdj;
    uint enableSplatFilter;
    uint pad;
};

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

// SH constants for degrees 1 to 3
static const float SH_C1   = 0.4886025119029199;
static const float SH_C2_0 = 1.0925484305920792;
static const float SH_C2_1 = -1.0925484305920792;
static const float SH_C2_2 = 0.31539156525252005;
static const float SH_C2_3 = -1.0925484305920792;
static const float SH_C2_4 = 0.5462742152960396;
static const float SH_C3_0 = -0.5900435899266435;
static const float SH_C3_1 = 2.890611442640554;
static const float SH_C3_2 = -0.4570457994644658;
static const float SH_C3_3 = 0.3731763325901154;
static const float SH_C3_4 = -0.4570457994644658;
static const float SH_C3_5 = 1.445305721320277;
static const float SH_C3_6 = -0.5900435899266435;

static const uint SH_UINT4_PER_SPLAT = 6;
static const uint GROUP_SIZE = 256;

groupshared uint sVisibleCount;
groupshared uint sBaseIndex;

float halfLo(uint packed)
{
    return f16tof32(packed);
}

float halfHi(uint packed)
{
    return f16tof32(packed >> 16);
}

// The constructor takes rows.
float4x4 matrixFromColumns(float4 column0, float4 column1, float4 column2, float4 column3)
{
    return transpose(float4x4(column0, column1, column2, column3));
}

// Converts a float to a sortable uint for the radix sort.
// sortAscending = 0: a larger value gives a smaller key. sortAscending = 1: a smaller value gives a smaller key.
uint floatToSortableUint(float value, uint sortAscending)
{
    uint u = asuint(value);
    uint mask = (u & 0x80000000u) != 0u ? 0xFFFFFFFFu : 0x80000000u;

    if (sortAscending != 0)
    {
        return u ^ mask;
    }
    return 0xFFFFFFFFu - (u ^ mask);
}

struct Covariance2D
{
    float3 cov2d;     // (a, b, c), upper triangle of the 2x2 matrix
    float alphaScale; // Determinant-based anti-aliasing compensation
};

// Projects the 3D covariance to 2D with Mip-Splat anti-aliasing.
Covariance2D projectCovariance3D(PrecomputeRoot root, float4x4 view, float3x3 cov3D, float3 viewPos)
{
    float rz = 1.0 / viewPos.z;
    float fx = root.focal.x;
    float fy = root.focal.y;

    // Limit the off-axis terms for splats far outside the view
    float2 lim = 1.3 * 0.5 * root.viewport / abs(root.focal);
    float  tx  = clamp(viewPos.x * rz, -lim.x, lim.x);
    float  ty  = clamp(viewPos.y * rz, -lim.y, lim.y);
    // Jacobian of the pixel projection, negated: the sign cancels in J T J^T
    float3x3 J = float3x3(
        fx * rz, 0.0,     -fx * rz * tx,
        0.0,     fy * rz, -fy * rz * ty,
        0.0,     0.0,     0.0
    );

    float3x3 W = float3x3(view[0].xyz, view[1].xyz, view[2].xyz);
    float3x3 T = mul(mul(W, cov3D), transpose(W));
    float3x3 cov2Dm = mul(mul(J, T), transpose(J));

    // Before blur
    float a = cov2Dm[0][0];
    float b = cov2Dm[0][1];
    float c = cov2Dm[1][1];

    // After blur
    float aBlur = a;
    float bBlur = b;
    float cBlur = c;

    // EWA filtering makes the splat wider and darker
    float alphaScale = 1.0;
    if (root.enableSplatFilter != 0)
    {
        // Isotropic low-pass filter for anti-aliasing
        aBlur += 0.3;
        cBlur += 0.3;

        float detOrig = max(a * c - b * b, 0.0);
        float detBlur = max(aBlur * cBlur - bBlur * bBlur, 1e-20);
        alphaScale = sqrt(detOrig / detBlur);
        alphaScale = clamp(alphaScale, 0.0, 1.0);
    }

    Covariance2D result;
    result.cov2d = float3(aBlur, bBlur, cBlur);
    result.alphaScale = alphaScale;
    return result;
}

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

    float cosT = sqrt(max(0.0, (r + diff) / (2.0 * r)));
    float sinT = sqrt(max(0.0, (r - diff) / (2.0 * r)));
    sinT = (b >= 0.0) ? sinT : -sinT;

    axis1 = float2(cosT, sinT);
    axis2 = float2(-axis1.y, axis1.x);

    return true;
}

bool isCulledByFrustum(PrecomputeRoot root, float4 centerClip, float radius1, float radius2)
{
    float2 centerNDC = centerClip.xy / centerClip.w;
    float maxRadius = max(radius1, radius2);
    float2 ndcMargin = (maxRadius / root.viewport) * 2.0;

    return any(centerNDC < float2(-1.3, -1.3) - ndcMargin) ||
           any(centerNDC > float2(1.3, 1.3) + ndcMargin);
}

float3 computeSH<let shDegree : int>(PrecomputeRoot root, uint splatIndex, float3 dir, float3 baseColor)
{
    if (shDegree == 0)
    {
        return max(baseColor, float3(0.0, 0.0, 0.0));
    }

    float x = dir.x, y = dir.y, z = dir.z;
    float3 result = baseColor;

    uint base = splatIndex * SH_UINT4_PER_SPLAT;

    // Degree 1: coefficients 0 to 2
    uint4 d0 = rojoRHI::load<uint4>(root.shRest, base + 0);
    uint4 d1 = rojoRHI::load<uint4>(root.shRest, base + 1);

    result += SH_C1 * (-y * float3(halfLo(d0.x), halfHi(d0.x), halfLo(d0.y))
                       + z * float3(halfHi(d0.y), halfLo(d0.z), halfHi(d0.z))
                       - x * float3(halfLo(d0.w), halfHi(d0.w), halfLo(d1.x)));

    if (shDegree >= 2)
    {
        // Degree 2: coefficients 3 to 7
        uint4 d2 = rojoRHI::load<uint4>(root.shRest, base + 2);
        float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;

        result += SH_C2_0 * xy * float3(halfHi(d1.x), halfLo(d1.y), halfHi(d1.y)) +
                  SH_C2_1 * yz * float3(halfLo(d1.z), halfHi(d1.z), halfLo(d1.w)) +
                  SH_C2_2 * (2.0 * zz - xx - yy) * float3(halfHi(d1.w), halfLo(d2.x), halfHi(d2.x)) +
                  SH_C2_3 * xz * float3(halfLo(d2.y), halfHi(d2.y), halfLo(d2.z)) +
                  SH_C2_4 * (xx - yy) * float3(halfHi(d2.z), halfLo(d2.w), halfHi(d2.w));

        if (shDegree >= 3)
        {
            // Degree 3: coefficients 8 to 14
            uint4 d3 = rojoRHI::load<uint4>(root.shRest, base + 3);
            uint4 d4 = rojoRHI::load<uint4>(root.shRest, base + 4);
            uint4 d5 = rojoRHI::load<uint4>(root.shRest, base + 5);

            result += SH_C3_0 * y * (3.0 * xx - yy) * float3(halfLo(d3.x), halfHi(d3.x), halfLo(d3.y)) +
                      SH_C3_1 * xy * z * float3(halfHi(d3.y), halfLo(d3.z), halfHi(d3.z)) +
                      SH_C3_2 * y * (4.0 * zz - xx - yy) * float3(halfLo(d3.w), halfHi(d3.w), halfLo(d4.x)) +
                      SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * float3(halfHi(d4.x), halfLo(d4.y), halfHi(d4.y)) +
                      SH_C3_4 * x * (4.0 * zz - xx - yy) * float3(halfLo(d4.z), halfHi(d4.z), halfLo(d4.w)) +
                      SH_C3_5 * z * (xx - yy) * float3(halfHi(d4.w), halfLo(d5.x), halfHi(d5.x)) +
                      SH_C3_6 * x * (xx - 3.0 * yy) * float3(halfLo(d5.y), halfHi(d5.y), halfLo(d5.z));
        }
    }

    return max(result, float3(0.0, 0.0, 0.0));
}

float3x3 getCovariance3D(PrecomputeRoot root, uint splatIndex)
{
    float3 upper = rojoRHI::load<float4>(root.covariances, splatIndex * 2).xyz;     // M11, M12, M13
    float3 lower = rojoRHI::load<float4>(root.covariances, splatIndex * 2 + 1).xyz; // M22, M23, M33

    return float3x3(
        upper.x, upper.y, upper.z,
        upper.y, lower.x, lower.y,
        upper.z, lower.y, lower.z
    );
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

    uint2 colorPacked = rojoRHI::load<uint2>(root.colors, splatIndex);
    float4 baseColor = float4(halfLo(colorPacked.x), halfHi(colorPacked.x), halfLo(colorPacked.y), halfHi(colorPacked.y));

    // Alpha and depth culling
    if (!(baseColor.a >= root.alphaCullThreshold && viewPos.z <= -0.1))
    {
        return false;
    }

    // Covariance in world space
    float3x3 cov3D = getCovariance3D(root, splatIndex);
    float3x3 modelRS = float3x3(modelMat[0].xyz, modelMat[1].xyz, modelMat[2].xyz);
    cov3D = mul(mul(modelRS, cov3D), transpose(modelRS));

    float3 viewDir = normalize(root.cameraPos.xyz - center);
    float4 color = float4(computeSH<shDegree>(root, splatIndex, viewDir, baseColor.rgb), baseColor.a);

    Covariance2D projected = projectCovariance3D(root, view, cov3D, viewPos);
    color.a *= projected.alphaScale;

    float2 axis1, axis2;
    float radius1, radius2;
    if (!getEllipseBasis(root, projected.cov2d, axis1, axis2, radius1, radius2))
    {
        return false;
    }

    float4x4 projection = matrixFromColumns(root.projection0, root.projection1, root.projection2, root.projection3);
    float4 centerClip = mul(projection, viewPos4);
    if (isCulledByFrustum(root, centerClip, radius1, radius2))
    {
        return false;
    }

    // NDC basis vectors
    float2 basis1 = radius1 * axis1;
    float2 basis2 = radius2 * axis2;
    float2x2 rotMat = float2x2(root.screenRotation.xy, root.screenRotation.zw);

    result.splat.centerClip = centerClip;
    result.splat.ndcBasis1 = mul(rotMat, basis1) * root.basisViewport * 2.0 * root.inverseFocalAdj;
    result.splat.ndcBasis2 = mul(rotMat, basis2) * root.basisViewport * 2.0 * root.inverseFocalAdj;
    result.splat.color = color;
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
    if (splatIndex < root.splatCount)
    {
        visible = projectSplat<shDegree>(root, splatIndex, projected);
    }

    // Stream compaction: each visible thread takes a slot in the group, and the group takes one range
    // of the output with a single device atomic.
    uint slot = 0;
    if (visible)
    {
        InterlockedAdd(sVisibleCount, 1, slot);
    }
    GroupMemoryBarrierWithGroupSync();

    if (threadIndex == 0)
    {
        sBaseIndex = rojoRHI::atomicAdd(root.count, 0, sVisibleCount);
    }
    GroupMemoryBarrierWithGroupSync();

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
