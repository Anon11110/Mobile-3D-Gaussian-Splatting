// What the two splat pipelines share: the frame settings, the projection of a 3D covariance to pixels, the
// spherical harmonics and the depth sort key. Imported by SplatPrecompute.slang and ComputeRaster.slang.

import RojoRHI;

// Matches PrecomputeRoot in src/rojo/splat_precompute.cpp. ComputeRaster.slang fills in the fields that the
// functions below read: covariances, shRest, viewport, focal and enableSplatFilter.
struct PrecomputeRoot
{
    rojoRHI::Addr positions;
    rojoRHI::Addr covariances;   // 2 float4 per splat
    rojoRHI::Addr colors;        // uint2 per splat: half RGBA
    rojoRHI::Addr shRest;        // MXINT8 AoSoA-32 blocks: per-row int8 values + signed int8 base-2 exponents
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
    uint keepSplatOrder;         // Precompute only: no compaction and no sort pairs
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

static const uint SH_ROW_WORDS = 8; // 32 signed int8 lanes packed 4 per uint32 word

// Halves are converted with unpackHalf2x16ToFloat and packHalf2x16, not f16tof32 and f32tof16: on Vulkan those two
// need a device feature, shaderFloat16, that these do without.
float halfLo(uint packed)
{
    return unpackHalf2x16ToFloat(packed).x;
}

float halfHi(uint packed)
{
    return unpackHalf2x16ToFloat(packed).y;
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

int unpackSignedByte(uint word, uint byteIndex)
{
    return int(word << (24u - (byteIndex * 8u))) >> 24;
}

float shScale(uint expWord, uint rowInWord)
{
    int e = unpackSignedByte(expWord, rowInWord);
    return asfloat(uint(127 + e) << 23);
}

float3 loadShCoeff(rojoRHI::Addr shRest, uint blockWordBase, uint laneWord, uint laneByte, uint coeff, float3 scale)
{
    uint r0 = coeff * 3u;
    int q0 = unpackSignedByte(rojoRHI::load<uint>(shRest, blockWordBase + (r0 + 0u) * SH_ROW_WORDS + laneWord), laneByte);
    int q1 = unpackSignedByte(rojoRHI::load<uint>(shRest, blockWordBase + (r0 + 1u) * SH_ROW_WORDS + laneWord), laneByte);
    int q2 = unpackSignedByte(rojoRHI::load<uint>(shRest, blockWordBase + (r0 + 2u) * SH_ROW_WORDS + laneWord), laneByte);
    return float3(float(q0), float(q1), float(q2)) * scale;
}

float3 computeSH<let shDegree : int>(PrecomputeRoot root, uint splatIndex, float3 dir, float3 baseColor)
{
    if (shDegree == 0)
    {
        return max(baseColor, float3(0.0, 0.0, 0.0));
    }

    float x = dir.x, y = dir.y, z = dir.z;
    float3 result = baseColor;

    uint block = splatIndex >> 5;
    uint lane = splatIndex & 31u;
    uint laneWord = lane >> 2;
    uint laneByte = lane & 3u;

    // Per-degree MXINT8 AoSoA-32 block layout (all 32-byte aligned, pure 4-byte aligned uint/uint2/uint4 loads):
    //   SH1: 9 data rows + 1 exp row   = 10 * 8 = 80  uints (320 B / 32 splats = 10 B/splat)
    //   SH2: 24 data rows + 1 exp row  = 25 * 8 = 200 uints (800 B / 32 splats = 25 B/splat)
    //   SH3: 45 data rows + 2 exp rows = 47 * 8 = 376 uints (1504 B / 32 splats = 47 B/splat)
    uint numRows = (shDegree == 1) ? 9u : (shDegree == 2) ? 24u : 45u;
    uint blockWords = (shDegree == 1) ? 80u : (shDegree == 2) ? 200u : 376u;
    uint blockWordBase = block * blockWords;
    uint expWordBase = blockWordBase + numRows * SH_ROW_WORDS;
    uint expUint4Base = expWordBase >> 2;

    // Exponents are uniform across all 32 lanes in a block (scalar broadcast on SIMD32/wave64).
    uint4 exp0 = rojoRHI::load<uint4>(root.shRest, expUint4Base + 0u);
    float3 s0 = float3(shScale(exp0.x, 0u), shScale(exp0.x, 1u), shScale(exp0.x, 2u));
    float3 s1 = float3(shScale(exp0.x, 3u), shScale(exp0.y, 0u), shScale(exp0.y, 1u));
    float3 s2 = float3(shScale(exp0.y, 2u), shScale(exp0.y, 3u), shScale(exp0.z, 0u));

    // Degree 1: coefficients 0 to 2 (rows 0..8)
    result += SH_C1 * (-y * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 0u, s0)
                       + z * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 1u, s1)
                       - x * loadShCoeff(root.shRest, blockWordBase, laneWord, laneByte, 2u, s2));

    if (shDegree >= 2)
    {
        // Degree 2: coefficients 3 to 7 (rows 9..23, exponents in exp0.z..exp1.y)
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

        if (shDegree >= 3)
        {
            // Degree 3: coefficients 8 to 14 (rows 24..44, exponents in exp1.zw..exp2.w)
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
