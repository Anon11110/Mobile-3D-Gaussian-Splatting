// What the two splat pipelines share: the frame settings, the projection of a 3D covariance to pixels, the
// spherical harmonics and the depth sort key. Imported by SplatPrecompute.slang and ComputeRaster.slang.

import RojoRHI;

// Matches PrecomputeRoot in src/rojo/splat_precompute.cpp. ComputeRaster.slang fills in the fields that the
// functions below read: quatScale, shRest, viewport, focal and enableSplatFilter.
struct PrecomputeRoot
{
    rojoRHI::Addr positions;     // uint4 per splat: float3 pos + (half opacity | uint16 meshIndex)
    rojoRHI::Addr quatScale;     // uint4 per splat: float3 scale + uint32 smallest-three unit quat
    rojoRHI::Addr colors;        // uint2 per splat: half RGBA
    rojoRHI::Addr shRest;        // MXINT8 AoSoA-32 blocks: per-row int8 values + signed int8 base-2 exponents
    rojoRHI::Addr modelMatrices; // 4 float4 columns per mesh
    rojoRHI::Addr rasterSplats;
    rojoRHI::Addr pairs;
    rojoRHI::Addr count;
    uint splatCount;
    uint sortAscending;          // 0 = far-to-near, 1 = near-to-far
    uint pad0;
    uint pad1;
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
static const float QUAT_INV_SCALE = 0.0013837706101342848; // 1.0 / (sqrt(2.0) * 511.0)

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

// Unpacks a smallest-three unit quaternion (x, y, z, w) from a 32-bit word.
float4 unpackQuatSmallestThree(uint packed)
{
    uint largest = packed >> 30;
    float a = float(int(packed & 0x3FFu) - 511) * QUAT_INV_SCALE;
    float b = float(int((packed >> 10) & 0x3FFu) - 511) * QUAT_INV_SCALE;
    float c = float(int((packed >> 20) & 0x3FFu) - 511) * QUAT_INV_SCALE;
    float d = sqrt(max(0.0, 1.0 - (a * a + b * b + c * c)));
    if (largest == 0u) return float4(d, a, b, c);
    if (largest == 1u) return float4(a, d, b, c);
    if (largest == 2u) return float4(a, b, d, c);
    return float4(a, b, c, d);
}

// Row-major rotation matrix matching engine::ComputeCovariance3D for unit quaternion (x, y, z, w).
float3x3 quatToMatrix(float4 q)
{
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    return float3x3(
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
        2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
    );
}

// Factored 2x3 projection of a 3D Gaussian (scale, unit quat) in model space to 2D pixel covariance
// with Mip-Splat anti-aliasing: K = ((J * W) * modelRS) * R * diag(scale), cov2D = K * K^T.
Covariance2D projectQuatScaleToCov2D(PrecomputeRoot root, float4x4 view, float3x3 modelRS, float3 scale, float4 quat, float3 viewPos)
{
    float rz = 1.0 / viewPos.z;
    float fx = root.focal.x;
    float fy = root.focal.y;

    // Limit the off-axis terms for splats far outside the view
    float2 lim = 1.3 * 0.5 * root.viewport / abs(root.focal);
    float  tx  = clamp(viewPos.x * rz, -lim.x, lim.x);
    float  ty  = clamp(viewPos.y * rz, -lim.y, lim.y);

    // Non-zero rows of J * W (negated Jacobian; sign cancels in K * K^T)
    float3 jw0 = (fx * rz) * (view[0].xyz - tx * view[2].xyz);
    float3 jw1 = (fy * rz) * (view[1].xyz - ty * view[2].xyz);

    // P = (J * W) * modelRS, K = P * R * diag(scale)
    float3 p0 = mul(jw0, modelRS);
    float3 p1 = mul(jw1, modelRS);
    float3x3 R = quatToMatrix(quat);
    float3 k0 = mul(p0, R) * scale;
    float3 k1 = mul(p1, R) * scale;

    // Before blur (guaranteed PSD by Cauchy-Schwarz)
    float a = dot(k0, k0);
    float b = dot(k0, k1);
    float c = dot(k1, k1);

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

void loadQuatScale(rojoRHI::Addr quatScaleAddr, uint splatIndex, out float3 scale, out float4 quat)
{
    uint4 raw = rojoRHI::load<uint4>(quatScaleAddr, splatIndex);
    scale = asfloat(raw.xyz);
    quat = unpackQuatSmallestThree(raw.w);
}
