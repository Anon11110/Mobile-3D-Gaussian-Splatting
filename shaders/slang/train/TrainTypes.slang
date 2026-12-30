// Shared ABI, constants, and portable helpers for msplat-train GPU 3DGS training shaders.
// C++ mirrors & static_assert layout checks: src/rojo/train/train_types.h.
//
// Portability rules (RojoRHI v1.5.0 across Metal 4, D3D12 SM 6.6, Vulkan, Android vulkan-sets):
//   - NEVER place float3/uint3/int3 inside structs shared with C++ (MSL aligns float3 to 16 B).
//   - Use packHalf2x16 / unpackHalf2x16ToFloat ONLY for FP16 storage (zero Float16 SPIR-V capability).
//   - Global gradient accumulation uses 32-bit int fixed-point via rojoRHI::atomicAdd(Addr, uint, uint).

import RojoRHI;
import SplatProjection;

// ---- Tile & dispatch geometry ----
static const uint TRAIN_TILE_WIDTH     = 16u;
static const uint TRAIN_TILE_HEIGHT    = 8u;
static const uint TRAIN_TILE_THREADS   = 128u; // 16 x 8 = 128 (fits Android Vulkan 1.3 128-thread floor)
static const uint TRAIN_GROUP_SIZE     = 256u; // 1D splat / instance / densify passes
static const uint TRAIN_LOSS_TILE_W    = 16u;
static const uint TRAIN_LOSS_TILE_H    = 8u;
static const uint TRAIN_INSTANCE_LIMIT = 1u << 30;

// Wave T3-A 32x16 super-tile geometry (128 thr/WG = 4 x 32-lane 16x8 sub-tiles with 2x2 pixel coarsening).
static const uint TRAIN_SUPERTILE_WIDTH  = 32u;
static const uint TRAIN_SUPERTILE_HEIGHT = 16u;
static const uint TRAIN_SUBTILE_WIDTH    = 16u;
static const uint TRAIN_SUBTILE_HEIGHT   = 8u;
static const uint TRAIN_SUBTILE_SHIFT    = 28u;
static const uint TRAIN_SPLAT_INDEX_MASK = (1u << TRAIN_SUBTILE_SHIFT) - 1u;

// ---- Math & differentiable raster constants ----
static const float TRAIN_SQRT_HALF_LOG2_E = 0.849321800288019;   // sqrt(0.5 * log2(e))
static const float TRAIN_TWO_LN2          = 1.3862943611198906;  // 2 * ln(2)
static const float TRAIN_TWO_LN2_SQ       = 0.9609060278364028;  // 2 * (ln(2))^2 = 1 / (2 * kappa^2)
static const float TRAIN_SH_C0            = 0.28209479177387814; // 1 / (2 * sqrt(pi))
static const float TRAIN_MIN_ALPHA        = 1.0 / 255.0;
static const float TRAIN_MAX_ALPHA        = 0.99;
static const float TRAIN_STOP_T           = 0.0001;
static const float TRAIN_EWA_EPS          = 0.3;
static const float TRAIN_DEPTH_SCALE      = 10.0;
static const float TRAIN_MAX_HALF         = 65504.0;

// ---- Parameter & Adam buffer strides ----
static const uint TRAIN_SH_REST_COEFFS       = 15u; // Degrees 1..3: 3 + 5 + 7
static const uint TRAIN_SH_REST_FLOATS       = 45u; // 15 * 3 RGB floats
static const uint TRAIN_SH_REST_STRIDE       = 48u; // Padded to 192 B (12 x float4) per splat
static const uint TRAIN_ADAM_GEOM_WORDS      = 12u; // 11 packed (m, sqrt(v)) words + word 11 = splatStep
static const uint TRAIN_ADAM_SH_REST_UINT2S  = 15u; // 15 x uint2(pack(mR,mG), pack(mB,sqrtV))
// Exact power-of-2 scale (2^13) applied to FP16-stored (m, sqrt(v)) moments so tiny pixel-averaged
// gradients at 360p/720p/1080p (~1e-7..1e-4) stay strictly normal in IEEE-754 binary16 (down to 7.45e-9,
// subnormal down to 7.28e-12) without extra VRAM or Float16 SPIR-V capability, while unclipped up to 8.0.
static const float TRAIN_MOMENT_SCALE        = 8192.0;
static const float TRAIN_INV_MOMENT_SCALE    = 1.0 / 8192.0;

// ---- Fixed-point 2D gradient buffer (grad2D: int32[splatCount * GRAD2D_STRIDE]) ----
static const uint  GRAD2D_STRIDE            = 12u;       // 48 B (3 x uint4) per splat
static const float kDefaultGradScale        = 4194304.0; // 2^22: res 2.38e-7, int32 range +/- 512.0
static const float kDefaultTileGradClamp    = 4.0;       // Per-tile clamp before int32 scaling

static const uint GRAD2D_RGB_R     = 0u;  // sum(alpha * T * dL_dC.r)
static const uint GRAD2D_RGB_G     = 1u;  // sum(alpha * T * dL_dC.g)
static const uint GRAD2D_RGB_B     = 2u;  // sum(alpha * T * dL_dC.b)
static const uint GRAD2D_OPACITY   = 3u;  // sum(d_p)
static const uint GRAD2D_MU        = 4u;  // sum(u * d_p)
static const uint GRAD2D_MV        = 5u;  // sum(v * d_p)
static const uint GRAD2D_AU        = 6u;  // sum(|u * d_p|)
static const uint GRAD2D_AY        = 7u;  // sum(|(n_w*u + n_t*v) * d_p|)
static const uint GRAD2D_MUU       = 8u;  // sum(u * u * d_p)
static const uint GRAD2D_MUV       = 9u;  // sum(u * v * d_p)
static const uint GRAD2D_MVV       = 10u; // sum(v * v * d_p)
static const uint GRAD2D_TILE_HITS = 11u; // uint count of contributing tiles (non-zero => sparse Adam update)

// ---- Bit flags ----
static const uint TRAIN_FLAG_POS_R   = 1u << 0; // Raw SH red channel > 0 (not clamped by ReLU)
static const uint TRAIN_FLAG_POS_G   = 1u << 1; // Raw SH green channel > 0
static const uint TRAIN_FLAG_POS_B   = 1u << 2; // Raw SH blue channel > 0
static const uint TRAIN_FLAG_VISIBLE = 1u << 3; // Splat passed frustum/radius/alpha culling

static const uint TRAIN_PRE_FLAG_UNCAPPED_T = 1u << 0; // Keep uncapped 2*ln(effOp*255) ellipse radius (exact FD tests)

static const uint TRAIN_LOSS_FLAG_SSIM = 1u << 0;
static const uint TRAIN_LOSS_FLAG_L2   = 1u << 1;

static const uint TRAIN_BWD_FLAG_SKIP_ADAM     = 1u << 0; // Skip in-place Adam parameter update
static const uint TRAIN_BWD_FLAG_ACCUM_DENSIFY = 1u << 1; // Accumulate screen-space grad stats into densifyStats
static const uint TRAIN_BWD_FLAG_ENABLE_REG    = 1u << 2; // Add opacity binary-entropy & scale regularization
static const uint TRAIN_BWD_FLAG_DUMP_GRADS    = 1u << 3; // Write raw analytical grads into root.debugGrads

static const uint TRAIN_DENSIFY_FLAG_ABS_GRAD   = 1u << 0;
static const uint TRAIN_DENSIFY_FLAG_ADAM_PRUNE = 1u << 1;

// ---- Shared per-splat records ----

// Full-FP32 projected 2D splat record (48 bytes = 3 x float4) for exact differentiable forward/backward.
// Matches TrainGaussian2D in src/rojo/train/train_types.h.
struct TrainGaussian2D
{
    float2 screenPos;  // 0:  pixel center (x, y), y-down
    float  s;          // 8:  L00 = l11 * sqrt(0.5 * log2(e))
    float  w;          // 12: L01 = l21 * sqrt(0.5 * log2(e))
    float  t;          // 16: L11 = l22 * sqrt(0.5 * log2(e))
    float  opacity;    // 20: effective opacity = sigmoid(opacityLogit) * alphaScale
    float  alphaScale; // 24: EWA anti-aliasing determinant compensation sqrt(detOrig / detBlur)
    uint   flags;      // 28: TRAIN_FLAG_*
    float4 colorDepth; // 32: xyz = clamped SH RGB >= 0, w = linear view depth > 0
};

// Optional per-splat raw analytical gradient record (256 bytes), written only when debugGrads != 0 (tests).
// Matches TrainParamGrad in src/rojo/train/train_types.h.
struct TrainParamGrad
{
    float4 dPosOpacity; // 0:  dL/d(x, y, z, opacityLogit)
    float4 dLogScale;   // 16: dL/d(sx, sy, sz, 0)
    float4 dQuat;       // 32: dL/d(qx, qy, qz, qw)
    float4 dShDC;       // 48: dL/d(dcR, dcG, dcB, 0)
    float  dShRest[48]; // 64: dL/d(shRest[0..44]), [45..47] = 0
};

// ---- Shader root blocks (16-byte aligned, zero float3 fields) ----

// Matches TrainPreprocessRoot in src/rojo/train/train_types.h (288 bytes).
struct TrainPreprocessRoot
{
    rojoRHI::Addr posOpacity;
    rojoRHI::Addr logScale;
    rojoRHI::Addr quat;
    rojoRHI::Addr shDC;
    rojoRHI::Addr shRest;
    rojoRHI::Addr gaussians;
    rojoRHI::Addr pairs;
    rojoRHI::Addr counter;
    uint   splatCount;
    uint   capacity;
    uint   activeShDegree;
    uint   depthBits;
    float4 view0;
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
    uint2  tileCount;
    uint   enableSplatFilter;
    float  alphaCullThreshold;
    float  maxSplatRadius;
    float  depthScale;
    float  minLogScale;
    float  maxLogScale;
    float  compactBoxMult;
    uint   preFlags;
    uint   pad0;
    uint   pad1;
};

// Matches TrainInstanceArgsRoot in src/rojo/train/train_types.h (32 bytes).
struct TrainInstanceArgsRoot
{
    rojoRHI::Addr counter;
    rojoRHI::Addr count;
    rojoRHI::Addr groups;
    uint capacity;
    uint pad0;
};

// Matches TrainRangesRoot in src/rojo/train/train_types.h (48 bytes).
struct TrainRangesRoot
{
    rojoRHI::Addr sortedPairs;
    rojoRHI::Addr sortedSplats;
    rojoRHI::Addr count;
    rojoRHI::Addr ranges;
    uint tileCount;
    uint depthBits;
    uint pad0;
    uint pad1;
};

// Matches TrainForwardRoot in src/rojo/train/train_types.h (96 bytes).
struct TrainForwardRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedSplats;
    rojoRHI::Addr tileRanges;
    rojoRHI::Addr tileOrder;
    rojoRHI::Addr tileArgs;
    rojoRHI::Addr outColor;
    rojoRHI::Addr pixelLastContrib;
    uint2  size;
    float4 bgColor;
    uint   tilesX;
    uint   tilesY;
    uint   flags;
    uint   pad0;
};

// Matches TrainLossRoot in src/rojo/train/train_types.h (80 bytes).
struct TrainLossRoot
{
    rojoRHI::Addr predColor;
    rojoRHI::Addr gtImage;
    rojoRHI::Addr dL_dPixels;
    rojoRHI::Addr tileLoss;
    rojoRHI::Addr totalLoss;
    uint  width;
    uint  height;
    uint  tileCount;
    uint  lossFlags;
    float lambdaL1;
    float lambdaSsim;
    float lambdaL2;
    float invPixelCount;
    float ssimC1;
    float ssimC2;
};

// Matches TrainBackwardTileRoot in src/rojo/train/train_types.h (112 bytes).
struct TrainBackwardTileRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedSplats;
    rojoRHI::Addr tileRanges;
    rojoRHI::Addr tileOrder;
    rojoRHI::Addr tileArgs;
    rojoRHI::Addr outColor;
    rojoRHI::Addr pixelLastContrib;
    rojoRHI::Addr dL_dPixels;
    rojoRHI::Addr grad2D;
    uint2  size;
    float4 bgColor;
    uint   tilesX;
    float  gradScale;
    float  tileGradClamp;
    uint   flags;
};

// Matches TrainBackwardStepRoot in src/rojo/train/train_types.h (288 bytes).
struct TrainBackwardStepRoot
{
    rojoRHI::Addr posOpacity;
    rojoRHI::Addr logScale;
    rojoRHI::Addr quat;
    rojoRHI::Addr shDC;
    rojoRHI::Addr shRest;
    rojoRHI::Addr gaussians;
    rojoRHI::Addr grad2D;
    rojoRHI::Addr densifyStats;
    rojoRHI::Addr adamGeom;
    rojoRHI::Addr adamShDC;
    rojoRHI::Addr adamShRest;
    rojoRHI::Addr debugGrads;
    float4 view0;
    float4 view1;
    float4 view2;
    float4 view3;
    float4 cameraPos;
    float2 viewport;
    float2 focal;
    uint   splatCount;
    uint   activeShDegree;
    uint   enableSplatFilter;
    uint   flags;
    float  invGradScale;
    float  lrPos;
    float  lrOpacity;
    float  lrScale;
    float  lrQuat;
    float  lrShDC;
    float  lrShRest;
    float  beta1;
    float  beta2;
    float  eps;
    float  opacityRegWeight;
    float  scaleRegWeight;
    float  minLogScale;
    float  maxLogScale;
    float  ndcGradScaleX;
    float  ndcGradScaleY;
    uint   globalStep;
    float  flatScaleRegWeight;
    float  flatScaleMin;
    uint   pad2;
};

// Matches TrainDensifyRoot in src/rojo/train/train_types.h (176 bytes).
struct TrainDensifyRoot
{
    rojoRHI::Addr posOpacity;
    rojoRHI::Addr logScale;
    rojoRHI::Addr quat;
    rojoRHI::Addr shDC;
    rojoRHI::Addr shRest;
    rojoRHI::Addr adamGeom;
    rojoRHI::Addr adamShDC;
    rojoRHI::Addr adamShRest;
    rojoRHI::Addr densifyStats;
    rojoRHI::Addr activeCount;
    rojoRHI::Addr pruneScores;
    rojoRHI::Addr flagsBuf;
    rojoRHI::Addr remapA;
    rojoRHI::Addr remapB;
    rojoRHI::Addr histogram;
    uint  splatCount;
    uint  capacity;
    uint  targetPruneCount;
    uint  passShift;
    float gradThreshold;
    float splitScaleThreshold;
    float minOpacityLogit;
    float maxLogScale;
    float opacityDecay;
    float splitShrinkLog;
    uint  prngSeed;
    uint  modeFlags;
    uint  pad0;
    uint  pad1;
};

// Matches TrainConvertGtRoot in src/rojo/train/train_types.h (64 bytes).
struct TrainConvertGtRoot
{
    rojoRHI::Addr srcBuffer;
    rojoRHI::Addr dstBuffer;
    float4 bgColor;
    uint   srcTexture;
    uint   srcWidth;
    uint   srcHeight;
    uint   dstWidth;
    uint   dstHeight;
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

// Matches TrainAdamTestRoot in src/rojo/train/train_types.h (64 bytes).
struct TrainAdamTestRoot
{
    rojoRHI::Addr params;
    rojoRHI::Addr grads;
    rojoRHI::Addr moments;
    uint  count;
    uint  mode;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float invBiasCorr1;
    float invSqrtBiasCorr2;
    uint  pad0;
    uint  pad1;
};

// Matches TrainMortonRoot in src/rojo/train/train_types.h (64 bytes).
// Zero-VRAM GPU 30-bit Morton spatial reorder reusing RadixSorter pairs + grad2D (48 B/splat) as chunk scratch.
struct TrainMortonRoot
{
    rojoRHI::Addr posOpacity;
    rojoRHI::Addr pairs;
    rojoRHI::Addr countBuf;
    rojoRHI::Addr boundsBuf;
    rojoRHI::Addr dataBuf;
    rojoRHI::Addr scratchBuf;
    uint splatCount;
    uint strideU32;
    uint chunkOffsetU32;
    uint chunkWordsU32;
};

// ---- Portable conversion helpers (zero Float16 SPIR-V capability) ----

uint packMomentHalf2(float m, float sqrtV)
{
    return packHalf2x16(float2(clamp(m * TRAIN_MOMENT_SCALE, -TRAIN_MAX_HALF, TRAIN_MAX_HALF),
                               clamp(sqrtV * TRAIN_MOMENT_SCALE, 0.0, TRAIN_MAX_HALF)));
}

float2 unpackMomentHalf2(uint packed)
{
    return unpackHalf2x16ToFloat(packed) * TRAIN_INV_MOMENT_SCALE;
}

uint packRgba8Unorm(float4 rgba)
{
    uint4 q = uint4(round(saturate(rgba) * 255.0));
    return (q.r & 0xFFu) | ((q.g & 0xFFu) << 8) | ((q.b & 0xFFu) << 16) | ((q.a & 0xFFu) << 24);
}

float4 unpackRgba8Unorm(uint packed)
{
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8) & 0xFFu),
        float((packed >> 16) & 0xFFu),
        float((packed >> 24) & 0xFFu)
    ) * (1.0 / 255.0);
}

float trainSigmoid(float x)
{
    return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

bool trainIsFinite(float x)
{
    return (asuint(x) & 0x7F800000u) != 0x7F800000u;
}
