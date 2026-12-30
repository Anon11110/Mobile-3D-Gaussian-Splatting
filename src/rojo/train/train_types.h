#pragma once

#include "splat_precompute.h"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <rojoRHI/RHI.h>
#include <span>
#include <type_traits>
#include <vector>

namespace msplat::rojo::train
{

// ---- Tile & dispatch geometry (mirrors shaders/slang/train/TrainTypes.slang) ----
inline constexpr uint32_t kTrainTileWidth     = 16;
inline constexpr uint32_t kTrainTileHeight    = 8;
inline constexpr uint32_t kTrainTileThreads   = kTrainTileWidth * kTrainTileHeight;        // 128
inline constexpr uint32_t kTrainGroupSize     = 256;
inline constexpr uint32_t kTrainLossTileW     = 16;
inline constexpr uint32_t kTrainLossTileH     = 8;
inline constexpr uint32_t kTrainInstanceLimit = 1u << 30;
inline constexpr uint32_t kScheduleBins       = 256;

// Wave T3-A 32x16 super-tile geometry (128 thr/WG = 4 x 32-lane 16x8 sub-tiles with 2x2 coarsening).
inline constexpr uint32_t kTrainSuperTileWidth  = 32;
inline constexpr uint32_t kTrainSuperTileHeight = 16;
inline constexpr uint32_t kTrainSubTileWidth    = 16;
inline constexpr uint32_t kTrainSubTileHeight   = 8;
inline constexpr uint32_t kTrainSubTileShift    = 28;
inline constexpr uint32_t kTrainSplatIndexMask  = (1u << kTrainSubTileShift) - 1u;

// ---- Math & differentiable raster constants ----
inline constexpr float kTrainSqrtHalfLog2E = 0.849321800288019f;
inline constexpr float kTrainTwoLn2        = 1.3862943611198906f;
inline constexpr float kTrainTwoLn2Sq      = 0.9609060278364028f;
inline constexpr float kTrainShC0          = 0.28209479177387814f;
inline constexpr float kTrainMinAlpha      = 1.0f / 255.0f;
inline constexpr float kTrainMaxAlpha      = 0.99f;
inline constexpr float kTrainStopT         = 0.0001f;
inline constexpr float kTrainEwaEps        = 0.3f;
inline constexpr float kTrainDepthScale    = 10.0f;

// ---- Parameter & Adam strides ----
inline constexpr uint32_t kShRestCoeffs     = 15;
inline constexpr uint32_t kShRestFloats     = 45;
inline constexpr uint32_t kShRestStride     = 48;                // 192 B (12 x float4) per splat
inline constexpr uint32_t kAdamGeomWords    = 12;                // 11 packed (m, sqrt(v)) + word 11 = splatStep
inline constexpr uint32_t kAdamShRestUint2s = 15;                // 15 x uint2(pack(mR,mG), pack(mB,sqrtV))
inline constexpr float    kTrainMomentScale = 8192.0f;           // Exact 2^13 FP16 moment scale (mirrors TRAIN_MOMENT_SCALE)
inline constexpr uint32_t kGrad2DStride     = 12;                // 12 x int32 (48 B) per splat
inline constexpr float    kDefaultGradScale = 4194304.0f;        // 2^22
inline constexpr float    kDefaultTileClamp = 4.0f;

// ---- Fixed-point grad2D field indices ----
inline constexpr uint32_t kGrad2DRgbR     = 0;
inline constexpr uint32_t kGrad2DRgbG     = 1;
inline constexpr uint32_t kGrad2DRgbB     = 2;
inline constexpr uint32_t kGrad2DOpacity  = 3;
inline constexpr uint32_t kGrad2DMu       = 4;
inline constexpr uint32_t kGrad2DMv       = 5;
inline constexpr uint32_t kGrad2DAu       = 6;
inline constexpr uint32_t kGrad2DAy       = 7;
inline constexpr uint32_t kGrad2DMuu      = 8;
inline constexpr uint32_t kGrad2DMuv      = 9;
inline constexpr uint32_t kGrad2DMvv      = 10;
inline constexpr uint32_t kGrad2DTileHits = 11;

// ---- Bit flags ----
inline constexpr uint32_t kTrainFlagPosR    = 1u << 0;
inline constexpr uint32_t kTrainFlagPosG    = 1u << 1;
inline constexpr uint32_t kTrainFlagPosB    = 1u << 2;
inline constexpr uint32_t kTrainFlagVisible = 1u << 3;

inline constexpr uint32_t kTrainPreFlagUncappedT = 1u << 0;

inline constexpr uint32_t kTrainLossFlagSsim = 1u << 0;
inline constexpr uint32_t kTrainLossFlagL2   = 1u << 1;

inline constexpr uint32_t kTrainBwdFlagSkipAdam     = 1u << 0;
inline constexpr uint32_t kTrainBwdFlagAccumDensify = 1u << 1;
inline constexpr uint32_t kTrainBwdFlagEnableReg    = 1u << 2;
inline constexpr uint32_t kTrainBwdFlagDumpGrads    = 1u << 3;

inline constexpr uint32_t kTrainDensifyFlagAbsGrad   = 1u << 0;
inline constexpr uint32_t kTrainDensifyFlagAdamPrune = 1u << 1;

// ---- GPU struct mirrors (16-byte aligned, exact match with TrainTypes.slang) ----

struct alignas(16) TrainGaussian2D
{
	float    screenPos[2];
	float    s;
	float    w;
	float    t;
	float    opacity;
	float    alphaScale;
	uint32_t flags;
	float    colorDepth[4];        // xyz = clamped RGB, w = linear depth
};
static_assert(sizeof(TrainGaussian2D) == 48);
static_assert(offsetof(TrainGaussian2D, s) == 8);
static_assert(offsetof(TrainGaussian2D, t) == 16);
static_assert(offsetof(TrainGaussian2D, alphaScale) == 24);
static_assert(offsetof(TrainGaussian2D, flags) == 28);
static_assert(offsetof(TrainGaussian2D, colorDepth) == 32);
static_assert(std::is_trivially_copyable_v<TrainGaussian2D> && std::is_standard_layout_v<TrainGaussian2D>);

struct alignas(16) TrainParamGrad
{
	float dPosOpacity[4];
	float dLogScale[4];
	float dQuat[4];
	float dShDC[4];
	float dShRest[48];
};
static_assert(sizeof(TrainParamGrad) == 256);
static_assert(offsetof(TrainParamGrad, dLogScale) == 16);
static_assert(offsetof(TrainParamGrad, dQuat) == 32);
static_assert(offsetof(TrainParamGrad, dShDC) == 48);
static_assert(offsetof(TrainParamGrad, dShRest) == 64);
static_assert(std::is_trivially_copyable_v<TrainParamGrad> && std::is_standard_layout_v<TrainParamGrad>);

struct alignas(16) TrainPreprocessRoot
{
	rojoRHI::Addr posOpacity;
	rojoRHI::Addr logScale;
	rojoRHI::Addr quat;
	rojoRHI::Addr shDC;
	rojoRHI::Addr shRest;
	rojoRHI::Addr gaussians;
	rojoRHI::Addr pairs;
	rojoRHI::Addr counter;
	uint32_t      splatCount;
	uint32_t      capacity;
	uint32_t      activeShDegree;
	uint32_t      depthBits;
	float         view[16];
	float         projection[16];
	float         cameraPos[4];
	float         viewport[2];
	float         focal[2];
	uint32_t      tileCount[2];
	uint32_t      enableSplatFilter;
	float         alphaCullThreshold;
	float         maxSplatRadius;
	float         depthScale;
	float         minLogScale;
	float         maxLogScale;
	float         compactBoxMult;
	uint32_t      preFlags;
	uint32_t      pad0 = 0;
	uint32_t      pad1 = 0;
};
static_assert(sizeof(TrainPreprocessRoot) == 288);
static_assert(offsetof(TrainPreprocessRoot, splatCount) == 64);
static_assert(offsetof(TrainPreprocessRoot, view) == 80);
static_assert(offsetof(TrainPreprocessRoot, projection) == 144);
static_assert(offsetof(TrainPreprocessRoot, cameraPos) == 208);
static_assert(offsetof(TrainPreprocessRoot, viewport) == 224);
static_assert(offsetof(TrainPreprocessRoot, focal) == 232);
static_assert(offsetof(TrainPreprocessRoot, tileCount) == 240);
static_assert(offsetof(TrainPreprocessRoot, enableSplatFilter) == 248);
static_assert(offsetof(TrainPreprocessRoot, minLogScale) == 264);
static_assert(offsetof(TrainPreprocessRoot, compactBoxMult) == 272);
static_assert(offsetof(TrainPreprocessRoot, preFlags) == 276);
static_assert(std::is_trivially_copyable_v<TrainPreprocessRoot> && std::is_standard_layout_v<TrainPreprocessRoot>);

struct alignas(16) TrainInstanceArgsRoot
{
	rojoRHI::Addr counter;
	rojoRHI::Addr count;
	rojoRHI::Addr groups;
	uint32_t      capacity;
	uint32_t      pad0 = 0;
};
static_assert(sizeof(TrainInstanceArgsRoot) == 32);
static_assert(offsetof(TrainInstanceArgsRoot, capacity) == 24);
static_assert(std::is_trivially_copyable_v<TrainInstanceArgsRoot> && std::is_standard_layout_v<TrainInstanceArgsRoot>);

struct alignas(16) TrainRangesRoot
{
	rojoRHI::Addr sortedPairs;
	rojoRHI::Addr sortedSplats;
	rojoRHI::Addr count;
	rojoRHI::Addr ranges;
	uint32_t      tileCount;
	uint32_t      depthBits;
	uint32_t      pad0 = 0;
	uint32_t      pad1 = 0;
};
static_assert(sizeof(TrainRangesRoot) == 48);
static_assert(offsetof(TrainRangesRoot, tileCount) == 32);
static_assert(std::is_trivially_copyable_v<TrainRangesRoot> && std::is_standard_layout_v<TrainRangesRoot>);

struct alignas(16) TrainTileScheduleRoot
{
	rojoRHI::Addr ranges;
	rojoRHI::Addr histogram;
	rojoRHI::Addr tileOrder;
	rojoRHI::Addr tileArgs;
	uint32_t      tileCount;
	uint32_t      pad[3] = {};
};
static_assert(sizeof(TrainTileScheduleRoot) == 48);
static_assert(offsetof(TrainTileScheduleRoot, tileCount) == 32);

struct alignas(16) TrainForwardRoot
{
	rojoRHI::Addr gaussians;
	rojoRHI::Addr sortedSplats;
	rojoRHI::Addr tileRanges;
	rojoRHI::Addr tileOrder;
	rojoRHI::Addr tileArgs;
	rojoRHI::Addr outColor;
	rojoRHI::Addr pixelLastContrib;
	uint32_t      size[2];
	float         bgColor[4];
	uint32_t      tilesX;
	uint32_t      tilesY;
	uint32_t      flags;
	uint32_t      pad0 = 0;
};
static_assert(sizeof(TrainForwardRoot) == 96);
static_assert(offsetof(TrainForwardRoot, size) == 56);
static_assert(offsetof(TrainForwardRoot, bgColor) == 64);
static_assert(offsetof(TrainForwardRoot, tilesX) == 80);
static_assert(std::is_trivially_copyable_v<TrainForwardRoot> && std::is_standard_layout_v<TrainForwardRoot>);

struct alignas(16) TrainLossRoot
{
	rojoRHI::Addr predColor;
	rojoRHI::Addr gtImage;
	rojoRHI::Addr dL_dPixels;
	rojoRHI::Addr tileLoss;
	rojoRHI::Addr totalLoss;
	uint32_t      width;
	uint32_t      height;
	uint32_t      tileCount;
	uint32_t      lossFlags;
	float         lambdaL1;
	float         lambdaSsim;
	float         lambdaL2;
	float         invPixelCount;
	float         ssimC1;
	float         ssimC2;
};
static_assert(sizeof(TrainLossRoot) == 80);
static_assert(offsetof(TrainLossRoot, width) == 40);
static_assert(offsetof(TrainLossRoot, lambdaL1) == 56);
static_assert(offsetof(TrainLossRoot, ssimC1) == 72);
static_assert(std::is_trivially_copyable_v<TrainLossRoot> && std::is_standard_layout_v<TrainLossRoot>);

struct alignas(16) TrainBackwardTileRoot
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
	uint32_t      size[2];
	float         bgColor[4];
	uint32_t      tilesX;
	float         gradScale;
	float         tileGradClamp;
	uint32_t      flags;
};
static_assert(sizeof(TrainBackwardTileRoot) == 112);
static_assert(offsetof(TrainBackwardTileRoot, grad2D) == 64);
static_assert(offsetof(TrainBackwardTileRoot, size) == 72);
static_assert(offsetof(TrainBackwardTileRoot, bgColor) == 80);
static_assert(offsetof(TrainBackwardTileRoot, tilesX) == 96);
static_assert(offsetof(TrainBackwardTileRoot, gradScale) == 100);
static_assert(std::is_trivially_copyable_v<TrainBackwardTileRoot> && std::is_standard_layout_v<TrainBackwardTileRoot>);

struct alignas(16) TrainBackwardStepRoot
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
	float         view[16];
	float         cameraPos[4];
	float         viewport[2];
	float         focal[2];
	uint32_t      splatCount;
	uint32_t      activeShDegree;
	uint32_t      enableSplatFilter;
	uint32_t      flags;
	float         invGradScale;
	float         lrPos;
	float         lrOpacity;
	float         lrScale;
	float         lrQuat;
	float         lrShDC;
	float         lrShRest;
	float         beta1;
	float         beta2;
	float         eps;
	float         opacityRegWeight;
	float         scaleRegWeight;
	float         minLogScale;
	float         maxLogScale;
	float         ndcGradScaleX;
	float         ndcGradScaleY;
	uint32_t      globalStep;
	float         flatScaleRegWeight = 0.0f;
	float         flatScaleMin       = 0.0f;
	uint32_t      pad2               = 0;
};
static_assert(sizeof(TrainBackwardStepRoot) == 288);
static_assert(offsetof(TrainBackwardStepRoot, debugGrads) == 88);
static_assert(offsetof(TrainBackwardStepRoot, view) == 96);
static_assert(offsetof(TrainBackwardStepRoot, cameraPos) == 160);
static_assert(offsetof(TrainBackwardStepRoot, viewport) == 176);
static_assert(offsetof(TrainBackwardStepRoot, focal) == 184);
static_assert(offsetof(TrainBackwardStepRoot, splatCount) == 192);
static_assert(offsetof(TrainBackwardStepRoot, invGradScale) == 208);
static_assert(offsetof(TrainBackwardStepRoot, globalStep) == 272);
static_assert(offsetof(TrainBackwardStepRoot, flatScaleRegWeight) == 276);
static_assert(offsetof(TrainBackwardStepRoot, flatScaleMin) == 280);
static_assert(std::is_trivially_copyable_v<TrainBackwardStepRoot> && std::is_standard_layout_v<TrainBackwardStepRoot>);

struct alignas(16) TrainDensifyRoot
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
	uint32_t      splatCount;
	uint32_t      capacity;
	uint32_t      targetPruneCount;
	uint32_t      passShift;
	float         gradThreshold;
	float         splitScaleThreshold;
	float         minOpacityLogit;
	float         maxLogScale;
	float         opacityDecay;
	float         splitShrinkLog;
	uint32_t      prngSeed;
	uint32_t      modeFlags;
	uint32_t      pad0 = 0;
	uint32_t      pad1 = 0;
};
static_assert(sizeof(TrainDensifyRoot) == 176);
static_assert(offsetof(TrainDensifyRoot, histogram) == 112);
static_assert(offsetof(TrainDensifyRoot, splatCount) == 120);
static_assert(offsetof(TrainDensifyRoot, gradThreshold) == 136);
static_assert(offsetof(TrainDensifyRoot, modeFlags) == 164);
static_assert(std::is_trivially_copyable_v<TrainDensifyRoot> && std::is_standard_layout_v<TrainDensifyRoot>);

struct alignas(16) TrainConvertGtRoot
{
	rojoRHI::Addr srcBuffer;
	rojoRHI::Addr dstBuffer;
	float         bgColor[4];
	uint32_t      srcTexture;
	uint32_t      srcWidth;
	uint32_t      srcHeight;
	uint32_t      dstWidth;
	uint32_t      dstHeight;
	uint32_t      pad0 = 0;
	uint32_t      pad1 = 0;
	uint32_t      pad2 = 0;
};
static_assert(sizeof(TrainConvertGtRoot) == 64);
static_assert(offsetof(TrainConvertGtRoot, bgColor) == 16);
static_assert(offsetof(TrainConvertGtRoot, srcTexture) == 32);
static_assert(offsetof(TrainConvertGtRoot, dstHeight) == 48);
static_assert(std::is_trivially_copyable_v<TrainConvertGtRoot> && std::is_standard_layout_v<TrainConvertGtRoot>);

struct alignas(16) TrainAdamTestRoot
{
	rojoRHI::Addr params;
	rojoRHI::Addr grads;
	rojoRHI::Addr moments;
	uint32_t      count;
	uint32_t      mode;
	float         lr;
	float         beta1;
	float         beta2;
	float         eps;
	float         invBiasCorr1;
	float         invSqrtBiasCorr2;
	uint32_t      pad0 = 0;
	uint32_t      pad1 = 0;
};
static_assert(sizeof(TrainAdamTestRoot) == 64);
static_assert(offsetof(TrainAdamTestRoot, count) == 24);
static_assert(offsetof(TrainAdamTestRoot, lr) == 32);
static_assert(std::is_trivially_copyable_v<TrainAdamTestRoot> && std::is_standard_layout_v<TrainAdamTestRoot>);

struct alignas(16) TrainMortonRoot
{
	rojoRHI::Addr posOpacity;
	rojoRHI::Addr pairs;
	rojoRHI::Addr countBuf;
	rojoRHI::Addr boundsBuf;
	rojoRHI::Addr dataBuf;
	rojoRHI::Addr scratchBuf;
	uint32_t      splatCount;
	uint32_t      strideU32;
	uint32_t      chunkOffsetU32;
	uint32_t      chunkWordsU32;
};
static_assert(sizeof(TrainMortonRoot) == 64);
static_assert(offsetof(TrainMortonRoot, dataBuf) == 32);
static_assert(offsetof(TrainMortonRoot, splatCount) == 48);
static_assert(offsetof(TrainMortonRoot, chunkWordsU32) == 60);
static_assert(std::is_trivially_copyable_v<TrainMortonRoot> && std::is_standard_layout_v<TrainMortonRoot>);

// ---- Host-side training camera, dataset, hyperparameters & metrics ----

// Camera layout identical to SplatFrame / TrainPreprocessRoot (column-major matrices, -Z forward, +Y up clip).
struct TrainCamera
{
	float    view[16]       = {};
	float    projection[16] = {};
	float    cameraPos[4]   = {};
	uint32_t width          = 0;
	uint32_t height         = 0;
	float    focal[2]       = {};

	// Scales width, height, and focal length cleanly for 1/2x or 1/4x progressive mip levels.
	TrainCamera Scaled(uint32_t dstWidth, uint32_t dstHeight) const
	{
		TrainCamera out = *this;
		if (width > 0 && height > 0)
		{
			out.focal[0] = focal[0] * (static_cast<float>(dstWidth) / static_cast<float>(width));
			out.focal[1] = focal[1] * (static_cast<float>(dstHeight) / static_cast<float>(height));
		}
		out.width  = dstWidth;
		out.height = dstHeight;
		return out;
	}

	// Converts into a SplatFrame compatible with ComputeRaster::Rasterize (Track A synthetic GT capture).
	SplatFrame ToSplatFrame(uint32_t enableFilter = 1, float maxRadius = 2048.0f) const
	{
		SplatFrame frame{};
		std::memcpy(frame.view, view, sizeof(view));
		std::memcpy(frame.projection, projection, sizeof(projection));
		std::memcpy(frame.cameraPos, cameraPos, sizeof(cameraPos));
		frame.viewport[0]        = static_cast<float>(width);
		frame.viewport[1]        = static_cast<float>(height);
		frame.focal[0]           = focal[0];
		frame.focal[1]           = focal[1];
		frame.splatScale         = 1.0f;
		frame.alphaCullThreshold = kTrainMinAlpha;
		frame.maxSplatRadius     = maxRadius;
		frame.enableSplatFilter  = enableFilter;
		frame.screenRotation[0]  = 1.0f;
		frame.screenRotation[3]  = 1.0f;
		frame.basisViewport[0]   = width > 0 ? 1.0f / static_cast<float>(width) : 0.0f;
		frame.basisViewport[1]   = height > 0 ? 1.0f / static_cast<float>(height) : 0.0f;
		frame.inverseFocalAdj    = 1.0f;
		frame.sortAscending      = 1;
		frame.shLodPixels        = 0.0f;
		return frame;
	}
};

struct TrainView
{
	TrainCamera camera;
	uint32_t    imageIndex = 0;        // Slot index inside gtMipBuffers[mip]
};

// Non-owning view of GPU GT images (1x, 1/2x, 1/4x mips) passed into Trainer (Track A or Track B).
struct TrainDatasetView
{
	std::span<const TrainView>     trainViews;
	std::span<const TrainView>     evalViews;
	std::array<rojoRHI::Buffer, 3> gtMipBuffers{};        // 0 = 1x, 1 = 1/2x, 2 = 1/4x (packed RGBA8 uint[])
	std::array<uint32_t, 3>        mipWidths{};
	std::array<uint32_t, 3>        mipHeights{};
	float                          sceneExtent = 1.0f;
	float                          bgColor[3]  = {0.0f, 0.0f, 0.0f};

	uint64_t ViewByteOffset(uint32_t imageIndex, uint32_t mipLevel = 0) const
	{
		return uint64_t(imageIndex) * uint64_t(mipWidths[mipLevel]) * uint64_t(mipHeights[mipLevel]) * sizeof(uint32_t);
	}
};

// CPU-side unconstrained FP32 splat parameters for TrainBuffers upload / readback / PLY export.
struct TrainInitData
{
	std::vector<float> posOpacity;        // 4 floats/splat: x, y, z, opacityLogit
	std::vector<float> logScale;          // 4 floats/splat: sx, sy, sz, 0
	std::vector<float> quat;              // 4 floats/splat: x, y, z, w
	std::vector<float> shDC;              // 4 floats/splat: dcR, dcG, dcB, 0
	std::vector<float> shRest;            // kShRestStride (48) floats/splat: [coeff * 3 + ch]
	uint32_t           count = 0;
};

struct TrainForwardParams
{
	uint32_t activeShDegree     = 0;
	uint32_t enableSplatFilter  = 1;
	float    alphaCullThreshold = kTrainMinAlpha;
	float    maxSplatRadius     = 2048.0f;
	float    minLogScale        = -12.0f;
	float    maxLogScale        = 4.0f;
	float    bgColor[3]         = {0.0f, 0.0f, 0.0f};
	float    compactBoxMult     = 1.0f;         // 1.0 = exact/eval/FD; < 1.0 (e.g. 0.75) tightens train tile binning
	bool     uncappedEllipseT   = true;         // True for FD/eval; training steps can cap t <= 8.0
	bool     emitScopes         = false;        // Optional per-pass GPU scopes (ProfileOneStep only)
};

struct TrainLossParams
{
	float lambdaL1   = 0.8f;
	float lambdaSsim = 0.2f;
	float lambdaL2   = 0.0f;
	float ssimC1     = 0.0001f;        // 0.01^2
	float ssimC2     = 0.0009f;        // 0.03^2
	bool  enableSsim = true;
	bool  enableL2   = false;
};

struct TrainStepParams
{
	uint32_t globalStep         = 1;
	uint32_t activeShDegree     = 0;
	uint32_t enableSplatFilter  = 1;
	float    bgColor[3]         = {0.0f, 0.0f, 0.0f};
	float    gradScale          = kDefaultGradScale;
	float    tileGradClamp      = kDefaultTileClamp;
	float    lrPos              = 0.00016f;
	float    lrOpacity          = 0.05f;
	float    lrScale            = 0.005f;
	float    lrQuat             = 0.001f;
	float    lrShDC             = 0.0025f;
	float    lrShRest           = 0.000125f;
	float    beta1              = 0.6f;           // InstantGS fast beta1
	float    beta2              = 0.9985f;        // InstantGS fast beta2
	float    eps                = 1e-8f;
	float    opacityRegWeight   = 0.0f;
	float    scaleRegWeight     = 0.0f;
	float    flatScaleRegWeight = 0.0f;
	float    flatScaleMin       = 0.0f;
	float    minLogScale        = -12.0f;
	float    maxLogScale        = 4.0f;
	float    compactBoxMult     = 1.0f;
	bool     skipAdam           = false;        // True for finite-diff gradient dump tests
	bool     dumpDebugGrads     = false;        // Writes raw analytical grads to buffers.DebugGrads()
	bool     accumDensify       = true;
	bool     enableReg          = false;
	bool     emitScopes         = false;
	uint32_t mipLevel           = 0;        // Progressive resolution level (2=1/4x, 1=1/2x, 0=1x)
};

struct TrainDensifyParams
{
	float    gradThreshold       = 0.0004f;
	float    splitScaleThreshold = 0.01f;          // Fraction of sceneExtent
	float    minOpacityLogit     = -5.293f;        // logit(0.005)
	float    maxLogScale         = 4.0f;
	float    opacityDecay        = 0.9f;
	float    splitShrinkLog      = 0.4700036f;        // log(1.6)
	float    pruneFraction       = 0.05f;             // Fraction of splats pruned via quantile
	uint32_t prngSeed            = 1;
	bool     useAbsGrad          = true;
	bool     useAdamPruneScore   = true;
};

struct TrainHyperParams
{
	float    lrPosInit              = 0.00016f;         // Multiplied by sceneExtent
	float    lrPosFinal             = 0.000005f;        // Multiplied by sceneExtent (InstantGS fast schedule)
	float    lrOpacity              = 0.05f;
	float    lrScale                = 0.025f;        // Exponentially decays to lrScaleFinal
	float    lrScaleFinal           = 0.006f;
	float    lrQuat                 = 0.004f;        // Exponentially decays to lrQuatFinal
	float    lrQuatFinal            = 0.001f;
	float    lrShDC                 = 0.0025f;
	float    lrShRest               = 0.0005f;
	float    beta1                  = 0.6f;
	float    beta2                  = 0.9985f;
	float    eps                    = 1e-8f;
	float    lambdaL1               = 0.8f;
	float    lambdaSsim             = 0.2f;
	float    lambdaL2               = 4.0f;          // InstantGS-inspired MSE term accelerates convergence & PSNR
	float    opacityRegWeight       = 0.0f;          // Default off: early entropy reg kills initial opacity=0.2 splats
	float    lateOpacityRegWeight   = 0.002f;        // Windowed late-stage binary-entropy opacity reg (Wave T3-C)
	float    scaleRegWeight         = 1e-7f;         // InstantGS 1e-7 scale reg (active only during densify window)
	float    flatScaleRegWeight     = 0.0f;          // Flat-surfel L1 shortest-axis scale regularization (--flat-reg)
	float    flatScaleStartFraction = 0.5f;          // Enable flat-surfel reg in final (1 - frac) of steps
	float    compactBoxMult         = 0.75f;         // Training ellipse-vs-tile binning multiplier (1.0 for eval/FD)
	uint32_t enableMortonReorder    = 1u;            // Post-densify/prune zero-VRAM GPU 30-bit Morton reorder (Wave T3-C)
	uint32_t shDegreeMax            = 3;
	uint32_t shWarmupInterval       = 0;              // 0 = proportional auto-schedule (15% / 35% / 55% of totalSteps)
	uint32_t progressiveResStep1    = 0;              // 0 = proportional auto-schedule (15% at 1/4x, 35% at 1/2x)
	uint32_t progressiveResStep2    = 0;              // 0 = proportional auto-schedule (65% at full 1x)
	uint32_t densifyStartStep       = 0;              // 0 = proportional auto-schedule (6% of totalSteps, min 40)
	uint32_t densifyStopStep        = 0;              // 0 = proportional auto-schedule (75% of totalSteps)
	uint32_t densifyInterval        = 0;              // 0 = proportional auto-schedule (max(20, totalSteps/20))
	uint32_t opacityDecayStep       = 0;              // 0 = gentle auto-schedule (30% & 60% of totalSteps)
	float    densifyGradThresh      = 0.0010f;        // Calibrated for InstantGS absGrad + fused L1/SSIM/L2 loss
	float    splitScaleFraction     = 0.01f;
	float    pruneFraction          = 0.15f;        // Applied at 2 quantile-prune milestones (50% & 75% of totalSteps)
	float    opacityDecay           = 0.9f;
	bool     enableDensify          = true;
	bool     enableProgressiveRes   = true;
	bool     enableSsim             = true;
	bool     enableSplatFilter      = true;
};

struct TrainConfig
{
	uint32_t         maxSplats      = 400000;
	uint32_t         totalSteps     = 3000;
	uint32_t         stepsPerBatch  = 16;        // GPU steps recorded per CommandList submit
	uint32_t         tilesPerSplat  = 6;
	uint32_t         seed           = 42;
	bool             forceNoWaveOps = false;
	TrainHyperParams hyper;
};

struct TrainLossMetrics
{
	float totalLoss = 0.0f;
	float l1Loss    = 0.0f;
	float ssimLoss  = 0.0f;
	float mse       = 0.0f;
	float psnr      = 0.0f;

	static float MseToPsnr(float mseVal)
	{
		return mseVal > 1e-10f ? -10.0f * std::log10(mseVal) : 100.0f;
	}
};

struct TrainMetrics
{
	uint32_t         step           = 0;
	uint32_t         activeSplats   = 0;
	uint32_t         activeShDegree = 0;
	uint32_t         mipLevel       = 0;
	TrainLossMetrics loss;
	double           msPerStep = 0.0;
};

struct TrainEvalMetrics
{
	float    meanPsnr      = 0.0f;
	float    meanTotalLoss = 0.0f;
	float    meanL1Loss    = 0.0f;
	float    meanSsimLoss  = 0.0f;
	uint32_t viewCount     = 0;
};

struct TrainPerPassTimings
{
	double   preprocessMs   = 0.0;
	double   sortMs         = 0.0;
	double   tileRangesMs   = 0.0;
	double   forwardMs      = 0.0;
	double   lossMs         = 0.0;
	double   backwardTileMs = 0.0;
	double   backwardStepMs = 0.0;
	double   totalMs        = 0.0;
	uint32_t activePairs    = 0;
	uint32_t activeTiles    = 0;
	bool     usingWallClock = false;
};

}        // namespace msplat::rojo::train
