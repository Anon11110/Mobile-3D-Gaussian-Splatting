#include "synthetic_dataset.h"

#include "RojoShaders.h"
#include "compute_raster.h"
#include "splat_scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <msplat/engine/dataset/colmap_loader.h>
#include <msplat/engine/splat/splat_math.h>
#include <numeric>
#include <span>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr float kDefaultInitOpacityLogit = -1.386294361f;        // logit(0.2), matching InstantGS pcd_init_opacity
constexpr float kGoldenAngle             = 2.399963229728653f;
constexpr float kTwoPi                   = 6.283185307179586f;

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kComputeToCopy{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead};

uint64_t SplitMix64(uint64_t &state)
{
	uint64_t z = (state += 0x9E3779B97F4A7C15ull);
	z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
	z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
	return z ^ (z >> 31);
}

float Uniform01(uint64_t &state)
{
	return static_cast<float>((SplitMix64(state) >> 40) * (1.0 / 16777216.0));
}

float Normal01(uint64_t &state)
{
	const float u1 = std::max(Uniform01(state), 1e-7f);
	const float u2 = Uniform01(state);
	return std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPi * u2);
}

uint32_t DivUp(uint32_t n, uint32_t d)
{
	return (n + d - 1u) / d;
}

Result<Buffer> CreateGtBuffer(Device &device, uint64_t bytes, const char *label,
                              std::span<const std::byte> initial = {})
{
	const uint64_t maxBytes = device.capabilities().limits.maxBufferSize;
	if (bytes > maxBytes)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported,
		                             std::format("{} ({} bytes) exceeds device maxBufferSize ({} bytes)",
		                                         label, bytes, maxBytes)});
	}
	return device.createBuffer({.size = bytes, .usage = BufferUsage::ShaderWrite, .label = label}, initial);
}

Result<void> RecordMipDownsample(Device &device, CommandList &list, Pipeline downsamplePipe,
                                 const std::array<Buffer, 3>   &mipBuffers,
                                 const std::array<uint32_t, 3> &mipWidths,
                                 const std::array<uint32_t, 3> &mipHeights,
                                 uint32_t                       numViews)
{
	for (uint32_t level = 1; level < 3; ++level)
	{
		list.barrier(std::array{kComputeToCompute});
		const uint32_t srcW = mipWidths[level - 1];
		const uint32_t srcH = mipHeights[level - 1];
		const uint32_t dstW = mipWidths[level];
		const uint32_t dstH = mipHeights[level];
		const uint32_t gx   = DivUp(dstW, kTrainTileWidth);
		const uint32_t gy   = DivUp(dstH, kTrainTileHeight);

		list.setPipeline(downsamplePipe);
		for (uint32_t i = 0; i < numViews; ++i)
		{
			if (i > 0)
			{
				// RojoRHI tracks declared ShaderWrite access at whole-buffer granularity.
				list.barrier(std::array{kComputeToCompute});
			}
			const uint64_t srcOff = uint64_t(i) * srcW * srcH * sizeof(uint32_t);
			const uint64_t dstOff = uint64_t(i) * dstW * dstH * sizeof(uint32_t);
			list.pushRoot(TrainConvertGtRoot{
			    .srcBuffer = device.address(mipBuffers[level - 1], srcOff),
			    .dstBuffer = device.address(mipBuffers[level], dstOff),
			    .srcWidth  = srcW,
			    .srcHeight = srcH,
			    .dstWidth  = dstW,
			    .dstHeight = dstH});
			list.declareAccess(std::array{
			    ResourceAccess{.buffer = mipBuffers[level - 1], .stage = Stage::ComputeShader, .access = Access::ShaderRead},
			    ResourceAccess{.buffer = mipBuffers[level], .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
			list.dispatch(gx, gy, 1);
		}
	}
	return {};
}

float PercentileVal(std::vector<float> &vals, float p)
{
	if (vals.empty())
	{
		return 0.0f;
	}
	const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::lround(p * float(vals.size() - 1))));
	std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(idx), vals.end());
	return vals[idx];
}

struct HeroOrbitBounds
{
	math::vec3 center{};
	float      framingRadius = 1.0f;
	float      orbitDist     = 2.0f;
	float      sceneExtent   = 1.0f;
	bool       isUnbounded   = false;
};

// Detects bounded objects (e.g. flowers_1) vs unbounded 360 scenes (e.g. bonsai_30000, truck_30000) via the
// dense small-scale opaque hero core, so default cameras orbit around the subject rather than behind room walls.
HeroOrbitBounds ComputeHeroOrbitBounds(const engine::SplatSoA &splats, const SyntheticDatasetConfig &config)
{
	HeroOrbitBounds out{};
	engine::ComputeRobustSceneBounds(splats, out.center, out.framingRadius);

	const uint32_t n = splats.numSplats;
	if (n >= 512)
	{
		std::vector<uint32_t> opaqueIdx;
		std::vector<float>    maxLogScales;
		opaqueIdx.reserve(n);
		maxLogScales.reserve(n);
		for (uint32_t i = 0; i < n; ++i)
		{
			const float x = splats.posX[i], y = splats.posY[i], z = splats.posZ[i];
			const float s = std::max({splats.scaleX[i], splats.scaleY[i], splats.scaleZ[i]});
			const float o = splats.opacity[i];
			if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && std::isfinite(s) && std::isfinite(o) && o > -1.386f)
			{
				opaqueIdx.push_back(i);
				maxLogScales.push_back(s);
			}
		}

		if (opaqueIdx.size() >= 128)
		{
			std::vector<float> scalesCopy = maxLogScales;
			const float        sCut       = PercentileVal(scalesCopy, 0.25f);

			std::vector<float> cx, cy, cz;
			cx.reserve(opaqueIdx.size() / 4 + 16);
			cy.reserve(opaqueIdx.size() / 4 + 16);
			cz.reserve(opaqueIdx.size() / 4 + 16);
			for (size_t k = 0; k < opaqueIdx.size(); ++k)
			{
				if (maxLogScales[k] <= sCut)
				{
					const uint32_t i = opaqueIdx[k];
					cx.push_back(splats.posX[i]);
					cy.push_back(splats.posY[i]);
					cz.push_back(splats.posZ[i]);
				}
			}

			if (cx.size() >= 32)
			{
				const math::vec3   coreCenter(PercentileVal(cx, 0.50f), PercentileVal(cy, 0.50f), PercentileVal(cz, 0.50f));
				std::vector<float> coreDists;
				coreDists.reserve(cx.size());
				for (size_t k = 0; k < cx.size(); ++k)
				{
					const float dx = cx[k] - coreCenter.x;
					const float dy = cy[k] - coreCenter.y;
					const float dz = cz[k] - coreCenter.z;
					coreDists.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
				}
				const float coreR50 = std::max(PercentileVal(coreDists, 0.50f), 1e-3f);

				std::vector<float> allDists;
				allDists.reserve(opaqueIdx.size());
				for (uint32_t i : opaqueIdx)
				{
					const float dx = splats.posX[i] - coreCenter.x;
					const float dy = splats.posY[i] - coreCenter.y;
					const float dz = splats.posZ[i] - coreCenter.z;
					allDists.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
				}
				const float allR95 = PercentileVal(allDists, 0.95f);

				if (allR95 / coreR50 > 3.0f)
				{
					out.isUnbounded   = true;
					out.center        = coreCenter;
					out.framingRadius = std::max(coreR50 * 0.90f, 0.25f);
				}
			}
		}
	}

	if (config.hasOrbitTarget)
	{
		out.center = math::vec3(config.orbitTarget[0], config.orbitTarget[1], config.orbitTarget[2]);
	}

	const float aspect     = static_cast<float>(config.width) / static_cast<float>(config.height);
	const float fovYRad    = glm::radians(config.fovYDegrees);
	const float halfFovY   = 0.5f * fovYRad;
	const float halfFovX   = std::atan(std::tan(halfFovY) * aspect);
	const float halfMinFov = std::max(std::min(halfFovY, halfFovX), 0.1f);

	if (config.orbitRadius > 0.0f)
	{
		out.orbitDist     = std::max(config.orbitRadius, 0.25f);
		out.framingRadius = out.orbitDist * std::sin(halfMinFov) / 1.15f;
	}
	else
	{
		const float margin = out.isUnbounded ? 1.05f : 1.15f;
		out.orbitDist      = std::max((out.framingRadius / std::sin(halfMinFov)) * margin, 0.25f);
	}

	out.sceneExtent = (out.isUnbounded || config.orbitRadius > 0.0f) ? std::max(out.orbitDist * 0.85f, 0.5f) : std::max(out.framingRadius, 0.1f);
	return out;
}

std::vector<TrainCamera> GenerateOrbitCameras(const HeroOrbitBounds &bounds, const SyntheticDatasetConfig &config)
{
	const float aspect    = static_cast<float>(config.width) / static_cast<float>(config.height);
	const float fovYRad   = glm::radians(config.fovYDegrees);
	const float dist      = bounds.orbitDist;
	const float nearPlane = 0.1f;
	const float farPlane  = std::max(dist * 40.0f, 200.0f);

	const glm::mat4 proj   = glm::perspectiveRH_ZO(fovYRad, aspect, nearPlane, farPlane);
	const float     upSign = config.flipOrbitUp ? -1.0f : 1.0f;

	std::vector<TrainCamera> cameras;
	cameras.reserve(config.numViews);
	for (uint32_t i = 0; i < config.numViews; ++i)
	{
		const float t       = config.numViews == 1 ? 0.5f : (static_cast<float>(i) + 0.5f) / static_cast<float>(config.numViews);
		const float sinElev = bounds.isUnbounded ? (0.14f + 0.46f * t) * upSign : (-0.15f + 0.95f * t) * upSign;
		const float cosElev = std::sqrt(std::max(1.0f - sinElev * sinElev, 0.0f));
		const float az      = kGoldenAngle * static_cast<float>(i);

		const math::vec3 dir(cosElev * std::cos(az), sinElev, cosElev * std::sin(az));
		const math::vec3 eye  = bounds.center + dir * dist;
		const math::vec3 up   = (std::abs(dir.y) > 0.98f) ? math::vec3(0.0f, 0.0f, 1.0f) : math::vec3(0.0f, upSign, 0.0f);
		const glm::mat4  view = glm::lookAt(eye, bounds.center, up);

		TrainCamera cam{};
		std::memcpy(cam.view, &view[0][0], sizeof(cam.view));
		std::memcpy(cam.projection, &proj[0][0], sizeof(cam.projection));
		cam.cameraPos[0] = eye.x;
		cam.cameraPos[1] = eye.y;
		cam.cameraPos[2] = eye.z;
		cam.cameraPos[3] = 1.0f;
		cam.width        = config.width;
		cam.height       = config.height;
		cam.focal[0]     = proj[0][0] * static_cast<float>(config.width) * 0.5f;
		cam.focal[1]     = proj[1][1] * static_cast<float>(config.height) * 0.5f;
		cameras.push_back(cam);
	}
	return cameras;
}

engine::SplatSoA BuildSparseInitSoA(const engine::SplatSoA &sceneSplats, const HeroOrbitBounds &bounds,
                                    const SyntheticDatasetConfig &config)
{
	const uint32_t total = sceneSplats.numSplats;
	const uint32_t count = std::min(config.initPointCount > 0 ? config.initPointCount : total, total);

	uint64_t              rng = (uint64_t(config.seed) << 1) | 1ull;
	std::vector<uint32_t> chosen;
	chosen.reserve(count);

	auto shufflePrefix = [&](std::vector<uint32_t> &pool, uint32_t take) {
		const uint32_t k = std::min<uint32_t>(take, static_cast<uint32_t>(pool.size()));
		for (uint32_t i = 0; i < k; ++i)
		{
			const uint32_t j = i + static_cast<uint32_t>(SplitMix64(rng) % uint64_t(pool.size() - i));
			std::swap(pool[i], pool[j]);
			chosen.push_back(pool[i]);
		}
	};

	if (bounds.isUnbounded || config.hasOrbitTarget || config.orbitRadius > 0.0f)
	{
		// Concentrate 75% of initial points inside the observed hero neighborhood and 25% in outer background.
		const float           nearRadSq = (bounds.orbitDist * 2.5f) * (bounds.orbitDist * 2.5f);
		std::vector<uint32_t> nearPool, farPool;
		nearPool.reserve(total / 2);
		farPool.reserve(total / 2);
		for (uint32_t i = 0; i < total; ++i)
		{
			const float dx = sceneSplats.posX[i] - bounds.center.x;
			const float dy = sceneSplats.posY[i] - bounds.center.y;
			const float dz = sceneSplats.posZ[i] - bounds.center.z;
			if (dx * dx + dy * dy + dz * dz <= nearRadSq)
			{
				nearPool.push_back(i);
			}
			else
			{
				farPool.push_back(i);
			}
		}
		const uint32_t wantNear = std::min<uint32_t>((count * 3u) / 4u, static_cast<uint32_t>(nearPool.size()));
		const uint32_t wantFar  = std::min<uint32_t>(count - wantNear, static_cast<uint32_t>(farPool.size()));
		const uint32_t extra    = count - wantNear - wantFar;
		shufflePrefix(nearPool, wantNear + extra);
		shufflePrefix(farPool, wantFar);
	}
	else
	{
		std::vector<uint32_t> indices(total);
		std::iota(indices.begin(), indices.end(), 0u);
		shufflePrefix(indices, count);
	}

	engine::SplatSoA init;
	const uint32_t   actualCount = static_cast<uint32_t>(chosen.size());
	init.Resize(actualCount, 45);
	std::fill(init.fRest.begin(), init.fRest.end(), 0.0f);

	const float jitterSigma = std::max(config.initJitter, 0.0f) * bounds.framingRadius;
	for (uint32_t i = 0; i < actualCount; ++i)
	{
		const uint32_t src = chosen[i];
		const float    jx  = jitterSigma > 0.0f ? Normal01(rng) * jitterSigma : 0.0f;
		const float    jy  = jitterSigma > 0.0f ? Normal01(rng) * jitterSigma : 0.0f;
		const float    jz  = jitterSigma > 0.0f ? Normal01(rng) * jitterSigma : 0.0f;

		init.posX[i]    = sceneSplats.posX[src] + jx;
		init.posY[i]    = sceneSplats.posY[src] + jy;
		init.posZ[i]    = sceneSplats.posZ[src] + jz;
		init.opacity[i] = kDefaultInitOpacityLogit;
		init.rotX[i]    = 1.0f;        // w
		init.rotY[i]    = 0.0f;        // x
		init.rotZ[i]    = 0.0f;        // y
		init.rotW[i]    = 0.0f;        // z

		const math::vec3 rgb = engine::ComputeSHDegree0Color(sceneSplats.fDc0[src], sceneSplats.fDc1[src], sceneSplats.fDc2[src]);
		init.fDc0[i]         = (rgb.x - 0.5f) / engine::SH_C0;
		init.fDc1[i]         = (rgb.y - 0.5f) / engine::SH_C0;
		init.fDc2[i]         = (rgb.z - 0.5f) / engine::SH_C0;
	}
	engine::InitializeSplatScalesFrom3NN(init);
	return init;
}

}        // namespace

TrainInitData SplatSoAToTrainInitData(const engine::SplatSoA &splats)
{
	TrainInitData  out;
	const uint32_t n = splats.numSplats;
	out.count        = n;
	out.posOpacity.resize(size_t(n) * 4);
	out.logScale.resize(size_t(n) * 4);
	out.quat.resize(size_t(n) * 4);
	out.shDC.resize(size_t(n) * 4);
	out.shRest.assign(size_t(n) * kShRestStride, 0.0f);

	const uint32_t perSplat   = splats.shCoeffsPerSplat;
	const uint32_t perChannel = std::min(perSplat / 3u, kShRestCoeffs);

	for (uint32_t i = 0; i < n; ++i)
	{
		out.posOpacity[size_t(i) * 4 + 0] = splats.posX[i];
		out.posOpacity[size_t(i) * 4 + 1] = splats.posY[i];
		out.posOpacity[size_t(i) * 4 + 2] = splats.posZ[i];
		out.posOpacity[size_t(i) * 4 + 3] = splats.opacity[i];

		out.logScale[size_t(i) * 4 + 0] = splats.scaleX[i];
		out.logScale[size_t(i) * 4 + 1] = splats.scaleY[i];
		out.logScale[size_t(i) * 4 + 2] = splats.scaleZ[i];
		out.logScale[size_t(i) * 4 + 3] = 0.0f;

		// SplatSoA stores rot=(w,x,y,z) as (rotX,rotY,rotZ,rotW); TrainInitData stores quat=(x,y,z,w).
		out.quat[size_t(i) * 4 + 0] = splats.rotY[i];
		out.quat[size_t(i) * 4 + 1] = splats.rotZ[i];
		out.quat[size_t(i) * 4 + 2] = splats.rotW[i];
		out.quat[size_t(i) * 4 + 3] = splats.rotX[i];

		out.shDC[size_t(i) * 4 + 0] = splats.fDc0[i];
		out.shDC[size_t(i) * 4 + 1] = splats.fDc1[i];
		out.shDC[size_t(i) * 4 + 2] = splats.fDc2[i];
		out.shDC[size_t(i) * 4 + 3] = 0.0f;

		if (perChannel > 0)
		{
			const uint32_t srcPerCh = perSplat / 3u;
			const float   *src      = splats.fRest.data() + size_t(i) * perSplat;
			float         *dst      = out.shRest.data() + size_t(i) * kShRestStride;
			for (uint32_t c = 0; c < perChannel; ++c)
			{
				dst[c * 3 + 0] = src[0 * srcPerCh + c];
				dst[c * 3 + 1] = src[1 * srcPerCh + c];
				dst[c * 3 + 2] = src[2 * srcPerCh + c];
			}
		}
	}
	return out;
}

engine::SplatSoA TrainInitDataToSplatSoA(const TrainInitData &init, uint32_t shDegree)
{
	uint32_t perChannel = 0;
	if (shDegree == 1)
	{
		perChannel = 3;
	}
	else if (shDegree == 2)
	{
		perChannel = 8;
	}
	else if (shDegree >= 3)
	{
		perChannel = 15;
	}

	engine::SplatSoA out;
	out.Resize(init.count, perChannel * 3);
	std::fill(out.fRest.begin(), out.fRest.end(), 0.0f);

	for (uint32_t i = 0; i < init.count; ++i)
	{
		out.posX[i]    = init.posOpacity[size_t(i) * 4 + 0];
		out.posY[i]    = init.posOpacity[size_t(i) * 4 + 1];
		out.posZ[i]    = init.posOpacity[size_t(i) * 4 + 2];
		out.opacity[i] = init.posOpacity[size_t(i) * 4 + 3];

		out.scaleX[i] = init.logScale[size_t(i) * 4 + 0];
		out.scaleY[i] = init.logScale[size_t(i) * 4 + 1];
		out.scaleZ[i] = init.logScale[size_t(i) * 4 + 2];

		// TrainInitData stores quat=(x,y,z,w); SplatSoA stores rot=(w,x,y,z) as (rotX,rotY,rotZ,rotW).
		out.rotX[i] = init.quat[size_t(i) * 4 + 3];
		out.rotY[i] = init.quat[size_t(i) * 4 + 0];
		out.rotZ[i] = init.quat[size_t(i) * 4 + 1];
		out.rotW[i] = init.quat[size_t(i) * 4 + 2];

		out.fDc0[i] = init.shDC[size_t(i) * 4 + 0];
		out.fDc1[i] = init.shDC[size_t(i) * 4 + 1];
		out.fDc2[i] = init.shDC[size_t(i) * 4 + 2];

		if (perChannel > 0 && init.shRest.size() >= size_t(i + 1) * kShRestStride)
		{
			const float *src = init.shRest.data() + size_t(i) * kShRestStride;
			float       *dst = out.fRest.data() + size_t(i) * out.shCoeffsPerSplat;
			for (uint32_t c = 0; c < perChannel; ++c)
			{
				dst[0 * perChannel + c] = src[c * 3 + 0];
				dst[1 * perChannel + c] = src[c * 3 + 1];
				dst[2 * perChannel + c] = src[c * 3 + 2];
			}
		}
	}
	return out;
}

Result<SyntheticDataset> SyntheticDataset::Create(Device &device, const engine::SplatSoA &sceneSplats,
                                                  const SyntheticDatasetConfig &config)
{
	if (sceneSplats.empty() || config.width == 0 || config.height == 0 || config.numViews == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "SyntheticDataset: scene splats, dimensions, and numViews must be non-zero"});
	}

	const HeroOrbitBounds          bounds  = ComputeHeroOrbitBounds(sceneSplats, config);
	const std::vector<TrainCamera> cameras = GenerateOrbitCameras(bounds, config);
	const engine::SplatSoA         initSoa = BuildSparseInitSoA(sceneSplats, bounds, config);

	SyntheticDataset dataset;
	dataset.m_sceneExtent = bounds.sceneExtent;
	dataset.m_bgColor[0]  = config.bgColor[0];
	dataset.m_bgColor[1]  = config.bgColor[1];
	dataset.m_bgColor[2]  = config.bgColor[2];
	dataset.m_initData    = SplatSoAToTrainInitData(initSoa);

	dataset.m_mipWidths  = {config.width, std::max(1u, config.width / 2u), std::max(1u, std::max(1u, config.width / 2u) / 2u)};
	dataset.m_mipHeights = {config.height, std::max(1u, config.height / 2u), std::max(1u, std::max(1u, config.height / 2u) / 2u)};

	for (uint32_t i = 0; i < config.numViews; ++i)
	{
		const TrainView tv{.camera = cameras[i], .imageIndex = i};
		const bool      isEval = (config.evalEvery > 0 && config.numViews > 1 && ((i % config.evalEvery) == (config.evalEvery - 1)));
		if (isEval)
		{
			dataset.m_evalViews.push_back(tv);
		}
		else
		{
			dataset.m_trainViews.push_back(tv);
		}
	}

	for (uint32_t level = 0; level < 3; ++level)
	{
		const uint64_t bytes = uint64_t(config.numViews) * dataset.m_mipWidths[level] * dataset.m_mipHeights[level] * sizeof(uint32_t);
		const char    *label = level == 0 ? "gt mip0" : (level == 1 ? "gt mip1" : "gt mip2");
		Result<Buffer> buf   = CreateGtBuffer(device, bytes, label);
		if (!buf)
		{
			dataset.Destroy(device);
			return std::unexpected(buf.error());
		}
		dataset.m_gtMipBuffers[level] = *buf;
		dataset.m_gpuBytes += bytes;
	}

	Result<ShaderLibrary> lib = device.loadShaderLibrary(embedded::kTrainConvertGtLibrary, "train convert gt");
	if (!lib)
	{
		dataset.Destroy(device);
		return std::unexpected(lib.error());
	}
	Result<Pipeline> convertPipe    = device.createPipeline(ComputePipelineDesc{.compute = {*lib, "trainConvertGtTexture"}, .label = "trainConvertGtTexture"});
	Result<Pipeline> downsamplePipe = device.createPipeline(ComputePipelineDesc{.compute = {*lib, "trainDownsampleGtBox"}, .label = "trainDownsampleGtBox"});
	device.destroy(*lib);
	if (!convertPipe || !downsamplePipe)
	{
		if (convertPipe)
		{
			device.destroy(*convertPipe);
		}
		if (downsamplePipe)
		{
			device.destroy(*downsamplePipe);
		}
		dataset.Destroy(device);
		return std::unexpected((!convertPipe ? convertPipe : downsamplePipe).error());
	}

	Result<SplatScene> scene = SplatScene::Create(device, sceneSplats);
	if (!scene)
	{
		device.destroy(*convertPipe);
		device.destroy(*downsamplePipe);
		dataset.Destroy(device);
		return std::unexpected(scene.error());
	}

	Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, sceneSplats.numSplats, {.tilesPerSplat = 16});
	if (!raster)
	{
		scene->Destroy(device);
		device.destroy(*convertPipe);
		device.destroy(*downsamplePipe);
		dataset.Destroy(device);
		return std::unexpected(raster.error());
	}

	const Extent2D extent{.width = config.width, .height = config.height};
	if (Result<void> resized = raster->Resize(device, extent); !resized)
	{
		raster->Destroy(device);
		scene->Destroy(device);
		device.destroy(*convertPipe);
		device.destroy(*downsamplePipe);
		dataset.Destroy(device);
		return std::unexpected(resized.error());
	}

	Result<Fence> fence = device.createFence(0, "synthetic dataset");
	if (!fence)
	{
		raster->Destroy(device);
		scene->Destroy(device);
		device.destroy(*convertPipe);
		device.destroy(*downsamplePipe);
		dataset.Destroy(device);
		return std::unexpected(fence.error());
	}

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "synthetic gt capture");

	const uint32_t gx = DivUp(config.width, kTrainTileWidth);
	const uint32_t gy = DivUp(config.height, kTrainTileHeight);
	for (uint32_t i = 0; i < config.numViews; ++i)
	{
		const SplatFrame frame = cameras[i].ToSplatFrame(1, 2048.0f);
		raster->Rasterize(device, list, scene->Inputs(list), frame);

		// Keep ComputeShader in srcStage (Metal 4 reads cleared zeros if only FragmentShader is named);
		// keep srcAccess = None for clean Vulkan synchronization2 read chaining.
		const std::array toComputeRead{TextureBarrier{
		    .texture   = raster->OutputTexture(),
		    .srcStage  = Stage::ComputeShader | Stage::FragmentShader,
		    .srcAccess = Access::None,
		    .dstStage  = Stage::ComputeShader,
		    .dstAccess = Access::ShaderRead,
		    .oldLayout = Layout::ShaderRead,
		    .newLayout = Layout::ShaderRead}};
		list.barrier({}, {}, toComputeRead);

		const uint64_t dstOff = uint64_t(i) * config.width * config.height * sizeof(uint32_t);
		list.setPipeline(*convertPipe);
		list.pushRoot(TrainConvertGtRoot{
		    .dstBuffer  = device.address(dataset.m_gtMipBuffers[0], dstOff),
		    .bgColor    = {config.bgColor[0], config.bgColor[1], config.bgColor[2], 1.0f},
		    .srcTexture = static_cast<uint32_t>(raster->OutputSampledView()),
		    .srcWidth   = config.width,
		    .srcHeight  = config.height,
		    .dstWidth   = config.width,
		    .dstHeight  = config.height});
		list.declareAccess(std::array{
		    ResourceAccess{.texture = raster->OutputTexture(), .stage = Stage::ComputeShader, .access = Access::ShaderRead},
		    ResourceAccess{.buffer = dataset.m_gtMipBuffers[0], .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
		list.dispatch(gx, gy, 1);
	}

	(void) RecordMipDownsample(device, list, *downsamplePipe, dataset.m_gtMipBuffers, dataset.m_mipWidths, dataset.m_mipHeights, config.numViews);

	list.end();
	const std::array signal{FenceValue{*fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.wait({*fence, 1}, UINT64_MAX);
	device.endFrame();

	device.destroy(*fence);
	raster->Destroy(device);
	scene->Destroy(device);
	device.destroy(*convertPipe);
	device.destroy(*downsamplePipe);
	return dataset;
}

Result<SyntheticDataset> SyntheticDataset::FromColmap(Device &device, const engine::ColmapDataset &colmap,
                                                      uint32_t evalEvery, const float bgColor[3])
{
	const uint32_t numViews = static_cast<uint32_t>(colmap.images.size());
	if (numViews == 0 || colmap.width == 0 || colmap.height == 0 || colmap.sparsePoints.empty())
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "SyntheticDataset::FromColmap: images and sparse points must be non-empty"});
	}

	SyntheticDataset dataset;
	dataset.m_sceneExtent = std::max(colmap.sceneExtent, 0.1f);
	if (bgColor)
	{
		dataset.m_bgColor[0] = bgColor[0];
		dataset.m_bgColor[1] = bgColor[1];
		dataset.m_bgColor[2] = bgColor[2];
	}
	dataset.m_initData   = SplatSoAToTrainInitData(colmap.sparsePoints);
	dataset.m_mipWidths  = {colmap.width, std::max(1u, colmap.width / 2u), std::max(1u, std::max(1u, colmap.width / 2u) / 2u)};
	dataset.m_mipHeights = {colmap.height, std::max(1u, colmap.height / 2u), std::max(1u, std::max(1u, colmap.height / 2u) / 2u)};

	const size_t          pixelsPerView = size_t(colmap.width) * size_t(colmap.height);
	std::vector<uint32_t> packed(size_t(numViews) * pixelsPerView, 0xFF000000u);

	for (uint32_t i = 0; i < numViews; ++i)
	{
		const engine::ColmapImage &img = colmap.images[i];
		TrainCamera                cam{};
		std::memcpy(cam.view, img.view, sizeof(cam.view));
		std::memcpy(cam.projection, img.projection, sizeof(cam.projection));
		std::memcpy(cam.cameraPos, img.cameraPos, sizeof(cam.cameraPos));
		cam.width    = img.width;
		cam.height   = img.height;
		cam.focal[0] = img.focal[0];
		cam.focal[1] = img.focal[1];

		if (img.pixelsRgba8.size() == pixelsPerView)
		{
			std::memcpy(packed.data() + size_t(i) * pixelsPerView, img.pixelsRgba8.data(), pixelsPerView * sizeof(uint32_t));
		}

		const TrainView tv{.camera = cam, .imageIndex = i};
		const bool      isEval = (evalEvery > 0 && numViews > 1 && ((i % evalEvery) == (evalEvery - 1)));
		if (isEval)
		{
			dataset.m_evalViews.push_back(tv);
		}
		else
		{
			dataset.m_trainViews.push_back(tv);
		}
	}

	const uint64_t mip0Bytes = uint64_t(packed.size()) * sizeof(uint32_t);
	Result<Buffer> gt0       = CreateGtBuffer(device, mip0Bytes, "colmap gt mip0", std::as_bytes(std::span(packed)));
	if (!gt0)
	{
		return std::unexpected(gt0.error());
	}
	dataset.m_gtMipBuffers[0] = *gt0;
	dataset.m_gpuBytes += mip0Bytes;

	for (uint32_t level = 1; level < 3; ++level)
	{
		const uint64_t bytes = uint64_t(numViews) * dataset.m_mipWidths[level] * dataset.m_mipHeights[level] * sizeof(uint32_t);
		Result<Buffer> buf   = CreateGtBuffer(device, bytes, level == 1 ? "colmap gt mip1" : "colmap gt mip2");
		if (!buf)
		{
			dataset.Destroy(device);
			return std::unexpected(buf.error());
		}
		dataset.m_gtMipBuffers[level] = *buf;
		dataset.m_gpuBytes += bytes;
	}

	Result<ShaderLibrary> lib = device.loadShaderLibrary(embedded::kTrainConvertGtLibrary, "train convert gt");
	if (!lib)
	{
		dataset.Destroy(device);
		return std::unexpected(lib.error());
	}
	Result<Pipeline> downsamplePipe = device.createPipeline(ComputePipelineDesc{.compute = {*lib, "trainDownsampleGtBox"}, .label = "trainDownsampleGtBox"});
	device.destroy(*lib);
	if (!downsamplePipe)
	{
		dataset.Destroy(device);
		return std::unexpected(downsamplePipe.error());
	}

	Result<Fence> fence = device.createFence(0, "colmap mips");
	if (!fence)
	{
		device.destroy(*downsamplePipe);
		dataset.Destroy(device);
		return std::unexpected(fence.error());
	}

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "colmap gt mips");
	(void) RecordMipDownsample(device, list, *downsamplePipe, dataset.m_gtMipBuffers, dataset.m_mipWidths, dataset.m_mipHeights, numViews);
	list.end();
	const std::array signal{FenceValue{*fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.wait({*fence, 1}, UINT64_MAX);
	device.endFrame();

	device.destroy(*fence);
	device.destroy(*downsamplePipe);
	return dataset;
}

Result<std::vector<uint32_t>> SyntheticDataset::ReadbackGtView(Device &device, uint32_t imageIndex,
                                                               uint32_t mipLevel) const
{
	if (mipLevel >= 3 || m_gtMipBuffers[mipLevel].bits == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "ReadbackGtView: invalid mip level"});
	}
	const uint32_t w     = m_mipWidths[mipLevel];
	const uint32_t h     = m_mipHeights[mipLevel];
	const uint64_t bytes = uint64_t(w) * uint64_t(h) * sizeof(uint32_t);
	const uint64_t off   = uint64_t(imageIndex) * bytes;

	Result<Buffer> readback = device.createBuffer({.size = bytes, .memory = Memory::Readback, .label = "gt view readback"});
	if (!readback)
	{
		return std::unexpected(readback.error());
	}
	Result<Fence> fence = device.createFence(0, "gt readback");
	if (!fence)
	{
		device.destroy(*readback);
		return std::unexpected(fence.error());
	}

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "gt view readback");
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(m_gtMipBuffers[mipLevel], off, *readback, 0, bytes);
	list.end();
	const std::array signal{FenceValue{*fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.wait({*fence, 1}, UINT64_MAX);
	device.endFrame();

	std::vector<uint32_t> pixels(size_t(w) * size_t(h));
	std::memcpy(pixels.data(), device.cpuPointer(*readback), bytes);
	device.destroy(*fence);
	device.destroy(*readback);
	return pixels;
}

void SyntheticDataset::Destroy(Device &device)
{
	for (Buffer &buf : m_gtMipBuffers)
	{
		if (buf.bits != 0)
		{
			device.destroy(buf);
			buf = {};
		}
	}
	m_gpuBytes = 0;
}

TrainDatasetView SyntheticDataset::AsDatasetView() const
{
	TrainDatasetView view{};
	view.trainViews   = m_trainViews;
	view.evalViews    = m_evalViews;
	view.gtMipBuffers = m_gtMipBuffers;
	view.mipWidths    = m_mipWidths;
	view.mipHeights   = m_mipHeights;
	view.sceneExtent  = m_sceneExtent;
	view.bgColor[0]   = m_bgColor[0];
	view.bgColor[1]   = m_bgColor[1];
	view.bgColor[2]   = m_bgColor[2];
	return view;
}

}        // namespace msplat::rojo::train
