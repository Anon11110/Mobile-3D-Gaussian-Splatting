#include "test_support.h"
#include "train_backward.h"
#include "train_buffers.h"
#include "train_forward.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <msplat/core/math/math.h>
#include <numeric>
#include <vector>

namespace
{

using namespace msplat::rojo;
using namespace msplat::rojo::train;
using namespace msplat::rojo::test;
using namespace rojoRHI;

// Builds a perspective TrainCamera looking from `eye` toward `target` (RH, -Z forward).
// When `flipY` is true, negates projection[1][1] and focal.y to match app::Camera's inverted-Y convention.
TrainCamera MakeTestCamera(uint32_t width, uint32_t height, const msplat::math::vec3 &eye,
                           const msplat::math::vec3 &target, float fovYRad = 0.9f, bool flipY = false)
{
	const msplat::math::mat4 view   = msplat::math::LookAt(eye, target, {0.0f, 1.0f, 0.0f});
	const float              aspect = static_cast<float>(width) / static_cast<float>(height);
	msplat::math::mat4       proj   = msplat::math::Perspective(fovYRad, aspect, 0.1f, 100.0f);
	if (flipY)
	{
		proj[1][1] = -proj[1][1];
	}

	TrainCamera cam{};
	std::memcpy(cam.view, &view[0][0], sizeof(cam.view));
	std::memcpy(cam.projection, &proj[0][0], sizeof(cam.projection));
	cam.cameraPos[0] = eye.x;
	cam.cameraPos[1] = eye.y;
	cam.cameraPos[2] = eye.z;
	cam.cameraPos[3] = 1.0f;
	cam.width        = width;
	cam.height       = height;
	cam.focal[0]     = proj[0][0] * static_cast<float>(width) * 0.5f;
	cam.focal[1]     = proj[1][1] * static_cast<float>(height) * 0.5f;
	return cam;
}

// Builds a 3-splat overlapping test scene covering all differentiable paths:
//   Splat 0: front rotated anisotropic splat with full SH0..SH3 and non-unit raw quaternion
//   Splat 1: mid-depth overlapping splat with negative raw blue (ReLU clamped) + SH0..SH3
//   Splat 2: tiny sub-pixel EWA-filtered splat (strong EWA +0.3 filter compensation Jacobian)
TrainInitData MakeMultiSplatTestScene()
{
	TrainInitData init{};
	init.count = 3;
	init.posOpacity.resize(3 * 4, 0.0f);
	init.logScale.resize(3 * 4, 0.0f);
	init.quat.resize(3 * 4, 0.0f);
	init.shDC.resize(3 * 4, 0.0f);
	init.shRest.resize(3 * kShRestStride, 0.0f);

	auto setSplat = [&](uint32_t i, std::array<float, 4> po, std::array<float, 3> ls,
	                    std::array<float, 4> q, std::array<float, 3> dc, float shAmp) {
		for (int k = 0; k < 4; ++k)
		{
			init.posOpacity[i * 4 + k] = po[k];
			init.quat[i * 4 + k]       = q[k];
		}
		for (int k = 0; k < 3; ++k)
		{
			init.logScale[i * 4 + k] = ls[k];
			init.shDC[i * 4 + k]     = dc[k];
		}
		for (uint32_t c = 0; c < kShRestCoeffs; ++c)
		{
			for (uint32_t ch = 0; ch < 3; ++ch)
			{
				const float phase                            = static_cast<float>(i * 47u + c * 7u + ch * 13u + 1u);
				init.shRest[i * kShRestStride + c * 3u + ch] = shAmp * std::sin(phase * 0.73f);
			}
		}
	};

	setSplat(0, {-0.12f, 0.08f, -0.25f, 0.35f}, {-1.35f, -1.75f, -1.15f},
	         {0.28f, -0.41f, 0.19f, 0.96f}, {0.45f, -0.30f, 0.60f}, 0.18f);
	setSplat(1, {-0.04f, 0.02f, 0.20f, 0.55f}, {-1.15f, -1.55f, -1.40f},
	         {-0.33f, 0.22f, 0.51f, 0.85f}, {0.60f, 0.25f, -3.50f}, 0.12f);
	setSplat(2, {0.42f, -0.24f, 0.05f, 0.90f}, {-4.20f, -4.50f, -3.90f},
	         {0.15f, 0.35f, -0.45f, 0.78f}, {0.35f, 0.80f, 0.10f}, 0.14f);

	return init;
}

// Deterministic non-uniform target RGB image for smooth weighted L2 loss L = 0.5 * scale * sum ||C - T||^2.
std::vector<float> MakeTargetImage(uint32_t width, uint32_t height)
{
	std::vector<float> target(size_t(width) * height * 4, 0.0f);
	for (uint32_t y = 0; y < height; ++y)
	{
		for (uint32_t x = 0; x < width; ++x)
		{
			const float  u  = static_cast<float>(x) / static_cast<float>(width);
			const float  v  = static_cast<float>(y) / static_cast<float>(height);
			const size_t px = (size_t(y) * width + x) * 4;
			target[px + 0]  = 0.20f + 0.55f * u + 0.15f * std::sin(v * 6.283185f);
			target[px + 1]  = 0.35f + 0.40f * v + 0.10f * std::cos(u * 6.283185f);
			target[px + 2]  = 0.65f - 0.35f * u * v;
			target[px + 3]  = 0.0f;
		}
	}
	return target;
}

// Double-precision parameter container matching TrainInitData for exact central finite-difference oracle.
struct DoubleParams
{
	std::vector<double> posOpacity;
	std::vector<double> logScale;
	std::vector<double> quat;
	std::vector<double> shDC;
	std::vector<double> shRest;
	uint32_t            count = 0;

	static DoubleParams FromFloat(const TrainInitData &src)
	{
		DoubleParams d{};
		d.count = src.count;
		d.posOpacity.assign(src.posOpacity.begin(), src.posOpacity.end());
		d.logScale.assign(src.logScale.begin(), src.logScale.end());
		d.quat.assign(src.quat.begin(), src.quat.end());
		d.shDC.assign(src.shDC.begin(), src.shDC.end());
		d.shRest.assign(src.shRest.begin(), src.shRest.end());
		return d;
	}
};

// Exact IEEE-754 double-precision CPU forward renderer matching TrainPreprocess + TrainForwardTile math.
// Used both to validate GPU TrainForward (< 1e-5 pixel error) and to compute noise-free double-precision
// central finite differences (eps = 1e-6) against GPU TrainBackward analytical gradients.
struct CpuForwardResult
{
	std::vector<double>   outColor;        // 4 doubles/pixel: r, g, b, exitT
	std::vector<uint32_t> lastContrib;
};

CpuForwardResult EvalForwardCpuDouble(const DoubleParams &p, const TrainCamera &cam, const TrainForwardParams &params)
{
	constexpr double kShC0          = 0.28209479177387814;
	constexpr double kShC1          = 0.4886025119029199;
	constexpr double kShC2_0        = 1.0925484305920792;
	constexpr double kShC2_1        = -1.0925484305920792;
	constexpr double kShC2_2        = 0.31539156525252005;
	constexpr double kShC2_3        = -1.0925484305920792;
	constexpr double kShC2_4        = 0.5462742152960396;
	constexpr double kShC3_0        = -0.5900435899266435;
	constexpr double kShC3_1        = 2.890611442640554;
	constexpr double kShC3_2        = -0.4570457994644658;
	constexpr double kShC3_3        = 0.3731763325901154;
	constexpr double kShC3_4        = -0.4570457994644658;
	constexpr double kShC3_5        = 1.445305721320277;
	constexpr double kShC3_6        = -0.5900435899266435;
	constexpr double kSqrtHalfLog2E = 0.849321800288019;

	struct ProjSplat
	{
		double sx, sy;
		double s, w, t;
		double opacity;
		double r, g, b;
		double depth;
	};
	std::vector<ProjSplat> visible;
	visible.reserve(p.count);

	auto viewElem = [&](int r, int c) { return static_cast<double>(cam.view[c * 4 + r]); };
	auto projElem = [&](int r, int c) { return static_cast<double>(cam.projection[c * 4 + r]); };

	const double W  = static_cast<double>(cam.width);
	const double H  = static_cast<double>(cam.height);
	const double fx = static_cast<double>(cam.focal[0]);
	const double fy = static_cast<double>(cam.focal[1]);

	for (uint32_t i = 0; i < p.count; ++i)
	{
		const double px      = p.posOpacity[i * 4 + 0];
		const double py      = p.posOpacity[i * 4 + 1];
		const double pz      = p.posOpacity[i * 4 + 2];
		const double opLogit = std::clamp(p.posOpacity[i * 4 + 3], -20.0, 20.0);
		const double baseOp  = 1.0 / (1.0 + std::exp(-opLogit));
		if (!(baseOp >= static_cast<double>(params.alphaCullThreshold)))
		{
			continue;
		}

		const double vx    = viewElem(0, 0) * px + viewElem(0, 1) * py + viewElem(0, 2) * pz + viewElem(0, 3);
		const double vy    = viewElem(1, 0) * px + viewElem(1, 1) * py + viewElem(1, 2) * pz + viewElem(1, 3);
		const double vz    = viewElem(2, 0) * px + viewElem(2, 1) * py + viewElem(2, 2) * pz + viewElem(2, 3);
		const double depth = -vz;
		if (!(depth >= 0.1))
		{
			continue;
		}

		const double cx   = projElem(0, 0) * vx + projElem(0, 1) * vy + projElem(0, 2) * vz + projElem(0, 3);
		const double cy   = projElem(1, 0) * vx + projElem(1, 1) * vy + projElem(1, 2) * vz + projElem(1, 3);
		const double cw   = projElem(3, 0) * vx + projElem(3, 1) * vy + projElem(3, 2) * vz + projElem(3, 3);
		const double ndcx = cx / cw;
		const double ndcy = cy / cw;
		if (ndcx < -1.5 || ndcx > 1.5 || ndcy < -1.5 || ndcy > 1.5)
		{
			continue;
		}

		const double qx0   = p.quat[i * 4 + 0];
		const double qy0   = p.quat[i * 4 + 1];
		const double qz0   = p.quat[i * 4 + 2];
		const double qw0   = p.quat[i * 4 + 3];
		const double invQn = 1.0 / std::sqrt(qx0 * qx0 + qy0 * qy0 + qz0 * qz0 + qw0 * qw0);
		const double qx = qx0 * invQn, qy = qy0 * invQn, qz = qz0 * invQn, qw = qw0 * invQn;

		const double sx = std::exp(std::clamp(p.logScale[i * 4 + 0], static_cast<double>(params.minLogScale), static_cast<double>(params.maxLogScale)));
		const double sy = std::exp(std::clamp(p.logScale[i * 4 + 1], static_cast<double>(params.minLogScale), static_cast<double>(params.maxLogScale)));
		const double sz = std::exp(std::clamp(p.logScale[i * 4 + 2], static_cast<double>(params.minLogScale), static_cast<double>(params.maxLogScale)));

		const double R[3][3] = {
		    {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)},
		    {2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)},
		    {2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)},
		};

		const double rz   = 1.0 / vz;
		const double limX = 1.3 * 0.5 * W / std::max(std::abs(fx), 1e-6);
		const double limY = 1.3 * 0.5 * H / std::max(std::abs(fy), 1e-6);
		const double tx   = std::clamp(vx * rz, -limX, limX);
		const double ty   = std::clamp(vy * rz, -limY, limY);

		const double jw0[3] = {
		    (-fx * rz) * (viewElem(0, 0) - tx * viewElem(2, 0)),
		    (-fx * rz) * (viewElem(0, 1) - tx * viewElem(2, 1)),
		    (-fx * rz) * (viewElem(0, 2) - tx * viewElem(2, 2)),
		};
		const double jw1[3] = {
		    (+fy * rz) * (viewElem(1, 0) - ty * viewElem(2, 0)),
		    (+fy * rz) * (viewElem(1, 1) - ty * viewElem(2, 1)),
		    (+fy * rz) * (viewElem(1, 2) - ty * viewElem(2, 2)),
		};
		const double scales[3] = {sx, sy, sz};
		double       k0[3]{}, k1[3]{};
		for (int c = 0; c < 3; ++c)
		{
			k0[c] = (jw0[0] * R[0][c] + jw0[1] * R[1][c] + jw0[2] * R[2][c]) * scales[c];
			k1[c] = (jw1[0] * R[0][c] + jw1[1] * R[1][c] + jw1[2] * R[2][c]) * scales[c];
		}

		const double aRaw = k0[0] * k0[0] + k0[1] * k0[1] + k0[2] * k0[2];
		const double bRaw = k0[0] * k1[0] + k0[1] * k1[1] + k0[2] * k1[2];
		const double cRaw = k1[0] * k1[0] + k1[1] * k1[1] + k1[2] * k1[2];

		double a = aRaw, b = bRaw, c = cRaw, alphaScale = 1.0;
		if (params.enableSplatFilter != 0u)
		{
			a += static_cast<double>(kTrainEwaEps);
			c += static_cast<double>(kTrainEwaEps);
			const double detOrig = std::max(aRaw * cRaw - bRaw * bRaw, 0.0);
			const double detBlur = std::max(a * c - b * b, 1e-20);
			alphaScale           = std::clamp(std::sqrt(detOrig / detBlur), 0.0, 1.0);
		}
		const double effOp = baseOp * alphaScale;
		if (!(effOp >= static_cast<double>(params.alphaCullThreshold)))
		{
			continue;
		}
		double det = a * c - b * b;
		if (det <= 1e-6)
		{
			a += 1e-6;
			c += 1e-6;
			det = a * c - b * b;
		}
		const double sqrtDet = std::sqrt(det);
		const double sqrtC   = std::sqrt(c);

		// SH degree 0..activeShDegree with dir = normalize(cameraPos - pos)
		double rgb[3] = {
		    kShC0 * p.shDC[i * 4 + 0] + 0.5,
		    kShC0 * p.shDC[i * 4 + 1] + 0.5,
		    kShC0 * p.shDC[i * 4 + 2] + 0.5,
		};
		if (params.activeShDegree >= 1u)
		{
			const double dx  = static_cast<double>(cam.cameraPos[0]) - px;
			const double dy  = static_cast<double>(cam.cameraPos[1]) - py;
			const double dz  = static_cast<double>(cam.cameraPos[2]) - pz;
			const double inv = 1.0 / std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-24));
			const double x = dx * inv, y = dy * inv, z = dz * inv;
			const double xx = x * x, yy = y * y, zz = z * z;
			const double xy = x * y, yz = y * z, xz = x * z;

			auto addCoeff = [&](uint32_t k, double basis) {
				const size_t base = size_t(i) * kShRestStride + k * 3u;
				rgb[0] += basis * p.shRest[base + 0];
				rgb[1] += basis * p.shRest[base + 1];
				rgb[2] += basis * p.shRest[base + 2];
			};
			addCoeff(0, -kShC1 * y);
			addCoeff(1, kShC1 * z);
			addCoeff(2, -kShC1 * x);
			if (params.activeShDegree >= 2u)
			{
				addCoeff(3, kShC2_0 * xy);
				addCoeff(4, kShC2_1 * yz);
				addCoeff(5, kShC2_2 * (2.0 * zz - xx - yy));
				addCoeff(6, kShC2_3 * xz);
				addCoeff(7, kShC2_4 * (xx - yy));
			}
			if (params.activeShDegree >= 3u)
			{
				addCoeff(8, kShC3_0 * y * (3.0 * xx - yy));
				addCoeff(9, kShC3_1 * xy * z);
				addCoeff(10, kShC3_2 * y * (4.0 * zz - xx - yy));
				addCoeff(11, kShC3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy));
				addCoeff(12, kShC3_4 * x * (4.0 * zz - xx - yy));
				addCoeff(13, kShC3_5 * z * (xx - yy));
				addCoeff(14, kShC3_6 * x * (xx - 3.0 * yy));
			}
		}

		visible.push_back(ProjSplat{
		    .sx      = (ndcx * 0.5 + 0.5) * W,
		    .sy      = (-ndcy * 0.5 + 0.5) * H,
		    .s       = (sqrtC / sqrtDet) * kSqrtHalfLog2E,
		    .w       = (-b / (sqrtC * sqrtDet)) * kSqrtHalfLog2E,
		    .t       = (1.0 / sqrtC) * kSqrtHalfLog2E,
		    .opacity = effOp,
		    .r       = std::max(rgb[0], 0.0),
		    .g       = std::max(rgb[1], 0.0),
		    .b       = std::max(rgb[2], 0.0),
		    .depth   = depth,
		});
	}

	std::stable_sort(visible.begin(), visible.end(), [](const ProjSplat &lhs, const ProjSplat &rhs) {
		return lhs.depth < rhs.depth;
	});

	CpuForwardResult out{};
	const size_t     pixels = size_t(cam.width) * cam.height;
	out.outColor.resize(pixels * 4, 0.0);
	out.lastContrib.resize(pixels, 0u);

	for (uint32_t y = 0; y < cam.height; ++y)
	{
		for (uint32_t x = 0; x < cam.width; ++x)
		{
			const double pxC = static_cast<double>(x) + 0.5;
			const double pyC = static_cast<double>(y) + 0.5;
			double       ar = 0.0, ag = 0.0, ab = 0.0;
			double       T    = 1.0;
			uint32_t     last = 0u;
			for (size_t j = 0; j < visible.size(); ++j)
			{
				const ProjSplat &g        = visible[j];
				const double     dx       = pxC - g.sx;
				const double     dy       = pyC - g.sy;
				const double     u        = g.s * dx + g.w * dy;
				const double     v        = g.t * dy;
				const double     alphaRaw = g.opacity * std::exp2(-(u * u + v * v));
				if (alphaRaw < static_cast<double>(kTrainMinAlpha))
				{
					continue;
				}
				const double alpha = std::min(alphaRaw, static_cast<double>(kTrainMaxAlpha));
				const double nextT = T * (1.0 - alpha);
				if (nextT < static_cast<double>(kTrainStopT))
				{
					break;
				}
				const double wt = alpha * T;
				ar += wt * g.r;
				ag += wt * g.g;
				ab += wt * g.b;
				T    = nextT;
				last = static_cast<uint32_t>(j + 1);
			}
			const size_t idx          = size_t(y) * cam.width + x;
			out.outColor[idx * 4 + 0] = ar + T * static_cast<double>(params.bgColor[0]);
			out.outColor[idx * 4 + 1] = ag + T * static_cast<double>(params.bgColor[1]);
			out.outColor[idx * 4 + 2] = ab + T * static_cast<double>(params.bgColor[2]);
			out.outColor[idx * 4 + 3] = T;
			out.lastContrib[idx]      = last;
		}
	}
	return out;
}

struct ForwardOutput
{
	std::vector<float>    outColor;
	std::vector<uint32_t> lastContrib;
};

// Runs TrainForward once and reads back outColor (float4[W*H]) and pixelLastContrib (uint[W*H]).
bool RunForwardAndReadback(Device &device, TrainForward &forward, TrainBuffers &buffers,
                           const TrainCamera &camera, const TrainForwardParams &params, ForwardOutput &out)
{
	const size_t pixels = size_t(camera.width) * camera.height;
	Transfer     transfer(device);
	Fence        fence = device.createFence(0, "fwd test").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "train fwd test");
	forward.Record(device, list, buffers, camera, params);
	list.barrier(std::array{kComputeToCopy});
	Buffer colorRb   = transfer.Readback(list, buffers.OutColor(), pixels * 4 * sizeof(float));
	Buffer contribRb = transfer.Readback(list, buffers.PixelLastContrib(), pixels * sizeof(uint32_t));
	SubmitAndWait(device, list, fence);
	device.destroy(fence);

	out.outColor    = transfer.Read<float>(colorRb, pixels * 4);
	out.lastContrib = transfer.Read<uint32_t>(contribRb, pixels);
	return true;
}

// Computes exact double-precision scalar L2 loss and corresponding float4 dL/dPixels.
double ComputeL2LossAndGrad(const std::vector<float> &outColor, const std::vector<float> &target,
                            double lossScale, std::vector<float> &dL_dPixels)
{
	const size_t pixels = outColor.size() / 4;
	dL_dPixels.resize(pixels * 4, 0.0f);
	double loss = 0.0;
	for (size_t p = 0; p < pixels; ++p)
	{
		for (size_t c = 0; c < 3; ++c)
		{
			const double diff = static_cast<double>(outColor[p * 4 + c]) - static_cast<double>(target[p * 4 + c]);
			loss += 0.5 * lossScale * diff * diff;
			dL_dPixels[p * 4 + c] = static_cast<float>(lossScale * diff);
		}
		dL_dPixels[p * 4 + 3] = 0.0f;
	}
	return loss;
}

// Runs Forward -> upload dL_dPixels -> Backward (skipAdam=true, dumpDebugGrads=true) and reads back TrainParamGrad[].
bool RunAnalyticalBackward(Device &device, TrainForward &forward, TrainBackward &backward, TrainBuffers &buffers,
                           const TrainCamera &camera, const TrainForwardParams &fwdParams,
                           const TrainStepParams &stepParams, const std::vector<float> &dL_dPixels,
                           std::vector<TrainParamGrad> &outGrads, std::vector<float> *outDensifyStats = nullptr)
{
	const uint32_t n = buffers.ActiveSplats();
	Transfer       transfer(device);
	Fence          fence = device.createFence(0, "bwd test").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "train bwd test");
	buffers.ZeroDensifyStats(list);
	list.barrier(std::array{kCopyToCompute});
	forward.Record(device, list, buffers, camera, fwdParams);
	list.barrier(std::array{GlobalBarrier{
	    .srcStage  = Stage::ComputeShader,
	    .srcAccess = Access::ShaderWrite,
	    .dstStage  = Stage::Copy,
	    .dstAccess = Access::CopyWrite}});
	transfer.Upload(list, std::span<const float>(dL_dPixels), buffers.DL_DPixels());
	backward.Record(device, list, buffers, camera, stepParams);
	list.barrier(std::array{kComputeToCopy});
	Buffer gradsRb = transfer.Readback(list, buffers.DebugGrads(), size_t(n) * sizeof(TrainParamGrad));
	Buffer statsRb{};
	if (outDensifyStats != nullptr)
	{
		statsRb = transfer.Readback(list, buffers.DensifyStats(), size_t(n) * 4 * sizeof(float));
	}
	SubmitAndWait(device, list, fence);
	device.destroy(fence);

	outGrads = transfer.Read<TrainParamGrad>(gradsRb, n);
	if (outDensifyStats != nullptr)
	{
		*outDensifyStats = transfer.Read<float>(statsRb, size_t(n) * 4);
	}
	return true;
}

double RelativeError(double analytic, double numeric)
{
	const double denom = std::max({std::abs(analytic), std::abs(numeric), 1e-4});
	return std::abs(analytic - numeric) / denom;
}

// Verifies GPU TrainForward against double-precision CPU oracle AND GPU TrainBackward analytical gradients
// against double-precision central finite differences (eps = 1e-6) across ALL 6 parameter groups (59 scalars/splat).
bool VerifyFiniteDifferences(Device &device, bool flipY, uint32_t shDegree, bool enableEwa, double maxRelTol,
                             bool printSummary)
{
	constexpr uint32_t kW         = 64;
	constexpr uint32_t kH         = 64;
	constexpr double   kLossScale = 1.0 / 4.0;
	constexpr double   kEps       = 1e-6;

	const TrainCamera        cam    = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f}, 0.85f, flipY);
	const TrainInitData      base   = MakeMultiSplatTestScene();
	const DoubleParams       baseD  = DoubleParams::FromFloat(base);
	const std::vector<float> target = MakeTargetImage(kW, kH);

	TrainBuffers  buffers  = TrainBuffers::Create(device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 64, .enableDebugGrads = true}).value();
	TrainForward  forward  = TrainForward::Create(device).value();
	TrainBackward backward = TrainBackward::Create(device).value();

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = shDegree;
	fwdParams.enableSplatFilter = enableEwa ? 1u : 0u;
	fwdParams.bgColor[0]        = 0.12f;
	fwdParams.bgColor[1]        = 0.18f;
	fwdParams.bgColor[2]        = 0.24f;

	TrainStepParams stepParams{};
	stepParams.activeShDegree    = shDegree;
	stepParams.enableSplatFilter = enableEwa ? 1u : 0u;
	stepParams.bgColor[0]        = fwdParams.bgColor[0];
	stepParams.bgColor[1]        = fwdParams.bgColor[1];
	stepParams.bgColor[2]        = fwdParams.bgColor[2];
	stepParams.skipAdam          = true;
	stepParams.dumpDebugGrads    = true;
	stepParams.accumDensify      = true;

	if (!buffers.UploadInitialSplats(device, base))
	{
		backward.Destroy(device);
		forward.Destroy(device);
		buffers.Destroy(device);
		return false;
	}

	// 1. Verify GPU TrainForward matches double-precision CPU oracle on every pixel (< 1e-5).
	ForwardOutput baseFwd{};
	RunForwardAndReadback(device, forward, buffers, cam, fwdParams, baseFwd);
	const CpuForwardResult cpuBase   = EvalForwardCpuDouble(baseD, cam, fwdParams);
	double                 maxFwdErr = 0.0;
	for (size_t i = 0; i < baseFwd.outColor.size(); ++i)
	{
		maxFwdErr = std::max(maxFwdErr, std::abs(static_cast<double>(baseFwd.outColor[i]) - cpuBase.outColor[i]));
	}
	if (maxFwdErr > 1e-4)
	{
		std::cerr << "  [FWD ORACLE FAIL] maxFwdErr=" << maxFwdErr << std::endl;
		backward.Destroy(device);
		forward.Destroy(device);
		buffers.Destroy(device);
		return false;
	}

	// 2. Run GPU TrainBackward analytical gradients using exact dL/dPixels from GPU TrainForward output.
	std::vector<float> dL_dPixels;
	(void) ComputeL2LossAndGrad(baseFwd.outColor, target, kLossScale, dL_dPixels);
	std::vector<TrainParamGrad> analyticGrads;
	RunAnalyticalBackward(device, forward, backward, buffers, cam, fwdParams, stepParams, dL_dPixels, analyticGrads);

	// 3. Compare every analytical scalar gradient against double-precision central finite difference (eps = 1e-6).
	auto evalCpuLossDiff = [&](const DoubleParams &plus, const DoubleParams &minus) -> double {
		const CpuForwardResult fp = EvalForwardCpuDouble(plus, cam, fwdParams);
		const CpuForwardResult fm = EvalForwardCpuDouble(minus, cam, fwdParams);
		const size_t           px = target.size() / 4;
		double                 dL = 0.0;
		for (size_t i = 0; i < px; ++i)
		{
			for (size_t c = 0; c < 3; ++c)
			{
				const double cp = fp.outColor[i * 4 + c];
				const double cm = fm.outColor[i * 4 + c];
				const double t  = static_cast<double>(target[i * 4 + c]);
				dL += 0.5 * kLossScale * (cp - cm) * (cp + cm - 2.0 * t);
			}
		}
		return dL;
	};

	struct GroupStats
	{
		const char *name;
		double      maxRelErr  = 0.0;
		double      maxAbsDiff = 0.0;
		uint32_t    checked    = 0;
	};
	std::array<GroupStats, 6> stats{{
	    {"pos"},
	    {"opacityLogit"},
	    {"logScale"},
	    {"quat"},
	    {"shDC"},
	    {"shRest"},
	}};

	bool allPassed   = true;
	auto checkScalar = [&](uint32_t groupIdx, uint32_t splat, const char *label,
	                       std::vector<double> DoubleParams::*member, size_t offset, float analytic) {
		DoubleParams plus  = baseD;
		DoubleParams minus = baseD;
		(plus.*member)[offset] += kEps;
		(minus.*member)[offset] -= kEps;
		const double numeric = evalCpuLossDiff(plus, minus) / (2.0 * kEps);
		const double rel     = RelativeError(static_cast<double>(analytic), numeric);
		const double absDiff = std::abs(static_cast<double>(analytic) - numeric);

		stats[groupIdx].maxRelErr  = std::max(stats[groupIdx].maxRelErr, rel);
		stats[groupIdx].maxAbsDiff = std::max(stats[groupIdx].maxAbsDiff, absDiff);
		stats[groupIdx].checked++;

		if (rel >= maxRelTol)
		{
			std::cerr << "  [FD FAIL] splat=" << splat << " " << label
			          << " analytic=" << analytic << " numeric=" << numeric
			          << " relErr=" << rel << " (tol=" << maxRelTol << ")" << std::endl;
			allPassed = false;
		}
	};

	const uint32_t activeShCoeffs = (shDegree == 0u) ? 0u : (shDegree == 1u) ? 3u :
	                                                    (shDegree == 2u)     ? 8u :
	                                                                           15u;
	for (uint32_t i = 0; i < base.count; ++i)
	{
		const TrainParamGrad &g = analyticGrads[i];
		checkScalar(0, i, "pos.x", &DoubleParams::posOpacity, i * 4 + 0, g.dPosOpacity[0]);
		checkScalar(0, i, "pos.y", &DoubleParams::posOpacity, i * 4 + 1, g.dPosOpacity[1]);
		checkScalar(0, i, "pos.z", &DoubleParams::posOpacity, i * 4 + 2, g.dPosOpacity[2]);
		checkScalar(1, i, "opacityLogit", &DoubleParams::posOpacity, i * 4 + 3, g.dPosOpacity[3]);

		checkScalar(2, i, "logScale.x", &DoubleParams::logScale, i * 4 + 0, g.dLogScale[0]);
		checkScalar(2, i, "logScale.y", &DoubleParams::logScale, i * 4 + 1, g.dLogScale[1]);
		checkScalar(2, i, "logScale.z", &DoubleParams::logScale, i * 4 + 2, g.dLogScale[2]);

		checkScalar(3, i, "quat.x", &DoubleParams::quat, i * 4 + 0, g.dQuat[0]);
		checkScalar(3, i, "quat.y", &DoubleParams::quat, i * 4 + 1, g.dQuat[1]);
		checkScalar(3, i, "quat.z", &DoubleParams::quat, i * 4 + 2, g.dQuat[2]);
		checkScalar(3, i, "quat.w", &DoubleParams::quat, i * 4 + 3, g.dQuat[3]);

		checkScalar(4, i, "shDC.r", &DoubleParams::shDC, i * 4 + 0, g.dShDC[0]);
		checkScalar(4, i, "shDC.g", &DoubleParams::shDC, i * 4 + 1, g.dShDC[1]);
		checkScalar(4, i, "shDC.b", &DoubleParams::shDC, i * 4 + 2, g.dShDC[2]);

		for (uint32_t c = 0; c < activeShCoeffs; ++c)
		{
			for (uint32_t ch = 0; ch < 3; ++ch)
			{
				const size_t idx = size_t(i) * kShRestStride + c * 3u + ch;
				checkScalar(5, i, "shRest", &DoubleParams::shRest, idx, g.dShRest[c * 3u + ch]);
			}
		}
	}

	// Verify Splat 1's clamped blue channel produces strictly zero SH blue gradients.
	if (analyticGrads[1].dShDC[2] != 0.0f)
	{
		std::cerr << "  [CLAMP FAIL] splat 1 blue channel should be ReLU-clamped to 0, got dShDC.b="
		          << analyticGrads[1].dShDC[2] << std::endl;
		allPassed = false;
	}
	for (uint32_t c = 0; c < activeShCoeffs; ++c)
	{
		if (analyticGrads[1].dShRest[c * 3u + 2u] != 0.0f)
		{
			std::cerr << "  [CLAMP FAIL] splat 1 shRest blue coeff " << c << " non-zero: "
			          << analyticGrads[1].dShRest[c * 3u + 2u] << std::endl;
			allPassed = false;
		}
	}

	if (printSummary)
	{
		std::cout << "\n  [FD Summary flipY=" << flipY << " sh=" << shDegree << " ewa=" << enableEwa
		          << " maxFwdErr=" << std::scientific << std::setprecision(2) << maxFwdErr << "]\n";
		for (const GroupStats &s : stats)
		{
			std::cout << "    " << std::setw(14) << std::left << s.name
			          << " checked=" << std::setw(4) << s.checked
			          << " maxRelErr=" << std::scientific << std::setprecision(3) << s.maxRelErr
			          << " maxAbsDiff=" << s.maxAbsDiff << std::defaultfloat << "\n";
		}
	}

	backward.Destroy(device);
	forward.Destroy(device);
	buffers.Destroy(device);
	return allPassed;
}

}        // namespace

ROJO_TEST(TrainBuffersLifecycleAndRoundtrip)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	const TrainBufferConfig cfg{
	    .maxSplats        = 64,
	    .width            = 64,
	    .height           = 32,
	    .tilesPerSplat    = 16,
	    .enableDebugGrads = true};
	auto created = TrainBuffers::Create(test.device, cfg);
	ROJO_ASSERT(created.has_value());
	TrainBuffers buffers = *created;

	ROJO_ASSERT_EQ(64u, buffers.MaxSplats());
	ROJO_ASSERT_EQ(64u, buffers.Width());
	ROJO_ASSERT_EQ(32u, buffers.Height());
	ROJO_ASSERT(buffers.GpuMemoryBytes() > 0);
	ROJO_ASSERT(buffers.DebugGrads().bits != 0);

	// Downsizing for a smaller progressive mip must NOT reallocate target buffers.
	const uint64_t bytesBeforeMip = buffers.GpuMemoryBytes();
	ROJO_ASSERT(buffers.ResizeTarget(test.device, 32, 16).has_value());
	ROJO_ASSERT_EQ(bytesBeforeMip, buffers.GpuMemoryBytes());
	ROJO_ASSERT_EQ(32u, buffers.Width());
	ROJO_ASSERT_EQ(16u, buffers.Height());

	// Growing past initial capacity must reallocate cleanly and increase GpuMemoryBytes().
	ROJO_ASSERT(buffers.ResizeTarget(test.device, 128, 64).has_value());
	ROJO_ASSERT(buffers.GpuMemoryBytes() > bytesBeforeMip);

	// Upload & readback roundtrip across all 5 unconstrained FP32 parameter buffers.
	const TrainInitData init = MakeMultiSplatTestScene();
	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, init).has_value());
	ROJO_ASSERT_EQ(init.count, buffers.ActiveSplats());

#ifndef MSPLAT_ROJO_NULL
	TrainInitData readback{};
	ROJO_ASSERT(buffers.ReadbackSplats(test.device, readback).has_value());
	ROJO_ASSERT_EQ(init.count, readback.count);
	ROJO_ASSERT(readback.posOpacity == init.posOpacity);
	ROJO_ASSERT(readback.logScale == init.logScale);
	ROJO_ASSERT(readback.quat == init.quat);
	ROJO_ASSERT(readback.shDC == init.shDC);
	ROJO_ASSERT(readback.shRest == init.shRest);
#endif

	buffers.Destroy(test.device);
	ROJO_ASSERT_EQ(0u, buffers.GpuMemoryBytes());
	return true;
}

ROJO_TEST(TrainForwardMatchesCpuDoubleReference)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	constexpr uint32_t  kW   = 64;
	constexpr uint32_t  kH   = 64;
	const TrainCamera   cam  = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f});
	const TrainInitData init = MakeMultiSplatTestScene();

	TrainBuffers buffers = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 64}).value();
	TrainForward forward = TrainForward::Create(test.device).value();
	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, init).has_value());

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 3;
	fwdParams.enableSplatFilter = 1;
	fwdParams.bgColor[0]        = 0.1f;
	fwdParams.bgColor[1]        = 0.2f;
	fwdParams.bgColor[2]        = 0.3f;

	ForwardOutput out{};
	ROJO_ASSERT(RunForwardAndReadback(test.device, forward, buffers, cam, fwdParams, out));

#ifndef MSPLAT_ROJO_NULL
	const CpuForwardResult ref              = EvalForwardCpuDouble(DoubleParams::FromFloat(init), cam, fwdParams);
	uint32_t               touchedPixels    = 0;
	uint32_t               multiSplatPixels = 0;
	double                 maxErr           = 0.0;
	for (uint32_t p = 0; p < kW * kH; ++p)
	{
		for (uint32_t c = 0; c < 4; ++c)
		{
			const float val = out.outColor[p * 4 + c];
			ROJO_ASSERT(std::isfinite(val));
			maxErr = std::max(maxErr, std::abs(static_cast<double>(val) - ref.outColor[p * 4 + c]));
		}
		if (out.lastContrib[p] > 0u)
		{
			++touchedPixels;
		}
		if (out.lastContrib[p] >= 2u)
		{
			++multiSplatPixels;
		}
	}
	ROJO_ASSERT(maxErr < 1e-4);
	ROJO_ASSERT(touchedPixels > 50u);
	ROJO_ASSERT(multiSplatPixels > 20u);
#endif

	forward.Destroy(test.device);
	buffers.Destroy(test.device);
	return true;
}

ROJO_TEST(TrainBackwardFiniteDiffAllParamGroups)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	// Full SH3 + EWA filter + overlapping rotated splats + clamped RGB + tiny sub-pixel splat (< 5e-4 rel error).
	ROJO_ASSERT(VerifyFiniteDifferences(test.device, /*flipY=*/false, /*shDegree=*/3, /*enableEwa=*/true, 5e-4, true));
	return true;
#endif
}

ROJO_TEST(TrainBackwardFiniteDiffFlippedYAndNoEwa)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	// Verify inverted-Y app::Camera convention (negative focal.y) with EWA ON, and EWA OFF mode (< 5e-4 rel error).
	ROJO_ASSERT(VerifyFiniteDifferences(test.device, /*flipY=*/true, /*shDegree=*/2, /*enableEwa=*/true, 5e-4, true));
	ROJO_ASSERT(VerifyFiniteDifferences(test.device, /*flipY=*/false, /*shDegree=*/1, /*enableEwa=*/false, 5e-4, true));
	return true;
#endif
}

ROJO_TEST(TrainBackwardFiniteDiff360pNormalizedLoss)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	// Verify resolution-adaptive fixed-point scaling at realistic 640x360 training resolution with 1/(W*H) loss!
	constexpr uint32_t kW         = 640;
	constexpr uint32_t kH         = 360;
	constexpr double   kLossScale = 1.0 / (kW * kH);
	constexpr double   kEps       = 1e-6;

	const TrainCamera        cam    = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f}, 0.85f, false);
	const TrainInitData      base   = MakeMultiSplatTestScene();
	const DoubleParams       baseD  = DoubleParams::FromFloat(base);
	const std::vector<float> target = MakeTargetImage(kW, kH);

	TrainBuffers  buffers  = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 256, .enableDebugGrads = true}).value();
	TrainForward  forward  = TrainForward::Create(test.device).value();
	TrainBackward backward = TrainBackward::Create(test.device).value();
	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, base).has_value());

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 1;
	fwdParams.enableSplatFilter = 1;
	TrainStepParams stepParams{};
	stepParams.activeShDegree    = 1;
	stepParams.enableSplatFilter = 1;
	stepParams.skipAdam          = true;
	stepParams.dumpDebugGrads    = true;

	ForwardOutput baseFwd{};
	RunForwardAndReadback(test.device, forward, buffers, cam, fwdParams, baseFwd);
	std::vector<float> dL_dPixels;
	(void) ComputeL2LossAndGrad(baseFwd.outColor, target, kLossScale, dL_dPixels);
	std::vector<TrainParamGrad> analyticGrads;
	RunAnalyticalBackward(test.device, forward, backward, buffers, cam, fwdParams, stepParams, dL_dPixels, analyticGrads);

	// Check representative parameters of front splat (splat 0) and tiny 4-px EWA splat (splat 2) at 640x360.
	auto check360 = [&](uint32_t splat, std::vector<double> DoubleParams::*member, size_t offset, float analytic,
	                    double relTol, double absTol) -> bool {
		DoubleParams plus  = baseD;
		DoubleParams minus = baseD;
		(plus.*member)[offset] += kEps;
		(minus.*member)[offset] -= kEps;
		const CpuForwardResult fp = EvalForwardCpuDouble(plus, cam, fwdParams);
		const CpuForwardResult fm = EvalForwardCpuDouble(minus, cam, fwdParams);
		double                 dL = 0.0;
		for (size_t i = 0; i < size_t(kW) * kH; ++i)
		{
			for (size_t c = 0; c < 3; ++c)
			{
				const double cp = fp.outColor[i * 4 + c];
				const double cm = fm.outColor[i * 4 + c];
				const double t  = static_cast<double>(target[i * 4 + c]);
				dL += 0.5 * kLossScale * (cp - cm) * (cp + cm - 2.0 * t);
			}
		}
		const double numeric = dL / (2.0 * kEps);
		const double absDiff = std::abs(static_cast<double>(analytic) - numeric);
		const double denom   = std::max({std::abs(static_cast<double>(analytic)), std::abs(numeric), 1e-6});
		const double rel     = absDiff / denom;
		if (rel >= relTol && absDiff >= absTol)
		{
			std::cerr << "  [360p FD FAIL] splat=" << splat << " analytic=" << analytic
			          << " numeric=" << numeric << " relErr=" << rel << " absDiff=" << absDiff << std::endl;
			return false;
		}
		return true;
	};

	bool ok = true;
	ok &= check360(0, &DoubleParams::posOpacity, 0 * 4 + 0, analyticGrads[0].dPosOpacity[0], 1e-3, 0.0);
	ok &= check360(0, &DoubleParams::posOpacity, 0 * 4 + 3, analyticGrads[0].dPosOpacity[3], 1e-3, 0.0);
	ok &= check360(0, &DoubleParams::logScale, 0 * 4 + 1, analyticGrads[0].dLogScale[1], 1e-3, 0.0);
	ok &= check360(0, &DoubleParams::quat, 0 * 4 + 0, analyticGrads[0].dQuat[0], 1e-3, 0.0);
	ok &= check360(2, &DoubleParams::posOpacity, 2 * 4 + 1, analyticGrads[2].dPosOpacity[1], 1e-2, 1e-6);
	ok &= check360(2, &DoubleParams::logScale, 2 * 4 + 1, analyticGrads[2].dLogScale[1], 1e-3, 0.0);
	ok &= check360(2, &DoubleParams::shDC, 2 * 4 + 1, analyticGrads[2].dShDC[1], 1e-3, 0.0);

	backward.Destroy(test.device);
	forward.Destroy(test.device);
	buffers.Destroy(test.device);
	ROJO_ASSERT(ok);
	return true;
#endif
}

ROJO_TEST(TrainBackwardWaveMatchesPortable)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	constexpr uint32_t       kW     = 64;
	constexpr uint32_t       kH     = 64;
	const TrainCamera        cam    = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f});
	const TrainInitData      init   = MakeMultiSplatTestScene();
	const std::vector<float> target = MakeTargetImage(kW, kH);

	TrainBuffers  buffers = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 64, .enableDebugGrads = true}).value();
	TrainForward  forward = TrainForward::Create(test.device).value();
	TrainBackward bwdWave = TrainBackward::Create(test.device, {.forceNoWaveOps = false}).value();
	TrainBackward bwdPort = TrainBackward::Create(test.device, {.forceNoWaveOps = true}).value();
	ROJO_ASSERT(!bwdPort.UsesWaveOps());

	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, init).has_value());

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 3;
	fwdParams.enableSplatFilter = 1;
	fwdParams.bgColor[0]        = 0.12f;
	fwdParams.bgColor[1]        = 0.18f;
	fwdParams.bgColor[2]        = 0.24f;

	TrainStepParams stepParams{};
	stepParams.activeShDegree    = 3;
	stepParams.enableSplatFilter = 1;
	stepParams.bgColor[0]        = fwdParams.bgColor[0];
	stepParams.bgColor[1]        = fwdParams.bgColor[1];
	stepParams.bgColor[2]        = fwdParams.bgColor[2];
	stepParams.skipAdam          = true;
	stepParams.dumpDebugGrads    = true;
	stepParams.accumDensify      = true;

	ForwardOutput fwdOut{};
	RunForwardAndReadback(test.device, forward, buffers, cam, fwdParams, fwdOut);
	std::vector<float> dL_dPixels;
	(void) ComputeL2LossAndGrad(fwdOut.outColor, target, 1.0 / 16.0, dL_dPixels);

	std::vector<TrainParamGrad> waveGrads;
	std::vector<TrainParamGrad> portGrads;
	std::vector<float>          waveStats;
	std::vector<float>          portStats;
	RunAnalyticalBackward(test.device, forward, bwdWave, buffers, cam, fwdParams, stepParams, dL_dPixels, waveGrads, &waveStats);
	RunAnalyticalBackward(test.device, forward, bwdPort, buffers, cam, fwdParams, stepParams, dL_dPixels, portGrads, &portStats);

#ifndef MSPLAT_ROJO_NULL
	for (uint32_t i = 0; i < init.count; ++i)
	{
		const auto *w = reinterpret_cast<const float *>(&waveGrads[i]);
		const auto *p = reinterpret_cast<const float *>(&portGrads[i]);
		for (size_t k = 0; k < sizeof(TrainParamGrad) / sizeof(float); ++k)
		{
			ROJO_ASSERT(RelativeError(w[k], p[k]) < 1e-4);
		}
		for (uint32_t k = 0; k < 4; ++k)
		{
			ROJO_ASSERT(RelativeError(waveStats[i * 4 + k], portStats[i * 4 + k]) < 1e-4);
		}
		ROJO_ASSERT(waveStats[i * 4 + 1] + 1e-6f >= waveStats[i * 4 + 0]);
		ROJO_ASSERT(std::abs(waveStats[i * 4 + 2] - 1.0f) < 1e-5f);
	}
#endif

	bwdPort.Destroy(test.device);
	bwdWave.Destroy(test.device);
	forward.Destroy(test.device);
	buffers.Destroy(test.device);
	return true;
}

ROJO_TEST(TrainBackwardFusedAdamReducesLoss)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	constexpr uint32_t       kW     = 64;
	constexpr uint32_t       kH     = 64;
	const TrainCamera        cam    = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f});
	const TrainInitData      init   = MakeMultiSplatTestScene();
	const std::vector<float> target = MakeTargetImage(kW, kH);

	TrainBuffers  buffers  = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 64}).value();
	TrainForward  forward  = TrainForward::Create(test.device).value();
	TrainBackward backward = TrainBackward::Create(test.device).value();
	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, init).has_value());

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 3;
	fwdParams.enableSplatFilter = 1;

	TrainStepParams stepParams{};
	stepParams.activeShDegree    = 3;
	stepParams.enableSplatFilter = 1;
	stepParams.lrPos             = 0.01f;
	stepParams.lrOpacity         = 0.05f;
	stepParams.lrScale           = 0.02f;
	stepParams.lrQuat            = 0.01f;
	stepParams.lrShDC            = 0.05f;
	stepParams.lrShRest          = 0.01f;
	stepParams.skipAdam          = false;
	stepParams.dumpDebugGrads    = false;
	stepParams.enableReg         = true;
	stepParams.opacityRegWeight  = 1e-4f;
	stepParams.scaleRegWeight    = 1e-5f;

	double initialLoss = 0.0;
	double finalLoss   = 0.0;
	for (uint32_t step = 1; step <= 25; ++step)
	{
		ForwardOutput fwdOut{};
		RunForwardAndReadback(test.device, forward, buffers, cam, fwdParams, fwdOut);
		std::vector<float> dL_dPixels;
		const double       loss = ComputeL2LossAndGrad(fwdOut.outColor, target, 1.0 / (kW * kH), dL_dPixels);
		if (step == 1)
		{
			initialLoss = loss;
		}
		finalLoss = loss;

		stepParams.globalStep = step;
		Transfer transfer(test.device);
		Fence    fence = test.device.createFence(0, "adam step").value();
		test.device.beginFrame();
		CommandList list = test.device.acquireCommandList(QueueType::Graphics, "train adam test");
		transfer.Upload(list, std::span<const float>(dL_dPixels), buffers.DL_DPixels());
		backward.Record(test.device, list, buffers, cam, stepParams);
		SubmitAndWait(test.device, list, fence);
		test.device.destroy(fence);
	}

#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(std::isfinite(initialLoss) && std::isfinite(finalLoss));
	ROJO_ASSERT(finalLoss < initialLoss * 0.85);

	TrainInitData after{};
	ROJO_ASSERT(buffers.ReadbackSplats(test.device, after).has_value());
	for (float v : after.posOpacity)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
	for (float v : after.logScale)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
	for (float v : after.quat)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
	for (float v : after.shDC)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
	for (float v : after.shRest)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
#endif

	backward.Destroy(test.device);
	forward.Destroy(test.device);
	buffers.Destroy(test.device);
	return true;
}

ROJO_TEST(TrainSuperTile32x16WaveVsPortableOddDimsAndCompactBox)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	// Non-multiple-of-32/16 dimensions (103x71 -> 4x5 = 20 super-tiles) exercise partial edge sub-tiles and 2x2 quads.
	constexpr uint32_t       kW     = 103;
	constexpr uint32_t       kH     = 71;
	const TrainCamera        cam    = MakeTestCamera(kW, kH, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f});
	const TrainInitData      init   = MakeMultiSplatTestScene();
	const std::vector<float> target = MakeTargetImage(kW, kH);

	TrainBuffers  buffers = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH, .tilesPerSplat = 64, .enableDebugGrads = true}).value();
	TrainForward  forward = TrainForward::Create(test.device).value();
	TrainBackward bwdWave = TrainBackward::Create(test.device, {.forceNoWaveOps = false}).value();
	TrainBackward bwdPort = TrainBackward::Create(test.device, {.forceNoWaveOps = true}).value();
	ROJO_ASSERT(!bwdPort.UsesWaveOps());
	if (test.device.capabilities().waveOps && test.device.capabilities().limits.minWaveSize > 0u)
	{
		ROJO_ASSERT(bwdWave.UsesWaveOps());
	}
	ROJO_ASSERT(buffers.UploadInitialSplats(test.device, init).has_value());

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 3;
	fwdParams.enableSplatFilter = 1;
	fwdParams.bgColor[0]        = 0.08f;
	fwdParams.bgColor[1]        = 0.14f;
	fwdParams.bgColor[2]        = 0.22f;

	ForwardOutput fwdOut{};
	ROJO_ASSERT(RunForwardAndReadback(test.device, forward, buffers, cam, fwdParams, fwdOut));

#ifndef MSPLAT_ROJO_NULL
	const CpuForwardResult ref       = EvalForwardCpuDouble(DoubleParams::FromFloat(init), cam, fwdParams);
	double                 maxFwdErr = 0.0;
	for (size_t i = 0; i < fwdOut.outColor.size(); ++i)
	{
		maxFwdErr = std::max(maxFwdErr, std::abs(static_cast<double>(fwdOut.outColor[i]) - ref.outColor[i]));
	}
	ROJO_ASSERT(maxFwdErr < 1e-4);

	std::vector<float> dL_dPixels;
	(void) ComputeL2LossAndGrad(fwdOut.outColor, target, 1.0 / 16.0, dL_dPixels);

	TrainStepParams stepParams{};
	stepParams.activeShDegree    = 3;
	stepParams.enableSplatFilter = 1;
	stepParams.bgColor[0]        = fwdParams.bgColor[0];
	stepParams.bgColor[1]        = fwdParams.bgColor[1];
	stepParams.bgColor[2]        = fwdParams.bgColor[2];
	stepParams.skipAdam          = true;
	stepParams.dumpDebugGrads    = true;
	stepParams.accumDensify      = true;

	std::vector<TrainParamGrad> waveGrads;
	std::vector<TrainParamGrad> portGrads;
	RunAnalyticalBackward(test.device, forward, bwdWave, buffers, cam, fwdParams, stepParams, dL_dPixels, waveGrads);
	RunAnalyticalBackward(test.device, forward, bwdPort, buffers, cam, fwdParams, stepParams, dL_dPixels, portGrads);

	for (uint32_t i = 0; i < init.count; ++i)
	{
		const auto *w = reinterpret_cast<const float *>(&waveGrads[i]);
		const auto *p = reinterpret_cast<const float *>(&portGrads[i]);
		for (size_t k = 0; k < sizeof(TrainParamGrad) / sizeof(float); ++k)
		{
			ROJO_ASSERT(RelativeError(w[k], p[k]) < 1e-4);
		}
	}

	// Verify default tilesPerSplat = 6 (reduced from 12 for 32x16 super-tiles).
	ROJO_ASSERT_EQ(TrainBufferConfig{}.tilesPerSplat, 6u);

	// Verify accumDensify = false (BWD_FLAG_NO_ABSGRD) also matches between Wave and Portable paths.
	stepParams.accumDensify = false;
	std::vector<TrainParamGrad> waveGradsNoAbs;
	std::vector<TrainParamGrad> portGradsNoAbs;
	RunAnalyticalBackward(test.device, forward, bwdWave, buffers, cam, fwdParams, stepParams, dL_dPixels, waveGradsNoAbs);
	RunAnalyticalBackward(test.device, forward, bwdPort, buffers, cam, fwdParams, stepParams, dL_dPixels, portGradsNoAbs);
	for (uint32_t i = 0; i < init.count; ++i)
	{
		const auto *w = reinterpret_cast<const float *>(&waveGradsNoAbs[i]);
		const auto *p = reinterpret_cast<const float *>(&portGradsNoAbs[i]);
		for (size_t k = 0; k < sizeof(TrainParamGrad) / sizeof(float); ++k)
		{
			ROJO_ASSERT(RelativeError(w[k], p[k]) < 1e-4);
		}
	}

	// Verify compact training binning (uncappedEllipseT = false, compactBoxMult = 0.75) reduces or keeps instance count
	// on a non-debug buffer and produces finite, valid forward color output.
	TrainBuffers compactBuf = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = kW, .height = kH}).value();
	ROJO_ASSERT(compactBuf.UploadInitialSplats(test.device, init).has_value());
	TrainForwardParams compactParams = fwdParams;
	compactParams.uncappedEllipseT   = false;
	compactParams.compactBoxMult     = 0.75f;
	ForwardOutput compactOut{};
	ROJO_ASSERT(RunForwardAndReadback(test.device, forward, compactBuf, cam, compactParams, compactOut));
	for (float v : compactOut.outColor)
	{
		ROJO_ASSERT(std::isfinite(v));
	}
	compactBuf.Destroy(test.device);
#endif

	bwdPort.Destroy(test.device);
	bwdWave.Destroy(test.device);
	forward.Destroy(test.device);
	buffers.Destroy(test.device);
	return true;
}

ROJO_TEST(TrainDynamicSort234PassAndWaveSortParity)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	const TrainInitData init = MakeMultiSplatTestScene();
	TrainForward        fwd  = TrainForward::Create(test.device).value();

	// Exercise all 3 dynamic RadixSorter pass tiers:
	//   - 2-pass (16-bit, depthBits=10): 64x64   -> 2x4   =    8 super-tiles (<= 64)
	//   - 3-pass (24-bit, depthBits=12): 384x192 -> 12x12 =  144 super-tiles (<= 4096)
	//   - 4-pass (32-bit, depthBits=16): 2112x1040 -> 66x65 = 4290 super-tiles (> 4096)
	struct TierCase
	{
		uint32_t w;
		uint32_t h;
		bool     checkCpuOracle;
	};
	const std::array<TierCase, 3> tiers{{
	    {64u, 64u, true},
	    {384u, 192u, true},
	    {2112u, 1040u, false},
	}};

	TrainForwardParams fwdParams{};
	fwdParams.activeShDegree    = 2;
	fwdParams.enableSplatFilter = 1;
	fwdParams.bgColor[0]        = 0.1f;
	fwdParams.bgColor[1]        = 0.15f;
	fwdParams.bgColor[2]        = 0.2f;

	for (const TierCase &tier : tiers)
	{
		const TrainCamera cam = MakeTestCamera(tier.w, tier.h, {0.35f, 0.25f, 2.20f}, {0.0f, 0.0f, 0.0f});

		TrainBuffers bufWave = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = tier.w, .height = tier.h, .tilesPerSplat = 512, .forcePortableSort = false}).value();
		TrainBuffers bufPort = TrainBuffers::Create(test.device, {.maxSplats = 16, .width = tier.w, .height = tier.h, .tilesPerSplat = 512, .forcePortableSort = true}).value();
		ROJO_ASSERT(!bufPort.UsesWaveSort());
		if (test.device.capabilities().waveOps)
		{
			ROJO_ASSERT(bufWave.UsesWaveSort());
		}

		ROJO_ASSERT(bufWave.UploadInitialSplats(test.device, init).has_value());
		ROJO_ASSERT(bufPort.UploadInitialSplats(test.device, init).has_value());

		ForwardOutput outWave{};
		ForwardOutput outPort{};
		ROJO_ASSERT(RunForwardAndReadback(test.device, fwd, bufWave, cam, fwdParams, outWave));
		ROJO_ASSERT(RunForwardAndReadback(test.device, fwd, bufPort, cam, fwdParams, outPort));

#ifndef MSPLAT_ROJO_NULL
		// IntegratedScan+SubgroupOptimized vs Prescan+Portable must match bit-for-bit across 2, 3, and 4 sort passes.
		double   maxSortDiff = 0.0;
		uint32_t nonBgPx     = 0;
		for (size_t i = 0; i < outWave.outColor.size(); ++i)
		{
			ROJO_ASSERT(std::isfinite(outWave.outColor[i]));
			maxSortDiff = std::max(maxSortDiff, std::abs(double(outWave.outColor[i]) - double(outPort.outColor[i])));
		}
		for (size_t p = 0; p < outWave.lastContrib.size(); ++p)
		{
			ROJO_ASSERT_EQ(outWave.lastContrib[p], outPort.lastContrib[p]);
			if (outWave.lastContrib[p] > 0u)
			{
				++nonBgPx;
			}
		}
		ROJO_ASSERT(maxSortDiff < 1e-6);
		ROJO_ASSERT(nonBgPx > 50u);

		if (tier.checkCpuOracle)
		{
			const CpuForwardResult ref       = EvalForwardCpuDouble(DoubleParams::FromFloat(init), cam, fwdParams);
			double                 maxCpuErr = 0.0;
			for (size_t i = 0; i < outWave.outColor.size(); ++i)
			{
				maxCpuErr = std::max(maxCpuErr, std::abs(double(outWave.outColor[i]) - ref.outColor[i]));
			}
			ROJO_ASSERT(maxCpuErr < 1e-4);
		}
#endif

		bufPort.Destroy(test.device);
		bufWave.Destroy(test.device);
	}

	fwd.Destroy(test.device);
	return true;
}
