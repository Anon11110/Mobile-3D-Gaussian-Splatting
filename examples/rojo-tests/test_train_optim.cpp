#include "test_support.h"
#include "train_densify.h"
#include "train_loss.h"
#include "train_optimizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace
{

using namespace msplat::rojo::test;
using namespace msplat::rojo::train;

constexpr double kSsimW0 = 0.384397341753;
constexpr double kSsimW1 = 0.3078013291235;

uint32_t PackRgba8(float r, float g, float b, float a = 1.0f)
{
	auto toU8 = [](float v) -> uint32_t {
		return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)) & 0xFFu;
	};
	return toU8(r) | (toU8(g) << 8) | (toU8(b) << 16) | (toU8(a) << 24);
}

uint16_t FloatToHalf(float value)
{
	const uint32_t bits = std::bit_cast<uint32_t>(value);
	const uint32_t sign = (bits >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
	uint32_t       mant = bits & 0x7FFFFFu;
	if (exp <= 0)
	{
		if (exp < -10)
		{
			return static_cast<uint16_t>(sign);
		}
		mant |= 0x800000u;
		const uint32_t shift = static_cast<uint32_t>(14 - exp);
		return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
	}
	if (exp >= 31)
	{
		return static_cast<uint16_t>(sign | 0x7BFFu);
	}
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

uint32_t PackHalf2(float a, float b)
{
	return static_cast<uint32_t>(FloatToHalf(a)) | (static_cast<uint32_t>(FloatToHalf(b)) << 16);
}

struct CpuLossResult
{
	double total = 0.0;
	double l1    = 0.0;
	double dssim = 0.0;
	double mse   = 0.0;
};

CpuLossResult EvalCpuLossDouble(const std::vector<double> &predRgb, const std::vector<double> &gtRgb,
                                uint32_t width, uint32_t height, const TrainLossParams &params)
{
	const double invPix  = 1.0 / (static_cast<double>(width) * static_cast<double>(height));
	const double invElem = invPix / 3.0;
	const bool   useSsim = params.enableSsim && params.lambdaSsim != 0.0f;
	const bool   useL2   = params.enableL2 && params.lambdaL2 != 0.0f;

	auto sample = [&](const std::vector<double> &img, int x, int y, int ch) -> double {
		if (x < 0 || x >= static_cast<int>(width) || y < 0 || y >= static_cast<int>(height))
		{
			return 0.0;
		}
		return img[(static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 3 + static_cast<size_t>(ch)];
	};

	double sumL1    = 0.0;
	double sumMse   = 0.0;
	double sumDssim = 0.0;

	for (uint32_t y = 0; y < height; ++y)
	{
		for (uint32_t x = 0; x < width; ++x)
		{
			for (int ch = 0; ch < 3; ++ch)
			{
				const double p    = sample(predRgb, static_cast<int>(x), static_cast<int>(y), ch);
				const double g    = sample(gtRgb, static_cast<int>(x), static_cast<int>(y), ch);
				const double diff = p - g;
				sumL1 += std::abs(diff);
				sumMse += diff * diff;

				if (useSsim)
				{
					double mu1 = 0.0, e11 = 0.0, mu2 = 0.0, e22 = 0.0, e12 = 0.0;
					for (int dy = -1; dy <= 1; ++dy)
					{
						const double wy = (dy == 0) ? kSsimW0 : kSsimW1;
						for (int dx = -1; dx <= 1; ++dx)
						{
							const double wx = (dx == 0) ? kSsimW0 : kSsimW1;
							const double w  = wx * wy;
							const double xv = sample(predRgb, static_cast<int>(x) + dx, static_cast<int>(y) + dy, ch);
							const double yv = sample(gtRgb, static_cast<int>(x) + dx, static_cast<int>(y) + dy, ch);
							mu1 += w * xv;
							e11 += w * xv * xv;
							mu2 += w * yv;
							e22 += w * yv * yv;
							e12 += w * xv * yv;
						}
					}
					const double sig1  = e11 - mu1 * mu1;
					const double sig2  = e22 - mu2 * mu2;
					const double sig12 = e12 - mu1 * mu2;
					const double C     = 2.0 * mu1 * mu2 + static_cast<double>(params.ssimC1);
					const double D     = 2.0 * sig12 + static_cast<double>(params.ssimC2);
					const double A     = mu1 * mu1 + mu2 * mu2 + static_cast<double>(params.ssimC1);
					const double B     = sig1 + sig2 + static_cast<double>(params.ssimC2);
					const double ssim  = (C * D) / (A * B);
					sumDssim += (1.0 - ssim);
				}
			}
		}
	}

	CpuLossResult r{};
	r.l1    = sumL1 * invElem;
	r.mse   = sumMse * invElem;
	r.dssim = useSsim ? (sumDssim * invElem) : 0.0;
	r.total = static_cast<double>(params.lambdaL1) * r.l1 +
	          (useSsim ? static_cast<double>(params.lambdaSsim) * r.dssim : 0.0) +
	          (useL2 ? static_cast<double>(params.lambdaL2) * r.mse : 0.0);
	return r;
}

float DeterministicRand(uint32_t &state)
{
	state = state * 1664525u + 1013904223u;
	return static_cast<float>((state >> 8) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
}

float SigmoidCpu(float x)
{
	return 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f)));
}

}        // namespace

ROJO_TEST(TrainLoss3x3SsimMatchesFiniteDiff)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	TestDevice td;
	ROJO_ASSERT(td.valid);
	rojoRHI::Device &device = td.device;

	// Odd non-multiple of 16x8 exercises interior pixels, tile seams (x=15/16, y=7/8), AND all 4 image edges/corners!
	constexpr uint32_t kWidth        = 23;
	constexpr uint32_t kHeight       = 13;
	constexpr uint32_t kPixels       = kWidth * kHeight;
	constexpr uint32_t kOffsetPixels = 64;        // Non-zero byte offset into gtBuffer

	auto lossCreated = TrainLoss::Create(device, 64, 64);
	ROJO_ASSERT(lossCreated.has_value());
	TrainLoss loss = std::move(*lossCreated);
	ROJO_ASSERT(loss.GpuMemoryBytes() > 0);

	std::vector<float>    predFloat4(kPixels * 4);
	std::vector<uint32_t> gtPacked(kOffsetPixels + kPixels, 0u);
	std::vector<double>   predRgb(kPixels * 3);
	std::vector<double>   gtRgb(kPixels * 3);

	uint32_t rng = 0x12345678u;
	for (uint32_t i = 0; i < kPixels; ++i)
	{
		float pr = 0.05f + 0.90f * DeterministicRand(rng);
		float pg = 0.05f + 0.90f * DeterministicRand(rng);
		float pb = 0.05f + 0.90f * DeterministicRand(rng);
		float gr = DeterministicRand(rng);
		float gg = DeterministicRand(rng);
		float gb = DeterministicRand(rng);

		// Avoid exact pred == gt kinks for L1 finite-diff smoothness.
		if (std::abs(pr - gr) < 0.03f)
			pr = std::clamp(pr + 0.08f, 0.05f, 0.95f);
		if (std::abs(pg - gg) < 0.03f)
			pg = std::clamp(pg + 0.08f, 0.05f, 0.95f);
		if (std::abs(pb - gb) < 0.03f)
			pb = std::clamp(pb + 0.08f, 0.05f, 0.95f);

		const uint32_t packed       = PackRgba8(gr, gg, gb);
		gtPacked[kOffsetPixels + i] = packed;

		predFloat4[i * 4 + 0] = pr;
		predFloat4[i * 4 + 1] = pg;
		predFloat4[i * 4 + 2] = pb;
		predFloat4[i * 4 + 3] = 1.0f;

		predRgb[i * 3 + 0] = static_cast<double>(pr);
		predRgb[i * 3 + 1] = static_cast<double>(pg);
		predRgb[i * 3 + 2] = static_cast<double>(pb);

		gtRgb[i * 3 + 0] = static_cast<double>(packed & 0xFFu) / 255.0;
		gtRgb[i * 3 + 1] = static_cast<double>((packed >> 8) & 0xFFu) / 255.0;
		gtRgb[i * 3 + 2] = static_cast<double>((packed >> 16) & 0xFFu) / 255.0;
	}

	auto predBuf = device.createBuffer({.size = predFloat4.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "test pred"}).value();
	auto gtBuf   = device.createBuffer({.size = gtPacked.size() * sizeof(uint32_t), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "test gt"}).value();
	auto gradBuf = device.createBuffer({.size = predFloat4.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "test dL_dPixels"}).value();
	auto fence   = device.createFence(0, "test-loss-fence").value();

	// Run 3 configurations exercising all 3 readback ring slots:
	// (0) combined L1 + 3x3 SSIM + L2, (1) pure 3x3 SSIM, (2) L1 + L2 (SSIM disabled).
	const std::array<TrainLossParams, 3> configs{{
	    {.lambdaL1 = 0.8f, .lambdaSsim = 0.2f, .lambdaL2 = 0.15f, .ssimC1 = 0.0001f, .ssimC2 = 0.0009f, .enableSsim = true, .enableL2 = true},
	    {.lambdaL1 = 0.0f, .lambdaSsim = 1.0f, .lambdaL2 = 0.0f, .ssimC1 = 0.0001f, .ssimC2 = 0.0009f, .enableSsim = true, .enableL2 = false},
	    {.lambdaL1 = 0.5f, .lambdaSsim = 0.0f, .lambdaL2 = 0.5f, .ssimC1 = 0.0001f, .ssimC2 = 0.0009f, .enableSsim = false, .enableL2 = true},
	}};

	const double gradScaleFloor = 1e-2 / (3.0 * static_cast<double>(kPixels));
	double       worstRelErr    = 0.0;
	double       worstL2RelErr  = 0.0;
	for (uint32_t cfgIdx = 0; cfgIdx < configs.size(); ++cfgIdx)
	{
		const TrainLossParams &params = configs[cfgIdx];
		Transfer               transfer(device);

		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "loss-test");
		transfer.Upload<float>(list, predFloat4, predBuf);
		transfer.Upload<uint32_t>(list, gtPacked, gtBuf);
		list.barrier(std::array{kCopyToCompute});

		loss.Record(device, list, predBuf, gtBuf, uint64_t(kOffsetPixels) * sizeof(uint32_t), gradBuf, kWidth, kHeight, params);
		loss.RecordReadback(list, cfgIdx);
		auto gradRb = transfer.Readback(list, gradBuf, predFloat4.size() * sizeof(float));

		Submit(device, list, fence, cfgIdx + 1u);
		device.wait({fence, cfgIdx + 1u}, UINT64_MAX);

		const TrainLossMetrics gpuMetrics = loss.ReadMetrics(device, cfgIdx);
		const CpuLossResult    cpuMetrics = EvalCpuLossDouble(predRgb, gtRgb, kWidth, kHeight, params);

		ROJO_ASSERT(std::abs(gpuMetrics.totalLoss - cpuMetrics.total) < 1e-5);
		ROJO_ASSERT(std::abs(gpuMetrics.l1Loss - cpuMetrics.l1) < 1e-5);
		ROJO_ASSERT(std::abs(gpuMetrics.ssimLoss - cpuMetrics.dssim) < 1e-5);
		ROJO_ASSERT(std::abs(gpuMetrics.mse - cpuMetrics.mse) < 1e-5);
		const float expectedPsnr = TrainLossMetrics::MseToPsnr(static_cast<float>(cpuMetrics.mse));
		ROJO_ASSERT(std::abs(gpuMetrics.psnr - expectedPsnr) < 1e-3f);

		const std::vector<float> gpuGrads = transfer.Read<float>(gradRb, predFloat4.size());

		// Double-precision central finite differences across EVERY pixel (interior, seam, and edge/corner).
		constexpr double    kEps      = 1e-5;
		std::vector<double> perturbed = predRgb;
		double              maxRelErr = 0.0;
		double              maxAbsErr = 0.0;
		double              sumErrSq  = 0.0;
		double              sumRefSq  = 0.0;

		for (uint32_t i = 0; i < kPixels; ++i)
		{
			for (int ch = 0; ch < 3; ++ch)
			{
				const size_t idx  = static_cast<size_t>(i) * 3 + static_cast<size_t>(ch);
				const double orig = perturbed[idx];

				perturbed[idx]     = orig + kEps;
				const double lPlus = EvalCpuLossDouble(perturbed, gtRgb, kWidth, kHeight, params).total;

				perturbed[idx]      = orig - kEps;
				const double lMinus = EvalCpuLossDouble(perturbed, gtRgb, kWidth, kHeight, params).total;

				perturbed[idx] = orig;

				const double fdGrad  = (lPlus - lMinus) / (2.0 * kEps);
				const double gpuGrad = static_cast<double>(gpuGrads[i * 4 + static_cast<uint32_t>(ch)]);
				const double absErr  = std::abs(gpuGrad - fdGrad);
				const double relErr  = absErr / std::max({std::abs(fdGrad), std::abs(gpuGrad), gradScaleFloor});
				maxAbsErr            = std::max(maxAbsErr, absErr);
				maxRelErr            = std::max(maxRelErr, relErr);
				sumErrSq += absErr * absErr;
				sumRefSq += fdGrad * fdGrad;
			}
		}
		const double l2RelErr = std::sqrt(sumErrSq) / std::max(std::sqrt(sumRefSq), 1e-12);
		worstRelErr           = std::max(worstRelErr, maxRelErr);
		worstL2RelErr         = std::max(worstL2RelErr, l2RelErr);
		ROJO_ASSERT(maxRelErr < 1e-4);
		ROJO_ASSERT(l2RelErr < 1e-5);
	}

	std::cout << "  [TrainLoss3x3SsimMatchesFiniteDiff] 23x13 worst elem relErr=" << worstRelErr
	          << " l2RelErr=" << worstL2RelErr << std::endl;

	device.destroy(fence);
	device.destroy(predBuf);
	device.destroy(gtBuf);
	device.destroy(gradBuf);
	loss.Destroy(device);
	return true;
#endif
}

ROJO_TEST(TrainAdamFp16MatchesFp32Reference)
{
	// Part 1: Verify CPU TrainOptimizer schedules (exponential LR, bias corrections, progressive SH & mip).
	{
		TrainConfig cfg{};
		cfg.totalSteps                = 1000;
		cfg.hyper.lrPosInit           = 0.00016f;
		cfg.hyper.lrPosFinal          = 0.0000016f;
		cfg.hyper.shDegreeMax         = 3;
		cfg.hyper.shWarmupInterval    = 250;
		cfg.hyper.progressiveResStep1 = 200;
		cfg.hyper.progressiveResStep2 = 600;
		cfg.hyper.densifyStartStep    = 100;
		cfg.hyper.densifyStopStep     = 800;
		cfg.hyper.densifyInterval     = 100;
		cfg.hyper.opacityDecayStep    = 300;

		const float bg[3] = {0.0f, 0.0f, 0.0f};
		const auto  s0    = TrainOptimizer::BuildStepParams(cfg, 0, 2.0f, bg);
		const auto  s500  = TrainOptimizer::BuildStepParams(cfg, 500, 2.0f, bg);
		const auto  s1000 = TrainOptimizer::BuildStepParams(cfg, 1000, 2.0f, bg);

		ROJO_ASSERT(std::abs(s0.lrPos - 0.00016f * 2.0f) < 1e-7f);
		ROJO_ASSERT(std::abs(s1000.lrPos - 0.0000016f * 2.0f) < 1e-8f);
		// Geometric midpoint of 1.6e-4 and 1.6e-6 is 1.6e-5 (* 2.0 = 3.2e-5).
		ROJO_ASSERT(std::abs(s500.lrPos - 0.000016f * 2.0f) < 1e-7f);

		ROJO_ASSERT_EQ(0u, s0.activeShDegree);
		ROJO_ASSERT_EQ(2u, s500.activeShDegree);
		ROJO_ASSERT_EQ(3u, s1000.activeShDegree);
		ROJO_ASSERT_EQ(2u, s0.mipLevel);
		ROJO_ASSERT_EQ(1u, s500.mipLevel);
		ROJO_ASSERT_EQ(0u, s1000.mipLevel);

		ROJO_ASSERT(TrainOptimizer::ShouldDensify(cfg, 200));
		ROJO_ASSERT(!TrainOptimizer::ShouldDensify(cfg, 250));
		ROJO_ASSERT(TrainOptimizer::ShouldDecayOpacity(cfg, 300));
		ROJO_ASSERT(!TrainOptimizer::ShouldDecayOpacity(cfg, 200));

		// Bias correction check for InstantGS fast betas.
		const float c1 = TrainOptimizer::InvBiasCorr1(0.6f, 1);
		const float c2 = TrainOptimizer::InvSqrtBiasCorr2(0.9985f, 1);
		ROJO_ASSERT(std::abs(c1 - 1.0f / 0.4f) < 1e-5f);
		ROJO_ASSERT(std::abs(c2 - 1.0f / std::sqrt(0.0015f)) < 1e-4f);
	}

#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	// Part 2: GPU multi-step verification for all 5 modes (scalar, RGB shared-sqrt(v), entropy reg, scale reg, quat renorm).
	TestDevice td;
	ROJO_ASSERT(td.valid);
	rojoRHI::Device &device = td.device;

	auto densifyCreated = TrainDensify::Create(device, 256);
	ROJO_ASSERT(densifyCreated.has_value());
	TrainDensify densify = std::move(*densifyCreated);

	constexpr uint32_t kCount = 64;
	constexpr uint32_t kSteps = 25;
	constexpr float    kLr    = 0.01f;
	constexpr float    kBeta1 = 0.6f;
	constexpr float    kBeta2 = 0.9985f;
	constexpr float    kEps   = 1e-8f;

	auto     fence    = device.createFence(0, "adam-test-fence").value();
	uint64_t fenceVal = 0;

	// --- Mode 0: Scalar FP16 (m, sqrt(v)) Adam ---
	{
		std::vector<float>    params(kCount), refParams(kCount), refM(kCount, 0.0f), refV(kCount, 0.0f);
		std::vector<float>    grads(kCount);
		std::vector<uint32_t> moments(kCount, 0u);
		uint32_t              rng = 0xCAFE0001u;
		for (uint32_t i = 0; i < kCount; ++i)
		{
			params[i] = refParams[i] = -2.0f + 4.0f * DeterministicRand(rng);
		}

		auto pBuf = device.createBuffer({.size = kCount * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam0 p"}).value();
		auto gBuf = device.createBuffer({.size = kCount * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam0 g"}).value();
		auto mBuf = device.createBuffer({.size = kCount * sizeof(uint32_t), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam0 m"}).value();

		Transfer initTx(device);
		device.beginFrame();
		auto initList = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam0-init");
		initTx.Upload<float>(initList, params, pBuf);
		initTx.Upload<uint32_t>(initList, moments, mBuf);
		Submit(device, initList, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		for (uint32_t step = 1; step <= kSteps; ++step)
		{
			const float invC1 = TrainOptimizer::InvBiasCorr1(kBeta1, step);
			const float invC2 = TrainOptimizer::InvSqrtBiasCorr2(kBeta2, step);
			for (uint32_t i = 0; i < kCount; ++i)
			{
				// Include tiny 1080p-scale gradients (1e-6) alongside medium/large gradients to verify zero FP16 moment underflow!
				const float scale = (i % 4 == 0) ? 1e-6f : ((i % 4 == 1) ? 0.005f : ((i % 4 == 2) ? 0.25f : 2.0f));
				grads[i]          = scale * (2.0f * DeterministicRand(rng) - 1.0f);

				refM[i]        = kBeta1 * refM[i] + (1.0f - kBeta1) * grads[i];
				refV[i]        = kBeta2 * refV[i] + (1.0f - kBeta2) * grads[i] * grads[i];
				const float mh = refM[i] * invC1;
				const float vh = std::sqrt(refV[i]) * invC2;
				refParams[i] -= kLr * mh / (vh + kEps);
			}

			Transfer tx(device);
			device.beginFrame();
			auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam0-step");
			tx.Upload<float>(list, grads, gBuf);
			list.barrier(std::array{kCopyToCompute});

			TrainAdamTestRoot root{};
			root.params           = device.address(pBuf);
			root.grads            = device.address(gBuf);
			root.moments          = device.address(mBuf);
			root.count            = kCount;
			root.mode             = 0u;
			root.lr               = kLr;
			root.beta1            = kBeta1;
			root.beta2            = kBeta2;
			root.eps              = kEps;
			root.invBiasCorr1     = invC1;
			root.invSqrtBiasCorr2 = invC2;
			densify.RecordAdamTest(device, list, root, pBuf, gBuf, mBuf);
			Submit(device, list, fence, ++fenceVal);
			device.wait({fence, fenceVal}, UINT64_MAX);
		}

		Transfer rbTx(device);
		device.beginFrame();
		auto rbList = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam0-rb");
		auto rb     = rbTx.Readback(rbList, pBuf, kCount * sizeof(float));
		Submit(device, rbList, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto gpuParams = rbTx.Read<float>(rb, kCount);
		float      maxDiff   = 0.0f;
		for (uint32_t i = 0; i < kCount; ++i)
		{
			maxDiff = std::max(maxDiff, std::abs(gpuParams[i] - refParams[i]));
		}
		ROJO_ASSERT(maxDiff < 5e-4f);

		device.destroy(pBuf);
		device.destroy(gBuf);
		device.destroy(mBuf);
	}

	// --- Mode 1: Shared-RGB sqrt(v) FP16 Adam ---
	{
		std::vector<float>    params(kCount * 4, 0.0f), refParams(kCount * 4, 0.0f);
		std::vector<float>    refM(kCount * 3, 0.0f), refV(kCount, 0.0f);
		std::vector<float>    grads(kCount * 4, 0.0f);
		std::vector<uint32_t> moments(kCount * 2, 0u);
		uint32_t              rng = 0xCAFE0002u;
		for (uint32_t i = 0; i < kCount; ++i)
		{
			for (uint32_t c = 0; c < 3; ++c)
			{
				params[i * 4 + c] = refParams[i * 4 + c] = -1.0f + 2.0f * DeterministicRand(rng);
			}
		}

		auto pBuf = device.createBuffer({.size = params.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam1 p"}).value();
		auto gBuf = device.createBuffer({.size = grads.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam1 g"}).value();
		auto mBuf = device.createBuffer({.size = moments.size() * sizeof(uint32_t), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam1 m"}).value();

		Transfer initTx(device);
		device.beginFrame();
		auto initList = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam1-init");
		initTx.Upload<float>(initList, params, pBuf);
		initTx.Upload<uint32_t>(initList, moments, mBuf);
		Submit(device, initList, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		for (uint32_t step = 1; step <= kSteps; ++step)
		{
			const float invC1 = TrainOptimizer::InvBiasCorr1(kBeta1, step);
			const float invC2 = TrainOptimizer::InvSqrtBiasCorr2(kBeta2, step);
			for (uint32_t i = 0; i < kCount; ++i)
			{
				float g2Sum = 0.0f;
				for (uint32_t c = 0; c < 3; ++c)
				{
					const float gv   = 0.5f * (2.0f * DeterministicRand(rng) - 1.0f);
					grads[i * 4 + c] = gv;
					refM[i * 3 + c]  = kBeta1 * refM[i * 3 + c] + (1.0f - kBeta1) * gv;
					g2Sum += gv * gv;
				}
				refV[i]        = kBeta2 * refV[i] + (1.0f - kBeta2) * (g2Sum / 3.0f);
				const float vh = std::sqrt(refV[i]) * invC2;
				for (uint32_t c = 0; c < 3; ++c)
				{
					refParams[i * 4 + c] -= kLr * (refM[i * 3 + c] * invC1) / (vh + kEps);
				}
			}

			Transfer tx(device);
			device.beginFrame();
			auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam1-step");
			tx.Upload<float>(list, grads, gBuf);
			list.barrier(std::array{kCopyToCompute});

			TrainAdamTestRoot root{};
			root.params           = device.address(pBuf);
			root.grads            = device.address(gBuf);
			root.moments          = device.address(mBuf);
			root.count            = kCount;
			root.mode             = 1u;
			root.lr               = kLr;
			root.beta1            = kBeta1;
			root.beta2            = kBeta2;
			root.eps              = kEps;
			root.invBiasCorr1     = invC1;
			root.invSqrtBiasCorr2 = invC2;
			densify.RecordAdamTest(device, list, root, pBuf, gBuf, mBuf);
			Submit(device, list, fence, ++fenceVal);
			device.wait({fence, fenceVal}, UINT64_MAX);
		}

		Transfer rbTx(device);
		device.beginFrame();
		auto rbList = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam1-rb");
		auto rb     = rbTx.Readback(rbList, pBuf, params.size() * sizeof(float));
		Submit(device, rbList, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto gpuParams = rbTx.Read<float>(rb, params.size());
		float      maxDiff   = 0.0f;
		for (uint32_t i = 0; i < kCount; ++i)
		{
			for (uint32_t c = 0; c < 3; ++c)
			{
				maxDiff = std::max(maxDiff, std::abs(gpuParams[i * 4 + c] - refParams[i * 4 + c]));
			}
		}
		ROJO_ASSERT(maxDiff < 5e-4f);

		device.destroy(pBuf);
		device.destroy(gBuf);
		device.destroy(mBuf);
	}

	// --- Mode 2 (Binary-Entropy Opacity Reg), Mode 3 (Exponential Scale Reg), Mode 4 (Quaternion Renorm) ---
	{
		// Mode 2: zero external grad, entropy reg must push logit > 0 up and logit < 0 down, and skip saturated |logit| = 16.
		std::vector<float>    opParams = {-1.2f, -0.3f, 0.3f, 1.2f, -16.0f, 16.0f};
		std::vector<float>    opRef    = opParams;
		std::vector<float>    opGrads(opParams.size(), 0.0f);
		std::vector<uint32_t> opMom(opParams.size(), 0u);
		const float           entWeight = 0.05f;
		const float           invC1     = TrainOptimizer::InvBiasCorr1(kBeta1, 1);
		const float           invC2     = TrainOptimizer::InvSqrtBiasCorr2(kBeta2, 1);

		for (size_t i = 0; i < opRef.size(); ++i)
		{
			const float o = SigmoidCpu(opRef[i]);
			const float g = (o <= 1e-6f || o >= 1.0f - 1e-6f) ? 0.0f : (-entWeight * o * (1.0f - o) * opRef[i]);
			const float m = (1.0f - kBeta1) * g;
			const float v = (1.0f - kBeta2) * g * g;
			opRef[i] -= kLr * (m * invC1) / (std::sqrt(v) * invC2 + kEps);
		}

		auto pBuf = device.createBuffer({.size = opParams.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam2 p"}).value();
		auto gBuf = device.createBuffer({.size = opGrads.size() * sizeof(float), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam2 g"}).value();
		auto mBuf = device.createBuffer({.size = opMom.size() * sizeof(uint32_t), .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam2 m"}).value();

		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam2");
		tx.Upload<float>(list, opParams, pBuf);
		tx.Upload<float>(list, opGrads, gBuf);
		tx.Upload<uint32_t>(list, opMom, mBuf);
		list.barrier(std::array{kCopyToCompute});

		TrainAdamTestRoot root{};
		root.params           = device.address(pBuf);
		root.grads            = device.address(gBuf);
		root.moments          = device.address(mBuf);
		root.count            = static_cast<uint32_t>(opParams.size());
		root.mode             = 2u;
		root.lr               = kLr;
		root.beta1            = kBeta1;
		root.beta2            = kBeta2;
		root.eps              = kEps;
		root.invBiasCorr1     = invC1;
		root.invSqrtBiasCorr2 = invC2;
		root.pad0             = std::bit_cast<uint32_t>(entWeight);
		densify.RecordAdamTest(device, list, root, pBuf, gBuf, mBuf);
		list.barrier(std::array{kComputeToCopy});
		auto rb = tx.Readback(list, pBuf, opParams.size() * sizeof(float));
		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto gpuOp = tx.Read<float>(rb, opParams.size());
		ROJO_ASSERT(gpuOp[0] < opParams[0]);
		ROJO_ASSERT(gpuOp[1] < opParams[1]);
		ROJO_ASSERT(gpuOp[2] > opParams[2]);
		ROJO_ASSERT(gpuOp[3] > opParams[3]);
		ROJO_ASSERT(std::abs(gpuOp[4] - opParams[4]) < 1e-6f);
		ROJO_ASSERT(std::abs(gpuOp[5] - opParams[5]) < 1e-6f);
		for (size_t i = 0; i < opRef.size(); ++i)
		{
			ROJO_ASSERT(std::abs(gpuOp[i] - opRef[i]) < 1e-4f);
		}
		device.destroy(pBuf);
		device.destroy(gBuf);
		device.destroy(mBuf);

		// Mode 3: Exponential scale regularization shrinks logScale and matches FP32 reference.
		std::vector<float>    scParams = {-1.0f, 0.5f, 2.0f, 0.0f};
		std::vector<float>    scGrads  = {0.0f, 0.0f, 0.0f, 0.0f};
		std::vector<uint32_t> scMom(4, 0u);
		const float           scWeight = 0.02f;

		auto spBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam3 p"}).value();
		auto sgBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam3 g"}).value();
		auto smBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam3 m"}).value();

		Transfer stx(device);
		device.beginFrame();
		auto slist = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam3");
		stx.Upload<float>(slist, scParams, spBuf);
		stx.Upload<float>(slist, scGrads, sgBuf);
		stx.Upload<uint32_t>(slist, scMom, smBuf);
		slist.barrier(std::array{kCopyToCompute});

		root.params  = device.address(spBuf);
		root.grads   = device.address(sgBuf);
		root.moments = device.address(smBuf);
		root.count   = 1u;
		root.mode    = 3u;
		root.pad0    = std::bit_cast<uint32_t>(scWeight);
		densify.RecordAdamTest(device, slist, root, spBuf, sgBuf, smBuf);
		slist.barrier(std::array{kComputeToCopy});
		auto srb = stx.Readback(slist, spBuf, 16);
		Submit(device, slist, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto gpuSc = stx.Read<float>(srb, 4);
		for (int c = 0; c < 3; ++c)
		{
			const float g   = scWeight * std::exp(scParams[c]);
			const float ref = scParams[c] - kLr * ((1.0f - kBeta1) * g * invC1) / (std::sqrt((1.0f - kBeta2) * g * g) * invC2 + kEps);
			ROJO_ASSERT(gpuSc[c] < scParams[c]);
			ROJO_ASSERT(std::abs(gpuSc[c] - ref) < 1e-4f);
		}
		device.destroy(spBuf);
		device.destroy(sgBuf);
		device.destroy(smBuf);

		// Mode 4: Quaternion Adam + unit-norm re-normalization.
		std::vector<float>    qParams = {0.1f, -0.2f, 0.3f, 0.9f};
		std::vector<float>    qGrads  = {0.4f, -0.5f, 0.2f, 0.1f};
		std::vector<uint32_t> qMom(4, 0u);
		auto                  qpBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam4 p"}).value();
		auto                  qgBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam4 g"}).value();
		auto                  qmBuf = device.createBuffer({.size = 16, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "adam4 m"}).value();

		Transfer qtx(device);
		device.beginFrame();
		auto qlist = device.acquireCommandList(rojoRHI::QueueType::Graphics, "adam4");
		qtx.Upload<float>(qlist, qParams, qpBuf);
		qtx.Upload<float>(qlist, qGrads, qgBuf);
		qtx.Upload<uint32_t>(qlist, qMom, qmBuf);
		qlist.barrier(std::array{kCopyToCompute});

		root.params  = device.address(qpBuf);
		root.grads   = device.address(qgBuf);
		root.moments = device.address(qmBuf);
		root.count   = 1u;
		root.mode    = 4u;
		root.pad0    = 0u;
		densify.RecordAdamTest(device, qlist, root, qpBuf, qgBuf, qmBuf);
		qlist.barrier(std::array{kComputeToCopy});
		auto qrb = qtx.Readback(qlist, qpBuf, 16);
		Submit(device, qlist, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto  gpuQ  = qtx.Read<float>(qrb, 4);
		const float qNorm = std::sqrt(gpuQ[0] * gpuQ[0] + gpuQ[1] * gpuQ[1] + gpuQ[2] * gpuQ[2] + gpuQ[3] * gpuQ[3]);
		ROJO_ASSERT(std::abs(qNorm - 1.0f) < 1e-5f);
		device.destroy(qpBuf);
		device.destroy(qgBuf);
		device.destroy(qmBuf);
	}

	device.destroy(fence);
	densify.Destroy(device);
	return true;
#endif
}

ROJO_TEST(TrainDensifyClonesSplitsPrunesAndCompacts)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	TestDevice td;
	ROJO_ASSERT(td.valid);
	rojoRHI::Device &device = td.device;

	constexpr uint32_t kStartSplats = 64;
	constexpr uint32_t kCapacity    = 96;

	auto densifyCreated = TrainDensify::Create(device, kCapacity);
	ROJO_ASSERT(densifyCreated.has_value());
	TrainDensify densify = std::move(*densifyCreated);
	ROJO_ASSERT(densify.GpuMemoryBytes() > 0);

	// Allocate standalone GPU buffers matching TrainBuffers layout.
	auto makeBuf = [&](uint64_t bytes, const char *label) {
		return device.createBuffer({.size = bytes, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = label}).value();
	};
	TrainDensifyBufferView view{};
	view.posOpacity   = makeBuf(kCapacity * 4u * sizeof(float), "densify posOpacity");
	view.logScale     = makeBuf(kCapacity * 4u * sizeof(float), "densify logScale");
	view.quat         = makeBuf(kCapacity * 4u * sizeof(float), "densify quat");
	view.shDC         = makeBuf(kCapacity * 4u * sizeof(float), "densify shDC");
	view.shRest       = makeBuf(kCapacity * kShRestStride * sizeof(float), "densify shRest");
	view.adamGeom     = makeBuf(kCapacity * kAdamGeomWords * sizeof(uint32_t), "densify adamGeom");
	view.adamShDC     = makeBuf(kCapacity * 2u * sizeof(uint32_t), "densify adamShDC");
	view.adamShRest   = makeBuf(kCapacity * kAdamShRestUint2s * 2u * sizeof(uint32_t), "densify adamShRest");
	view.densifyStats = makeBuf(kCapacity * 4u * sizeof(float), "densify stats");
	view.activeCount  = makeBuf(4u * sizeof(uint32_t), "densify activeCount");
	view.activeSplats = kStartSplats;
	view.maxSplats    = kCapacity;

	auto     fence    = device.createFence(0, "densify-test-fence").value();
	uint64_t fenceVal = 0;

	// --- Subtest A: Multiplicative Opacity Decay + Adam Opacity Moment Reset ---
	{
		std::vector<float>    po(kCapacity * 4, 0.0f);
		std::vector<uint32_t> adamG(kCapacity * kAdamGeomWords, 0u);
		for (uint32_t i = 0; i < kStartSplats; ++i)
		{
			po[i * 4 + 3]                  = -1.0f + 0.06f * static_cast<float>(i);
			adamG[i * kAdamGeomWords + 3u] = PackHalf2(0.25f, 0.5f);
			adamG[i * kAdamGeomWords + 0u] = PackHalf2(0.1f, 0.2f);
		}

		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "decay-test");
		tx.Upload<float>(list, po, view.posOpacity);
		tx.Upload<uint32_t>(list, adamG, view.adamGeom);
		list.barrier(std::array{kCopyToCompute});
		densify.RecordOpacityDecay(device, list, view, 0.9f);
		list.barrier(std::array{kComputeToCopy});
		auto rbPo   = tx.Readback(list, view.posOpacity, kStartSplats * 4u * sizeof(float));
		auto rbAdam = tx.Readback(list, view.adamGeom, kStartSplats * kAdamGeomWords * sizeof(uint32_t));
		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const auto gotPo   = tx.Read<float>(rbPo, kStartSplats * 4u);
		const auto gotAdam = tx.Read<uint32_t>(rbAdam, kStartSplats * kAdamGeomWords);
		for (uint32_t i = 0; i < kStartSplats; ++i)
		{
			const float expectedP = SigmoidCpu(po[i * 4 + 3]) * 0.9f;
			const float actualP   = SigmoidCpu(gotPo[i * 4 + 3]);
			ROJO_ASSERT(std::abs(actualP - expectedP) < 1e-5f);
			ROJO_ASSERT_EQ(0u, gotAdam[i * kAdamGeomWords + 3u]);
			ROJO_ASSERT_EQ(adamG[i * kAdamGeomWords + 0u], gotAdam[i * kAdamGeomWords + 0u]);
		}
	}

	// --- Subtest B: Clone + Long-Axis Split + Hard Prune + Exact 3-Pass Quantile Prune + Compaction ---
	{
		std::vector<float>    po(kCapacity * 4, 0.0f);
		std::vector<float>    ls(kCapacity * 4, 0.0f);
		std::vector<float>    qt(kCapacity * 4, 0.0f);
		std::vector<float>    dc(kCapacity * 4, 0.0f);
		std::vector<float>    shR(kCapacity * kShRestStride, 0.0f);
		std::vector<uint32_t> adamG(kCapacity * kAdamGeomWords, 0u);
		std::vector<uint32_t> adamDC(kCapacity * 2u, 0u);
		std::vector<uint32_t> adamSH(kCapacity * kAdamShRestUint2s * 2u, 0u);
		std::vector<float>    stats(kCapacity * 4, 0.0f);

		TrainDensifyParams params{};
		params.gradThreshold       = 0.01f;
		params.splitScaleThreshold = 0.05f;
		params.minOpacityLogit     = -5.293f;
		params.maxLogScale         = 3.0f;
		params.splitShrinkLog      = std::log(1.6f);
		params.pruneFraction       = 0.25f;        // floor(0.25 * 64) = 16 quantile-pruned!
		params.useAbsGrad          = true;
		params.useAdamPruneScore   = true;

		// Layout of 64 initial splats:
		//  [0..5]   (6)  small high-absGrad (conflicting dir r=0.1 -> consistency weight > 5x) -> CLONE (+6)
		//  [6..11]  (6)  large high-absGrad rotated 90 deg about Z -> LONG-AXIS SPLIT (+6)
		//  [12..16] (5)  hard-dead (2 low-opacity, 2 oversized scale, 1 NaN pos) -> HARD PRUNE (-5)
		//  [17..63] (47) eligible splats with varied Adam-v scores + intentional ties -> QUANTILE PRUNE (-16)
		// Expected postCloneCount = 64 + 12 = 76; expected final compacted count = 76 - 5 - 16 = 55!

		const float                            sInvSqrt2 = std::sqrt(0.5f);
		std::vector<uint32_t>                  eligibleScoreKeys;
		std::unordered_map<uint32_t, uint32_t> tagToScoreKey;

		for (uint32_t i = 0; i < kStartSplats; ++i)
		{
			po[i * 4 + 0] = static_cast<float>(i) * 1.0f;
			po[i * 4 + 1] = 0.5f;
			po[i * 4 + 2] = -0.5f;
			po[i * 4 + 3] = 1.0f;        // sigmoid(1.0) ~= 0.731

			ls[i * 4 + 0] = std::log(0.02f);
			ls[i * 4 + 1] = std::log(0.02f);
			ls[i * 4 + 2] = std::log(0.02f);

			qt[i * 4 + 3] = 1.0f;        // identity quat (0,0,0,1)

			// Unique tag stored in shDC.x, shRest[0], adamShDC.x, adamShRest[0] to verify compaction integrity!
			dc[i * 4 + 0]                      = static_cast<float>(1000u + i);
			shR[i * kShRestStride + 0]         = static_cast<float>(2000u + i);
			shR[i * kShRestStride + 44]        = static_cast<float>(3000u + i);
			adamDC[i * 2u + 0u]                = 0xA0000000u + i;
			adamSH[i * kAdamShRestUint2s * 2u] = 0xB0000000u + i;
			adamG[i * kAdamGeomWords + 11u]    = 10u;        // splatStep = 10

			if (i < 6)
			{
				// Small splat: raw meanGrad = 0.0005 (< 0.01), meanAbsGrad = 0.005, r = 0.1 -> w = 0.8 + 25*0.9^15 ~= 5.95
				// score ~= 0.0297 >= 0.01 -> CLONE!
				stats[i * 4 + 0]               = 0.0005f * 4.0f;
				stats[i * 4 + 1]               = 0.005f * 4.0f;
				stats[i * 4 + 2]               = 4.0f;
				adamG[i * kAdamGeomWords + 3u] = PackHalf2(0.1f, 0.5f);
			}
			else if (i < 12)
			{
				// Large splat: rotated 90 deg about Z (local +X maps to world +Y!), longest axis is X (scale = 0.20).
				ls[i * 4 + 0] = std::log(0.20f);
				ls[i * 4 + 1] = std::log(0.04f);
				ls[i * 4 + 2] = std::log(0.03f);
				qt[i * 4 + 0] = 0.0f;
				qt[i * 4 + 1] = 0.0f;
				qt[i * 4 + 2] = sInvSqrt2;
				qt[i * 4 + 3] = sInvSqrt2;

				stats[i * 4 + 0]               = 0.02f * 2.0f;
				stats[i * 4 + 1]               = 0.02f * 2.0f;
				stats[i * 4 + 2]               = 2.0f;
				adamG[i * kAdamGeomWords + 3u] = PackHalf2(0.1f, 0.5f);
			}
			else if (i < 17)
			{
				// Hard-dead splats.
				if (i == 12 || i == 13)
					po[i * 4 + 3] = -8.0f;        // below minOpacityLogit
				else if (i == 14 || i == 15)
					ls[i * 4 + 1] = 3.5f;        // above maxLogScale
				else
					po[i * 4 + 0] = std::numeric_limits<float>::quiet_NaN();
			}
			else
			{
				// Eligible splats [17..63]: assign known sqrtV in FP16, with a 5-way tie around the 16th rank!
				const uint32_t rankIdx = i - 17u;        // 0..46
				// Group ranks 14..18 into an exact tie to exercise tie-breaking budget!
				const uint32_t effectiveRank = (rankIdx >= 14u && rankIdx <= 18u) ? 15u : rankIdx;
				// Scramble order across indices so histogram isn't trivially sorted.
				const float    sqrtV           = 0.01f + 0.02f * static_cast<float>(effectiveRank);
				const uint32_t packedOp        = PackHalf2(0.0f, sqrtV * kTrainMomentScale);
				adamG[i * kAdamGeomWords + 3u] = packedOp;

				// Mirror GPU score calculation exactly for CPU quantile reference check.
				// Re-unpack scaled FP16 value (dividing by kTrainMomentScale) to match unpackMomentHalf2 exactly.
				const uint16_t h16  = static_cast<uint16_t>(packedOp >> 16);
				const int      e    = ((h16 >> 10) & 0x1F) - 15;
				const int      m    = h16 & 0x3FF;
				const float    sv   = std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e) / kTrainMomentScale;
				const float    v    = sv * sv;
				const float    vHat = v / std::max(1.0f - std::pow(0.9985f, 10.0f), 1e-6f);
				const float    p    = SigmoidCpu(po[i * 4 + 3]);
				const float    sc   = vHat / std::max((1.0f - p) * (1.0f - p), 1e-6f);
				const uint32_t key  = std::bit_cast<uint32_t>(sc);
				eligibleScoreKeys.push_back(key);
				tagToScoreKey[1000u + i] = key;
			}
		}

		// CPU sort to find exact expected 16th-smallest quantile threshold (0-indexed [15]).
		std::vector<uint32_t> sortedKeys = eligibleScoreKeys;
		std::sort(sortedKeys.begin(), sortedKeys.end());
		constexpr uint32_t kTargetPrune      = 16u;
		const uint32_t     expectedThreshold = sortedKeys[kTargetPrune - 1u];

		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "densify-full-test");
		tx.Upload<float>(list, po, view.posOpacity);
		tx.Upload<float>(list, ls, view.logScale);
		tx.Upload<float>(list, qt, view.quat);
		tx.Upload<float>(list, dc, view.shDC);
		tx.Upload<float>(list, shR, view.shRest);
		tx.Upload<uint32_t>(list, adamG, view.adamGeom);
		tx.Upload<uint32_t>(list, adamDC, view.adamShDC);
		tx.Upload<uint32_t>(list, adamSH, view.adamShRest);
		tx.Upload<float>(list, stats, view.densifyStats);
		list.barrier(std::array{kCopyToCompute});

		densify.RecordDensifyAndPrune(device, list, view, params);
		// RecordDensifyAndPrune ended with ComputeToCopyRead + copyBuffer; read back compacted state.
		auto rbHist   = tx.Readback(list, densify.HistogramBuffer(), TrainDensify::kHistogramWords * sizeof(uint32_t));
		auto rbPo     = tx.Readback(list, view.posOpacity, kCapacity * 4u * sizeof(float));
		auto rbLs     = tx.Readback(list, view.logScale, kCapacity * 4u * sizeof(float));
		auto rbDc     = tx.Readback(list, view.shDC, kCapacity * 4u * sizeof(float));
		auto rbShR    = tx.Readback(list, view.shRest, kCapacity * kShRestStride * sizeof(float));
		auto rbAdamDC = tx.Readback(list, view.adamShDC, kCapacity * 2u * sizeof(uint32_t));
		auto rbStats  = tx.Readback(list, view.densifyStats, kCapacity * 4u * sizeof(float));
		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		const uint32_t updatedCount = densify.ReadUpdatedSplatCount(device);
		const auto     gotHist      = tx.Read<uint32_t>(rbHist, TrainDensify::kHistogramWords);
		const auto     gotPo        = tx.Read<float>(rbPo, kCapacity * 4u);
		const auto     gotLs        = tx.Read<float>(rbLs, kCapacity * 4u);
		const auto     gotDc        = tx.Read<float>(rbDc, kCapacity * 4u);
		const auto     gotShR       = tx.Read<float>(rbShR, kCapacity * kShRestStride);
		const auto     gotAdamDC    = tx.Read<uint32_t>(rbAdamDC, kCapacity * 2u);
		const auto     gotStats     = tx.Read<float>(rbStats, kCapacity * 4u);

		// 1. Exact post-clone count, eligible count, quantile threshold, and compacted live count!
		ROJO_ASSERT_EQ(76u, gotHist[TrainDensify::kMetaPostCount]);
		ROJO_ASSERT_EQ(47u, gotHist[TrainDensify::kMetaEligibleIdx]);
		ROJO_ASSERT_EQ(kTargetPrune, gotHist[TrainDensify::kMetaTargetIdx]);
		ROJO_ASSERT_EQ(expectedThreshold, gotHist[TrainDensify::kMetaPrefixIdx]);
		ROJO_ASSERT_EQ(55u, updatedCount);

		// 2. Verify compaction integrity across all 55 surviving splats!
		std::unordered_map<uint32_t, std::vector<uint32_t>> tagSlots;
		for (uint32_t i = 0; i < updatedCount; ++i)
		{
			// Finite & passes hard-prune rules.
			ROJO_ASSERT(std::isfinite(gotPo[i * 4 + 0]));
			ROJO_ASSERT(gotPo[i * 4 + 3] >= params.minOpacityLogit);
			const float maxLs = std::max({gotLs[i * 4 + 0], gotLs[i * 4 + 1], gotLs[i * 4 + 2]});
			ROJO_ASSERT(maxLs <= params.maxLogScale);

			// densifyStats was reset to 0.
			ROJO_ASSERT_EQ(0.0f, gotStats[i * 4 + 2]);

			// Tag consistency across shDC and shRest (verifies all buffers moved together during compaction!).
			const uint32_t tag = static_cast<uint32_t>(std::lround(gotDc[i * 4 + 0]));
			ROJO_ASSERT(tag >= 1000u && tag < 1000u + kStartSplats);
			const uint32_t origIdx = tag - 1000u;
			ROJO_ASSERT(origIdx < 12u || origIdx >= 17u);        // None of the 5 hard-dead splats survived!
			ROJO_ASSERT_EQ(static_cast<float>(2000u + origIdx), gotShR[i * kShRestStride + 0]);
			ROJO_ASSERT_EQ(static_cast<float>(3000u + origIdx), gotShR[i * kShRestStride + 44]);

			// Eligible surviving splats must have score >= threshold and intact Adam moments!
			if (origIdx >= 17u)
			{
				ROJO_ASSERT(tagToScoreKey[tag] >= expectedThreshold);
				ROJO_ASSERT_EQ(0xA0000000u + origIdx, gotAdamDC[i * 2u + 0u]);
			}
			tagSlots[tag].push_back(i);
		}

		// 3. Verify all 6 cloned splats exist twice with identical positions & zeroed child moments!
		for (uint32_t i = 0; i < 6u; ++i)
		{
			const auto &slots = tagSlots[1000u + i];
			ROJO_ASSERT_EQ(size_t(2), slots.size());
			const uint32_t a = slots[0];
			const uint32_t b = slots[1];
			ROJO_ASSERT(std::abs(gotPo[a * 4 + 0] - gotPo[b * 4 + 0]) < 1e-5f);
			ROJO_ASSERT(std::abs(gotLs[a * 4 + 0] - std::log(0.02f)) < 1e-5f);
			// One is parent (non-zero adamShDC), one is child (zeroed adamShDC).
			ROJO_ASSERT((gotAdamDC[a * 2u] == 0u) != (gotAdamDC[b * 2u] == 0u));
		}

		// 4. Verify all 6 long-axis-split splats exist twice, displaced +/-0.10 along rotated world +Y axis, shrunk by log(1.6)!
		for (uint32_t i = 6u; i < 12u; ++i)
		{
			const auto &slots = tagSlots[1000u + i];
			ROJO_ASSERT_EQ(size_t(2), slots.size());
			const uint32_t a  = slots[0];
			const uint32_t b  = slots[1];
			const float    dx = std::abs(gotPo[a * 4 + 0] - gotPo[b * 4 + 0]);
			const float    dy = std::abs(gotPo[a * 4 + 1] - gotPo[b * 4 + 1]);
			const float    dz = std::abs(gotPo[a * 4 + 2] - gotPo[b * 4 + 2]);
			// Displacement is +/- 0.5 * 0.20 = +/- 0.10 along +Y, so total separation = 0.20 along Y!
			ROJO_ASSERT(dx < 1e-4f);
			ROJO_ASSERT(std::abs(dy - 0.20f) < 1e-4f);
			ROJO_ASSERT(dz < 1e-4f);

			const float expectedLogSx = std::log(0.20f) - std::log(1.6f);
			ROJO_ASSERT(std::abs(gotLs[a * 4 + 0] - expectedLogSx) < 1e-4f);
			ROJO_ASSERT(std::abs(gotLs[b * 4 + 0] - expectedLogSx) < 1e-4f);
		}
	}

	// --- Subtest C: Capacity Clamping Safety (zero OOB when clones exceed capacity) ---
	{
		TrainDensifyBufferView capView = view;
		capView.activeSplats           = 20;
		capView.maxSplats              = 24;        // Only 4 free slots for 20 requested clones!

		std::vector<float> po(kCapacity * 4, 0.0f);
		std::vector<float> ls(kCapacity * 4, std::log(0.01f));
		std::vector<float> qt(kCapacity * 4, 0.0f);
		std::vector<float> stats(kCapacity * 4, 0.0f);
		for (uint32_t i = 0; i < 20; ++i)
		{
			po[i * 4 + 3]    = 1.0f;
			qt[i * 4 + 3]    = 1.0f;
			stats[i * 4 + 0] = 0.1f;
			stats[i * 4 + 1] = 0.1f;
			stats[i * 4 + 2] = 1.0f;
		}

		TrainDensifyParams capParams{};
		capParams.gradThreshold       = 0.01f;
		capParams.splitScaleThreshold = 0.1f;
		capParams.pruneFraction       = 0.0f;

		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "densify-cap-test");
		tx.Upload<float>(list, po, view.posOpacity);
		tx.Upload<float>(list, ls, view.logScale);
		tx.Upload<float>(list, qt, view.quat);
		tx.Upload<float>(list, stats, view.densifyStats);
		list.barrier(std::array{kCopyToCompute});
		densify.RecordDensifyAndPrune(device, list, capView, capParams);
		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);

		ROJO_ASSERT_EQ(24u, densify.ReadUpdatedSplatCount(device));
	}

	device.destroy(fence);
	device.destroy(view.posOpacity);
	device.destroy(view.logScale);
	device.destroy(view.quat);
	device.destroy(view.shDC);
	device.destroy(view.shRest);
	device.destroy(view.adamGeom);
	device.destroy(view.adamShDC);
	device.destroy(view.adamShRest);
	device.destroy(view.densifyStats);
	device.destroy(view.activeCount);
	densify.Destroy(device);
	return true;
#endif
}

ROJO_TEST(TrainLateEntropyRegWindowSchedule)
{
	TrainConfig cfg{};
	cfg.totalSteps                 = 1000u;
	cfg.hyper.opacityRegWeight     = 0.0f;
	cfg.hyper.lateOpacityRegWeight = 0.002f;
	cfg.hyper.scaleRegWeight       = 0.0f;
	cfg.hyper.compactBoxMult       = 0.75f;
	const float bg[3]              = {0.0f, 0.0f, 0.0f};

	// Early steps & gaps must be strictly 0.
	for (uint32_t step : {1u, 100u, 300u, 519u, 621u, 700u, 759u, 881u, 950u, 1000u})
	{
		ROJO_ASSERT(!TrainOptimizer::IsLateOpacityRegActive(cfg, step));
		const auto sp = TrainOptimizer::BuildStepParams(cfg, step, 1.0f, bg);
		ROJO_ASSERT_EQ(0.0f, sp.opacityRegWeight);
		ROJO_ASSERT(!sp.enableReg);
	}

	// Late windows [52%..62%] and [76%..88%] must activate gently with scaled lateOpacityRegWeight (0.002 * 2.5e-4 = 5e-7).
	const float expectedLateReg = 0.002f * TrainOptimizer::kLateOpacityRegScale;
	for (uint32_t step : {520u, 570u, 620u, 760u, 820u, 880u})
	{
		ROJO_ASSERT(TrainOptimizer::IsLateOpacityRegActive(cfg, step));
		const auto sp = TrainOptimizer::BuildStepParams(cfg, step, 1.0f, bg);
		ROJO_ASSERT(std::abs(sp.opacityRegWeight - expectedLateReg) < 1e-9f);
		ROJO_ASSERT(sp.enableReg);
	}

	// Short runs (< 400 steps) skip late opacity reg completely.
	TrainConfig shortCfg = cfg;
	shortCfg.totalSteps  = 399u;
	for (uint32_t step : {200u, 220u, 320u, 340u})
	{
		ROJO_ASSERT(!TrainOptimizer::IsLateOpacityRegActive(shortCfg, step));
		ROJO_ASSERT_EQ(0.0f, TrainOptimizer::BuildStepParams(shortCfg, step, 1.0f, bg).opacityRegWeight);
	}

	// Disabled when weight == 0.
	TrainConfig offCfg                = cfg;
	offCfg.hyper.lateOpacityRegWeight = 0.0f;
	ROJO_ASSERT(!TrainOptimizer::IsLateOpacityRegActive(offCfg, 550u));
	ROJO_ASSERT_EQ(0.0f, TrainOptimizer::BuildStepParams(offCfg, 550u, 1.0f, bg).opacityRegWeight);

	// Verify compactBoxMult propagation: training step carries 0.75f, default step/eval stays exact 1.0f uncapped.
	const auto trainSp  = TrainOptimizer::BuildStepParams(cfg, 500u, 1.0f, bg);
	const auto trainFwd = TrainOptimizer::BuildForwardParams(trainSp);
	ROJO_ASSERT(std::abs(trainSp.compactBoxMult - 0.75f) < 1e-6f);
	ROJO_ASSERT(std::abs(trainFwd.compactBoxMult - 0.75f) < 1e-6f);
	ROJO_ASSERT(!trainFwd.uncappedEllipseT);

	const TrainStepParams defaultSp{};
	const auto            defaultFwd = TrainOptimizer::BuildForwardParams(defaultSp);
	ROJO_ASSERT(std::abs(defaultFwd.compactBoxMult - 1.0f) < 1e-6f);
	ROJO_ASSERT(defaultFwd.uncappedEllipseT);
	return true;
}

ROJO_TEST(TrainMortonReorderPreservesBijectionAndImprovesLocality)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	TestDevice td;
	ROJO_ASSERT(td.valid);
	rojoRHI::Device &device = td.device;

	constexpr uint32_t kCount   = 1024;
	constexpr float    kCenterX = 123.5f;
	constexpr float    kCenterY = -45.25f;
	constexpr float    kCenterZ = 67.75f;

	auto densifyCreated = TrainDensify::Create(device, kCount);
	ROJO_ASSERT(densifyCreated.has_value());
	TrainDensify densify = std::move(*densifyCreated);

	auto sorterCreated = msplat::rojo::RadixSorter::Create(
	    device, kCount, msplat::rojo::RadixSorter::SortMethod::Prescan,
	    msplat::rojo::RadixSorter::ShaderVariant::Portable, false);
	ROJO_ASSERT(sorterCreated.has_value());
	msplat::rojo::RadixSorter sorter = std::move(*sorterCreated);

	auto makeBuf = [&](uint64_t bytes, const char *label) {
		return device.createBuffer({.size = bytes, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = label}).value();
	};
	TrainDensifyBufferView view{};
	view.posOpacity   = makeBuf(kCount * 4u * sizeof(float), "morton posOpacity");
	view.logScale     = makeBuf(kCount * 4u * sizeof(float), "morton logScale");
	view.quat         = makeBuf(kCount * 4u * sizeof(float), "morton quat");
	view.shDC         = makeBuf(kCount * 4u * sizeof(float), "morton shDC");
	view.shRest       = makeBuf(kCount * kShRestStride * sizeof(float), "morton shRest");
	view.adamGeom     = makeBuf(kCount * kAdamGeomWords * sizeof(uint32_t), "morton adamGeom");
	view.adamShDC     = makeBuf(kCount * 2u * sizeof(uint32_t), "morton adamShDC");
	view.adamShRest   = makeBuf(kCount * kAdamShRestUint2s * 2u * sizeof(uint32_t), "morton adamShRest");
	view.densifyStats = makeBuf(kCount * 4u * sizeof(float), "morton stats");
	view.activeCount  = makeBuf(4u * sizeof(uint32_t), "morton activeCount");
	view.activeSplats = kCount;
	view.maxSplats    = kCount;
	auto grad2D       = makeBuf(kCount * kGrad2DStride * sizeof(int32_t), "morton grad2D scratch");

	std::vector<float>    po(kCount * 4u);
	std::vector<float>    ls(kCount * 4u);
	std::vector<float>    qt(kCount * 4u);
	std::vector<float>    dc(kCount * 4u);
	std::vector<float>    shR(kCount * kShRestStride);
	std::vector<uint32_t> adamG(kCount * kAdamGeomWords);
	std::vector<uint32_t> adamDC(kCount * 2u);
	std::vector<uint32_t> adamSH(kCount * kAdamShRestUint2s * 2u);
	std::vector<float>    stats(kCount * 4u, 7.5f);
	std::vector<uint32_t> gradInit(kCount * kGrad2DStride, 0x12345678u);

	uint32_t rng = 0x9E3779B9u;
	for (uint32_t i = 0; i < kCount; ++i)
	{
		po[i * 4u + 0u] = kCenterX + (DeterministicRand(rng) * 20.0f - 10.0f);
		po[i * 4u + 1u] = kCenterY + (DeterministicRand(rng) * 20.0f - 10.0f);
		po[i * 4u + 2u] = kCenterZ + (DeterministicRand(rng) * 20.0f - 10.0f);
		po[i * 4u + 3u] = -2.0f + 0.005f * static_cast<float>(i);

		ls[i * 4u + 0u] = -4.0f + 0.001f * static_cast<float>(i);
		ls[i * 4u + 1u] = -3.0f + 0.002f * static_cast<float>(i);
		ls[i * 4u + 2u] = -2.0f + 0.003f * static_cast<float>(i);
		ls[i * 4u + 3u] = static_cast<float>(i);

		qt[i * 4u + 0u] = 0.1f + 0.0001f * static_cast<float>(i);
		qt[i * 4u + 1u] = -0.2f + 0.0002f * static_cast<float>(i);
		qt[i * 4u + 2u] = 0.3f - 0.0001f * static_cast<float>(i);
		qt[i * 4u + 3u] = 0.9f;

		// Unique origIdx encoded in shDC.x as exact bit pattern (uint32_t).
		dc[i * 4u + 0u] = std::bit_cast<float>(0x3F800000u ^ (i + 1u));
		dc[i * 4u + 1u] = static_cast<float>(i) * 0.25f;
		dc[i * 4u + 2u] = static_cast<float>(i) * -0.5f;
		dc[i * 4u + 3u] = static_cast<float>(i);

		for (uint32_t k = 0; k < kShRestStride; ++k)
		{
			shR[i * kShRestStride + k] = std::bit_cast<float>(0x40000000u ^ (i * 64u + k));
		}
		for (uint32_t k = 0; k < kAdamGeomWords; ++k)
		{
			adamG[i * kAdamGeomWords + k] = 0x10000000u + i * 16u + k;
		}
		adamDC[i * 2u + 0u] = 0x20000000u + i * 2u;
		adamDC[i * 2u + 1u] = 0x20000001u + i * 2u;
		for (uint32_t k = 0; k < kAdamShRestUint2s * 2u; ++k)
		{
			adamSH[i * kAdamShRestUint2s * 2u + k] = 0x30000000u + i * 32u + k;
		}
	}

	auto meanAdjDist = [](const std::vector<float> &posArr, uint32_t count) -> double {
		double sum = 0.0;
		for (uint32_t i = 0; i + 1u < count; ++i)
		{
			const double dx = double(posArr[(i + 1u) * 4u + 0u]) - double(posArr[i * 4u + 0u]);
			const double dy = double(posArr[(i + 1u) * 4u + 1u]) - double(posArr[i * 4u + 1u]);
			const double dz = double(posArr[(i + 1u) * 4u + 2u]) - double(posArr[i * 4u + 2u]);
			sum += std::sqrt(dx * dx + dy * dy + dz * dz);
		}
		return sum / double(count - 1u);
	};
	const double distBefore = meanAdjDist(po, kCount);

	auto     fence    = device.createFence(0, "morton-test-fence").value();
	uint64_t fenceVal = 0;

	Transfer tx(device);
	device.beginFrame();
	auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "morton-test");
	tx.Upload<float>(list, po, view.posOpacity);
	tx.Upload<float>(list, ls, view.logScale);
	tx.Upload<float>(list, qt, view.quat);
	tx.Upload<float>(list, dc, view.shDC);
	tx.Upload<float>(list, shR, view.shRest);
	tx.Upload<uint32_t>(list, adamG, view.adamGeom);
	tx.Upload<uint32_t>(list, adamDC, view.adamShDC);
	tx.Upload<uint32_t>(list, adamSH, view.adamShRest);
	tx.Upload<float>(list, stats, view.densifyStats);
	tx.Upload<uint32_t>(list, gradInit, grad2D);
	list.barrier(std::array{kCopyToCompute});

	densify.RecordMortonReorder(device, list, view, sorter, grad2D, kCount);
	const rojoRHI::GlobalBarrier kAfterMortonToCopy{
	    .srcStage  = rojoRHI::Stage::ComputeShader | rojoRHI::Stage::Copy,
	    .srcAccess = rojoRHI::Access::ShaderWrite | rojoRHI::Access::CopyWrite,
	    .dstStage  = rojoRHI::Stage::Copy,
	    .dstAccess = rojoRHI::Access::CopyRead,
	};
	list.barrier(std::array{kAfterMortonToCopy});

	auto rbPo     = tx.Readback(list, view.posOpacity, po.size() * sizeof(float));
	auto rbLs     = tx.Readback(list, view.logScale, ls.size() * sizeof(float));
	auto rbQt     = tx.Readback(list, view.quat, qt.size() * sizeof(float));
	auto rbDc     = tx.Readback(list, view.shDC, dc.size() * sizeof(float));
	auto rbShR    = tx.Readback(list, view.shRest, shR.size() * sizeof(float));
	auto rbAdamG  = tx.Readback(list, view.adamGeom, adamG.size() * sizeof(uint32_t));
	auto rbAdamDC = tx.Readback(list, view.adamShDC, adamDC.size() * sizeof(uint32_t));
	auto rbAdamSH = tx.Readback(list, view.adamShRest, adamSH.size() * sizeof(uint32_t));
	auto rbStats  = tx.Readback(list, view.densifyStats, stats.size() * sizeof(float));
	auto rbGrad2D = tx.Readback(list, grad2D, gradInit.size() * sizeof(uint32_t));
	Submit(device, list, fence, ++fenceVal);
	device.wait({fence, fenceVal}, UINT64_MAX);

	const auto gotPo     = tx.Read<float>(rbPo, po.size());
	const auto gotLs     = tx.Read<float>(rbLs, ls.size());
	const auto gotQt     = tx.Read<float>(rbQt, qt.size());
	const auto gotDc     = tx.Read<float>(rbDc, dc.size());
	const auto gotShR    = tx.Read<float>(rbShR, shR.size());
	const auto gotAdamG  = tx.Read<uint32_t>(rbAdamG, adamG.size());
	const auto gotAdamDC = tx.Read<uint32_t>(rbAdamDC, adamDC.size());
	const auto gotAdamSH = tx.Read<uint32_t>(rbAdamSH, adamSH.size());
	const auto gotStats  = tx.Read<float>(rbStats, stats.size());
	const auto gotGrad2D = tx.Read<uint32_t>(rbGrad2D, gradInit.size());

	// 1. Exact 1-to-1 bijection across ALL 8 per-splat & Adam buffers.
	std::vector<uint32_t> seen(kCount, 0u);
	for (uint32_t dst = 0; dst < kCount; ++dst)
	{
		const uint32_t encoded = std::bit_cast<uint32_t>(gotDc[dst * 4u + 0u]);
		const uint32_t src     = (encoded ^ 0x3F800000u) - 1u;
		ROJO_ASSERT(src < kCount);
		seen[src] += 1u;

		for (uint32_t k = 0; k < 4u; ++k)
		{
			ROJO_ASSERT_EQ(std::bit_cast<uint32_t>(po[src * 4u + k]), std::bit_cast<uint32_t>(gotPo[dst * 4u + k]));
			ROJO_ASSERT_EQ(std::bit_cast<uint32_t>(ls[src * 4u + k]), std::bit_cast<uint32_t>(gotLs[dst * 4u + k]));
			ROJO_ASSERT_EQ(std::bit_cast<uint32_t>(qt[src * 4u + k]), std::bit_cast<uint32_t>(gotQt[dst * 4u + k]));
			ROJO_ASSERT_EQ(std::bit_cast<uint32_t>(dc[src * 4u + k]), std::bit_cast<uint32_t>(gotDc[dst * 4u + k]));
		}
		for (uint32_t k = 0; k < kShRestStride; ++k)
		{
			ROJO_ASSERT_EQ(std::bit_cast<uint32_t>(shR[src * kShRestStride + k]),
			               std::bit_cast<uint32_t>(gotShR[dst * kShRestStride + k]));
		}
		for (uint32_t k = 0; k < kAdamGeomWords; ++k)
		{
			ROJO_ASSERT_EQ(adamG[src * kAdamGeomWords + k], gotAdamG[dst * kAdamGeomWords + k]);
		}
		ROJO_ASSERT_EQ(adamDC[src * 2u + 0u], gotAdamDC[dst * 2u + 0u]);
		ROJO_ASSERT_EQ(adamDC[src * 2u + 1u], gotAdamDC[dst * 2u + 1u]);
		for (uint32_t k = 0; k < kAdamShRestUint2s * 2u; ++k)
		{
			ROJO_ASSERT_EQ(adamSH[src * kAdamShRestUint2s * 2u + k], gotAdamSH[dst * kAdamShRestUint2s * 2u + k]);
		}
	}
	for (uint32_t i = 0; i < kCount; ++i)
	{
		ROJO_ASSERT_EQ(1u, seen[i]);
	}

	// 2. densifyStats and grad2D scratch zeroed cleanly.
	for (float v : gotStats)
	{
		ROJO_ASSERT_EQ(0.0f, v);
	}
	for (uint32_t v : gotGrad2D)
	{
		ROJO_ASSERT_EQ(0u, v);
	}

	// 3. Spatial locality improved substantially (non-origin scene center handled accurately).
	const double distAfter = meanAdjDist(gotPo, kCount);
	std::cout << "  [TrainMortonReorder] mean adj dist: " << distBefore << " -> " << distAfter
	          << " (" << (distBefore / distAfter) << "x tighter)\n";
	ROJO_ASSERT(distAfter * 3.0 < distBefore);

	// 4. Guard check: activeSplats < 64 skips cleanly without altering buffers.
	{
		TrainDensifyBufferView smallView = view;
		smallView.activeSplats           = 32;
		std::vector<uint32_t> sentinel(kCount * kGrad2DStride, 0xDEADBEEFu);
		Transfer              stx(device);
		device.beginFrame();
		auto slist = device.acquireCommandList(rojoRHI::QueueType::Graphics, "morton-skip");
		stx.Upload<uint32_t>(slist, sentinel, grad2D);
		slist.barrier(std::array{kCopyToCompute});
		densify.RecordMortonReorder(device, slist, smallView, sorter, grad2D, kCount);
		slist.barrier(std::array{kComputeToCopy});
		auto rbCheck = stx.Readback(slist, grad2D, 16u);
		Submit(device, slist, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);
		const auto gotCheck = stx.Read<uint32_t>(rbCheck, 4u);
		ROJO_ASSERT_EQ(0xDEADBEEFu, gotCheck[0]);
	}

	device.destroy(fence);
	device.destroy(grad2D);
	device.destroy(view.posOpacity);
	device.destroy(view.logScale);
	device.destroy(view.quat);
	device.destroy(view.shDC);
	device.destroy(view.shRest);
	device.destroy(view.adamGeom);
	device.destroy(view.adamShDC);
	device.destroy(view.adamShRest);
	device.destroy(view.densifyStats);
	device.destroy(view.activeCount);
	sorter.Destroy(device);
	densify.Destroy(device);
	return true;
#endif
}
