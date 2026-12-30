#include "splat_scene.h"
#include "synthetic_dataset.h"
#include "test_support.h"
#include "trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <msplat/engine/dataset/colmap_loader.h>
#include <msplat/engine/splat/splat_math.h>
#include <msplat/engine/splat/splat_writer.h>
#include <random>
#include <string>
#include <vector>

namespace
{

template <typename T>
void AppendBinary(std::vector<uint8_t> &buf, const T &val)
{
	const auto *bytes = reinterpret_cast<const uint8_t *>(&val);
	buf.insert(buf.end(), bytes, bytes + sizeof(T));
}

std::filesystem::path MakeTempDir(const std::string &name)
{
	const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("msplat_" + name);
	std::error_code             ec;
	std::filesystem::remove_all(dir, ec);
	std::filesystem::create_directories(dir, ec);
	return dir;
}

msplat::engine::SplatSoA MakeSyntheticSplats(uint32_t count, uint32_t shCoeffsPerSplat = 45)
{
	msplat::engine::SplatSoA soa;
	soa.Resize(count, shCoeffsPerSplat);
	std::mt19937                          rng(12345u);
	std::uniform_real_distribution<float> posDist(-0.8f, 0.8f);
	std::uniform_real_distribution<float> colorDist(0.1f, 0.9f);
	std::uniform_real_distribution<float> shDist(-0.25f, 0.25f);
	std::uniform_real_distribution<float> scaleDist(-3.0f, -1.8f);
	std::uniform_real_distribution<float> quatDist(-1.0f, 1.0f);
	std::uniform_real_distribution<float> logitDist(-1.5f, 2.5f);

	for (uint32_t i = 0; i < count; ++i)
	{
		soa.posX[i]    = posDist(rng);
		soa.posY[i]    = posDist(rng);
		soa.posZ[i]    = posDist(rng);
		soa.scaleX[i]  = scaleDist(rng);
		soa.scaleY[i]  = scaleDist(rng);
		soa.scaleZ[i]  = scaleDist(rng);
		float qw       = quatDist(rng);
		float qx       = quatDist(rng);
		float qy       = quatDist(rng);
		float qz       = quatDist(rng);
		float len      = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
		soa.rotX[i]    = qw / len;
		soa.rotY[i]    = qx / len;
		soa.rotZ[i]    = qy / len;
		soa.rotW[i]    = qz / len;
		soa.opacity[i] = logitDist(rng);
		soa.fDc0[i]    = (colorDist(rng) - 0.5f) / msplat::engine::SH_C0;
		soa.fDc1[i]    = (colorDist(rng) - 0.5f) / msplat::engine::SH_C0;
		soa.fDc2[i]    = (colorDist(rng) - 0.5f) / msplat::engine::SH_C0;
		for (uint32_t k = 0; k < shCoeffsPerSplat; ++k)
		{
			soa.fRest[size_t(i) * shCoeffsPerSplat + k] = shDist(rng);
		}
	}
	return soa;
}

}        // namespace

ROJO_TEST(SplatWriterRoundTripsWithLoader)
{
	const auto  tmpDir  = MakeTempDir("ply_roundtrip");
	const auto  plyPath = tmpDir / "roundtrip.ply";
	const auto  src     = MakeSyntheticSplats(64, 45);
	std::string err;
	const bool  wrote = msplat::engine::SaveSplatPly(plyPath, src, true, &err);
	ROJO_ASSERT(wrote);

	auto loadedRes = msplat::rojo::LoadSplats(plyPath);
	ROJO_ASSERT(loadedRes.has_value());
	const msplat::engine::SplatSoA &dst = **loadedRes;
	ROJO_ASSERT_EQ(src.numSplats, dst.numSplats);
	ROJO_ASSERT_EQ(3u, dst.shDegree);
	ROJO_ASSERT_EQ(45u, dst.shCoeffsPerSplat);

	constexpr float kTol = 1e-5f;
	for (uint32_t i = 0; i < src.numSplats; ++i)
	{
		ROJO_ASSERT(std::abs(src.posX[i] - dst.posX[i]) < kTol);
		ROJO_ASSERT(std::abs(src.posY[i] - dst.posY[i]) < kTol);
		ROJO_ASSERT(std::abs(src.posZ[i] - dst.posZ[i]) < kTol);
		ROJO_ASSERT(std::abs(src.scaleX[i] - dst.scaleX[i]) < kTol);
		ROJO_ASSERT(std::abs(src.scaleY[i] - dst.scaleY[i]) < kTol);
		ROJO_ASSERT(std::abs(src.scaleZ[i] - dst.scaleZ[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotX[i] - dst.rotX[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotY[i] - dst.rotY[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotZ[i] - dst.rotZ[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotW[i] - dst.rotW[i]) < kTol);
		ROJO_ASSERT(std::abs(src.opacity[i] - dst.opacity[i]) < kTol);
		ROJO_ASSERT(std::abs(src.fDc0[i] - dst.fDc0[i]) < kTol);
		ROJO_ASSERT(std::abs(src.fDc1[i] - dst.fDc1[i]) < kTol);
		ROJO_ASSERT(std::abs(src.fDc2[i] - dst.fDc2[i]) < kTol);
		for (uint32_t k = 0; k < 45; ++k)
		{
			ROJO_ASSERT(std::abs(src.fRest[size_t(i) * 45 + k] - dst.fRest[size_t(i) * 45 + k]) < kTol);
		}
	}

	// Verify TrainInitData <-> SplatSoA conversion roundtrips cleanly too.
	const auto initData = msplat::rojo::train::SplatSoAToTrainInitData(src);
	const auto rebuilt  = msplat::rojo::train::TrainInitDataToSplatSoA(initData, 3);
	ROJO_ASSERT_EQ(src.numSplats, rebuilt.numSplats);
	for (uint32_t i = 0; i < src.numSplats; ++i)
	{
		ROJO_ASSERT(std::abs(src.rotX[i] - rebuilt.rotX[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotY[i] - rebuilt.rotY[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotZ[i] - rebuilt.rotZ[i]) < kTol);
		ROJO_ASSERT(std::abs(src.rotW[i] - rebuilt.rotW[i]) < kTol);
		for (uint32_t k = 0; k < 45; ++k)
		{
			ROJO_ASSERT(std::abs(src.fRest[size_t(i) * 45 + k] - rebuilt.fRest[size_t(i) * 45 + k]) < kTol);
		}
	}

	std::error_code ec;
	std::filesystem::remove_all(tmpDir, ec);
	return true;
}

ROJO_TEST(ColmapLoaderMatchesOpenCvProjection)
{
	const auto tmpDir    = MakeTempDir("colmap_proj");
	const auto sparseDir = tmpDir / "sparse" / "0";
	const auto imagesDir = tmpDir / "images";
	std::filesystem::create_directories(sparseDir);
	std::filesystem::create_directories(imagesDir);

	constexpr uint64_t kWidth  = 128;
	constexpr uint64_t kHeight = 96;
	constexpr double   kFx     = 115.25;
	constexpr double   kFy     = 109.75;
	constexpr double   kCx     = 61.5;
	constexpr double   kCy     = 49.25;

	// Non-trivial rotation (normalized quaternion) & translation in OpenCV camera convention.
	const double rawQ[4] = {0.9238795325112867, 0.21, -0.17, 0.26};
	const double qLen    = std::sqrt(rawQ[0] * rawQ[0] + rawQ[1] * rawQ[1] + rawQ[2] * rawQ[2] + rawQ[3] * rawQ[3]);
	const double qw = rawQ[0] / qLen, qx = rawQ[1] / qLen, qy = rawQ[2] / qLen, qz = rawQ[3] / qLen;
	const double tx = 0.35, ty = -0.22, tz = 4.5;

	// cameras.bin (PINHOLE = model_id 1)
	{
		std::vector<uint8_t> buf;
		AppendBinary<uint64_t>(buf, 1);
		AppendBinary<uint32_t>(buf, 7);        // camera_id
		AppendBinary<int32_t>(buf, 1);         // PINHOLE
		AppendBinary<uint64_t>(buf, kWidth);
		AppendBinary<uint64_t>(buf, kHeight);
		AppendBinary<double>(buf, kFx);
		AppendBinary<double>(buf, kFy);
		AppendBinary<double>(buf, kCx);
		AppendBinary<double>(buf, kCy);
		std::ofstream f(sparseDir / "cameras.bin", std::ios::binary);
		f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
	}

	// images.bin (1 image referencing tiny P6 PPM)
	{
		std::vector<uint8_t> buf;
		AppendBinary<uint64_t>(buf, 1);
		AppendBinary<uint32_t>(buf, 3);        // image_id
		AppendBinary<double>(buf, qw);
		AppendBinary<double>(buf, qx);
		AppendBinary<double>(buf, qy);
		AppendBinary<double>(buf, qz);
		AppendBinary<double>(buf, tx);
		AppendBinary<double>(buf, ty);
		AppendBinary<double>(buf, tz);
		AppendBinary<uint32_t>(buf, 7);        // camera_id
		const std::string name = "frame_000.ppm";
		buf.insert(buf.end(), name.begin(), name.end());
		buf.push_back(0);
		AppendBinary<uint64_t>(buf, 2);        // 2 dummy keypoints to verify skipping
		for (int k = 0; k < 2; ++k)
		{
			AppendBinary<double>(buf, 10.0 + k);
			AppendBinary<double>(buf, 20.0 + k);
			AppendBinary<uint64_t>(buf, 99);
		}
		std::ofstream f(sparseDir / "images.bin", std::ios::binary);
		f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
	}

	// points3D.bin (4 sparse points with tracks)
	{
		std::vector<uint8_t> buf;
		AppendBinary<uint64_t>(buf, 4);
		for (uint64_t i = 0; i < 4; ++i)
		{
			AppendBinary<uint64_t>(buf, i + 1);
			AppendBinary<double>(buf, double(i) * 0.2 - 0.3);
			AppendBinary<double>(buf, double(i) * 0.1 - 0.1);
			AppendBinary<double>(buf, double(i) * 0.15);
			const uint8_t rgb[3] = {static_cast<uint8_t>(40 + i * 50), 128, 200};
			buf.insert(buf.end(), rgb, rgb + 3);
			AppendBinary<double>(buf, 0.5);
			AppendBinary<uint64_t>(buf, 1);
			AppendBinary<uint32_t>(buf, 3);
			AppendBinary<uint32_t>(buf, static_cast<uint32_t>(i));
		}
		std::ofstream f(sparseDir / "points3D.bin", std::ios::binary);
		f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
	}

	// Tiny P6 PPM image
	{
		std::vector<uint32_t> pixels(kWidth * kHeight, 0xFF336699u);
		std::string           ppmErr;
		ROJO_ASSERT(msplat::engine::WritePpmRgba8(imagesDir / "frame_000.ppm", uint32_t(kWidth), uint32_t(kHeight), pixels.data(), &ppmErr));
	}

	msplat::engine::ColmapDataset ds;
	std::string                   err;
	const bool                    loaded = msplat::engine::LoadColmapDataset(tmpDir, ds, {}, &err);
	ROJO_ASSERT(loaded);
	ROJO_ASSERT_EQ(size_t(1), ds.images.size());
	ROJO_ASSERT_EQ(uint32_t(kWidth), ds.width);
	ROJO_ASSERT_EQ(uint32_t(kHeight), ds.height);
	ROJO_ASSERT_EQ(uint32_t(4), ds.sparsePoints.numSplats);
	ROJO_ASSERT_EQ(size_t(kWidth * kHeight), ds.images[0].pixelsRgba8.size());
	ROJO_ASSERT_EQ(uint32_t(0xFF336699u), ds.images[0].pixelsRgba8[0]);

	// Exact OpenCV rotation matrix R_c
	const double r[3][3] = {
	    {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)},
	    {2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)},
	    {2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)}};

	const auto                            &img = ds.images[0];
	std::mt19937                           rng(98765u);
	std::uniform_real_distribution<double> xyDist(-1.2, 1.2);
	std::uniform_real_distribution<double> zDist(-0.8, 0.8);

	float maxErrPx = 0.0f;
	for (int i = 0; i < 100; ++i)
	{
		const double wx = xyDist(rng);
		const double wy = xyDist(rng);
		const double wz = zDist(rng);

		// OpenCV exact projection from world point p_w
		const double xc   = r[0][0] * wx + r[0][1] * wy + r[0][2] * wz + tx;
		const double yc   = r[1][0] * wx + r[1][1] * wy + r[1][2] * wz + ty;
		const double zc   = r[2][0] * wx + r[2][1] * wy + r[2][2] * wz + tz;
		const double uRef = kFx * (xc / zc) + kCx;
		const double vRef = kFy * (yc / zc) + kCy;

		// Renderer projection from ConvertAxes-mirrored point p'_w = (wx, wy, -wz)
		const float p[4] = {float(wx), float(wy), float(-wz), 1.0f};
		float       viewPos[4]{};
		for (int row = 0; row < 4; ++row)
		{
			viewPos[row] = img.view[0 + row] * p[0] + img.view[4 + row] * p[1] +
			               img.view[8 + row] * p[2] + img.view[12 + row] * p[3];
		}
		float clip[4]{};
		for (int row = 0; row < 4; ++row)
		{
			clip[row] = img.projection[0 + row] * viewPos[0] + img.projection[4 + row] * viewPos[1] +
			            img.projection[8 + row] * viewPos[2] + img.projection[12 + row] * viewPos[3];
		}
		const float ndcX = clip[0] / clip[3];
		const float ndcY = clip[1] / clip[3];
		const float uRen = (ndcX * 0.5f + 0.5f) * float(kWidth);
		const float vRen = (ndcY * -0.5f + 0.5f) * float(kHeight);

		maxErrPx = std::max(maxErrPx, std::abs(uRen - float(uRef)));
		maxErrPx = std::max(maxErrPx, std::abs(vRen - float(vRef)));
		ROJO_ASSERT(std::abs(-viewPos[2] - float(zc)) < 1e-5f);
	}
	ROJO_ASSERT(maxErrPx < 1e-5f);
	std::cout << "  COLMAP max projection error across 100 pts: " << maxErrPx << " px\n";

	std::error_code ec;
	std::filesystem::remove_all(tmpDir, ec);
	return true;
}

ROJO_TEST(SyntheticDatasetRendersNonEmptyViewsAndMips)
{
	msplat::rojo::test::TestDevice testDevice;
	ROJO_ASSERT(testDevice.valid);
	rojoRHI::Device &device = testDevice.device;

	const auto src = MakeSyntheticSplats(64, 45);

	msplat::rojo::train::SyntheticDatasetConfig cfg{};
	cfg.width          = 128;
	cfg.height         = 72;
	cfg.numViews       = 8;
	cfg.evalEvery      = 4;
	cfg.initPointCount = 32;
	cfg.initJitter     = 0.02f;
	cfg.seed           = 77;

	auto dsRes = msplat::rojo::train::SyntheticDataset::Create(device, src, cfg);
	ROJO_ASSERT(dsRes.has_value());
	auto dataset = std::move(*dsRes);

	ROJO_ASSERT_EQ(size_t(6), dataset.TrainViews().size());
	ROJO_ASSERT_EQ(size_t(2), dataset.EvalViews().size());
	ROJO_ASSERT_EQ(uint32_t(32), dataset.InitData().count);
	ROJO_ASSERT_EQ(uint32_t(128), dataset.MipWidth(0));
	ROJO_ASSERT_EQ(uint32_t(64), dataset.MipWidth(1));
	ROJO_ASSERT_EQ(uint32_t(32), dataset.MipWidth(2));

	auto mip0Res = dataset.ReadbackGtView(device, 0, 0);
	auto mip1Res = dataset.ReadbackGtView(device, 0, 1);
	auto mip2Res = dataset.ReadbackGtView(device, 0, 2);
	ROJO_ASSERT(mip0Res.has_value() && mip1Res.has_value() && mip2Res.has_value());

	const auto meanLuma = [](const std::vector<uint32_t> &px) -> double {
		double sum = 0.0;
		for (uint32_t p : px)
		{
			sum += double(p & 0xFFu) + double((p >> 8) & 0xFFu) + double((p >> 16) & 0xFFu);
		}
		return sum / (double(px.size()) * 3.0 * 255.0);
	};

	const double luma0    = meanLuma(*mip0Res);
	const double luma1    = meanLuma(*mip1Res);
	const double luma2    = meanLuma(*mip2Res);
	size_t       nonBlack = 0;
	for (uint32_t p : *mip0Res)
	{
		if ((p & 0x00FFFFFFu) != 0)
		{
			++nonBlack;
		}
	}
	dataset.Destroy(device);
	ROJO_ASSERT(nonBlack > 0);
	ROJO_ASSERT(luma0 > 0.005);
	ROJO_ASSERT(std::abs(luma0 - luma1) < 0.02);
	ROJO_ASSERT(std::abs(luma0 - luma2) < 0.02);
	return true;
}

ROJO_TEST(TrainerConvergesOnSyntheticScene)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	msplat::rojo::test::TestDevice testDevice;
	ROJO_ASSERT(testDevice.valid);
	rojoRHI::Device &device = testDevice.device;

	const auto src = MakeSyntheticSplats(128, 45);

	msplat::rojo::train::SyntheticDatasetConfig dsCfg{};
	dsCfg.width          = 128;
	dsCfg.height         = 72;
	dsCfg.numViews       = 24;
	dsCfg.evalEvery      = 6;
	dsCfg.initPointCount = 96;
	dsCfg.initJitter     = 0.05f;
	dsCfg.seed           = 101;

	auto dsRes = msplat::rojo::train::SyntheticDataset::Create(device, src, dsCfg);
	ROJO_ASSERT(dsRes.has_value());
	auto dataset = std::move(*dsRes);

	msplat::rojo::train::TrainConfig trainCfg{};
	trainCfg.maxSplats                  = 2048;
	trainCfg.totalSteps                 = 160;
	trainCfg.stepsPerBatch              = 16;
	trainCfg.seed                       = 101;
	trainCfg.hyper.shDegreeMax          = 2;
	trainCfg.hyper.enableDensify        = true;
	trainCfg.hyper.enableProgressiveRes = false;

	auto trainerRes = msplat::rojo::train::Trainer::Create(device, trainCfg, dataset.InitData(), dataset.AsDatasetView());
	ROJO_ASSERT(trainerRes.has_value());
	auto trainer = std::move(*trainerRes);

	auto eval0 = trainer.Evaluate(device, 0);
	ROJO_ASSERT(eval0.has_value());
	const uint32_t initSplats = trainer.ActiveSplats();

	auto mid = trainer.RunSteps(device, 80);
	ROJO_ASSERT(mid.has_value());
	auto evalMid = trainer.Evaluate(device, 0);
	ROJO_ASSERT(evalMid.has_value());

	auto fin = trainer.RunSteps(device, 80);
	ROJO_ASSERT(fin.has_value());
	auto evalFin = trainer.Evaluate(device, 0);
	ROJO_ASSERT(evalFin.has_value());

	std::cout << "  [TrainerConvergesOnSyntheticScene] splats " << initSplats << " -> " << mid->activeSplats
	          << " -> " << fin->activeSplats << " | eval PSNR " << eval0->meanPsnr << " -> " << evalMid->meanPsnr
	          << " -> " << evalFin->meanPsnr << " dB | eval L1 " << eval0->meanL1Loss << " -> " << evalFin->meanL1Loss
	          << "\n";

	// Verify monotonic loss reduction, non-collapsing splat count, and >= +8 dB holdout PSNR improvement!
	ROJO_ASSERT(evalMid->meanTotalLoss < eval0->meanTotalLoss);
	ROJO_ASSERT(evalFin->meanTotalLoss < evalMid->meanTotalLoss);
	ROJO_ASSERT(fin->activeSplats >= initSplats / 2u);
	ROJO_ASSERT(evalFin->meanPsnr >= eval0->meanPsnr + 8.0f);

	trainer.Destroy(device);
	dataset.Destroy(device);
	return true;
#endif
}

ROJO_TEST(TrainerProfileOneStepPreservesParams)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	msplat::rojo::test::TestDevice testDevice;
	ROJO_ASSERT(testDevice.valid);
	rojoRHI::Device &device = testDevice.device;

	const auto src = MakeSyntheticSplats(96, 45);

	msplat::rojo::train::SyntheticDatasetConfig dsCfg{};
	dsCfg.width          = 128;
	dsCfg.height         = 72;
	dsCfg.numViews       = 8;
	dsCfg.evalEvery      = 4;
	dsCfg.initPointCount = 64;
	dsCfg.initJitter     = 0.03f;
	dsCfg.seed           = 303;

	auto dsRes = msplat::rojo::train::SyntheticDataset::Create(device, src, dsCfg);
	ROJO_ASSERT(dsRes.has_value());
	auto dataset = std::move(*dsRes);

	msplat::rojo::train::TrainConfig trainCfg{};
	trainCfg.maxSplats                  = 512;
	trainCfg.totalSteps                 = 100;
	trainCfg.stepsPerBatch              = 8;
	trainCfg.seed                       = 303;
	trainCfg.hyper.shDegreeMax          = 2;
	trainCfg.hyper.enableDensify        = false;
	trainCfg.hyper.enableProgressiveRes = false;

	auto trainerRes = msplat::rojo::train::Trainer::Create(device, trainCfg, dataset.InitData(), dataset.AsDatasetView());
	ROJO_ASSERT(trainerRes.has_value());
	auto trainer = std::move(*trainerRes);

	auto runRes = trainer.RunSteps(device, 4);
	ROJO_ASSERT(runRes.has_value());
	const uint32_t stepBefore   = trainer.CurrentStep();
	auto           paramsBefore = trainer.ExtractSplats(device);
	ROJO_ASSERT(paramsBefore.has_value());

	auto profRes = trainer.ProfileOneStep(device, 0);
	ROJO_ASSERT(profRes.has_value());
	const auto &t = *profRes;

	std::cout << "  [TrainerProfileOneStep] total=" << t.totalMs << " ms"
	          << " pre=" << t.preprocessMs << " sort=" << t.sortMs << " rng=" << t.tileRangesMs
	          << " fwd=" << t.forwardMs << " loss=" << t.lossMs
	          << " bwdT=" << t.backwardTileMs << " bwdS=" << t.backwardStepMs
	          << " pairs=" << t.activePairs << " tiles=" << t.activeTiles << "\n";

	ROJO_ASSERT(t.usingWallClock);
	ROJO_ASSERT(t.activePairs > 0u);
	ROJO_ASSERT(t.activeTiles > 0u);
	ROJO_ASSERT(t.totalMs > 0.0);
	ROJO_ASSERT(t.preprocessMs >= 0.0 && t.sortMs >= 0.0 && t.tileRangesMs >= 0.0 &&
	            t.forwardMs >= 0.0 && t.lossMs >= 0.0 && t.backwardTileMs >= 0.0 && t.backwardStepMs >= 0.0);

	ROJO_ASSERT_EQ(stepBefore, trainer.CurrentStep());
	auto paramsAfter = trainer.ExtractSplats(device);
	ROJO_ASSERT(paramsAfter.has_value());
	ROJO_ASSERT_EQ(paramsBefore->count, paramsAfter->count);
	for (size_t i = 0; i < paramsBefore->posOpacity.size(); ++i)
	{
		ROJO_ASSERT(paramsBefore->posOpacity[i] == paramsAfter->posOpacity[i]);
		ROJO_ASSERT(paramsBefore->logScale[i] == paramsAfter->logScale[i]);
		ROJO_ASSERT(std::abs(paramsBefore->quat[i] - paramsAfter->quat[i]) < 1e-6f);
		ROJO_ASSERT(paramsBefore->shDC[i] == paramsAfter->shDC[i]);
	}
	for (size_t i = 0; i < paramsBefore->shRest.size(); ++i)
	{
		ROJO_ASSERT(paramsBefore->shRest[i] == paramsAfter->shRest[i]);
	}

	trainer.Destroy(device);
	dataset.Destroy(device);
	return true;
#endif
}
