#include "frame.h"
#include "mobile_ppw.h"
#include "options.h"
#include "test_support.h"
#include "timings.h"
#include "train_backward.h"
#include "train_buffers.h"
#include "train_forward.h"
#include "train_optimizer.h"
#include "ui.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <msplat/core/math/math.h>
#include <msplat/core/profiling/gpu_telemetry.h>
#include <string>
#include <vector>

namespace
{

using namespace msplat::rojo;
using namespace msplat::rojo::renderer;
using namespace msplat::rojo::train;
using namespace msplat::rojo::test;
using namespace msplat::profiling;

bool Approx(double a, double b, double tol = 1e-6)
{
	return std::abs(a - b) <= tol;
}

bool Refused(std::vector<const char *> args)
{
	const auto parsed = ParseOptions(args);
	if (parsed)
	{
		std::cerr << "unexpectedly accepted option: " << args[0] << std::endl;
		return false;
	}
	return parsed.error().find(args[0]) != std::string::npos;
}

TrainCamera MakeFlatRegCamera(uint32_t width, uint32_t height)
{
	const msplat::math::vec3 eye(0.0f, 0.0f, 3.0f);
	const msplat::math::vec3 target(0.0f, 0.0f, 0.0f);
	const msplat::math::mat4 view   = msplat::math::LookAt(eye, target, {0.0f, 1.0f, 0.0f});
	const float              aspect = static_cast<float>(width) / static_cast<float>(height);
	const msplat::math::mat4 proj   = msplat::math::Perspective(0.9f, aspect, 0.1f, 100.0f);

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

}        // namespace

ROJO_TEST(ppw_governor_contract)
{
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::Custom), "Custom") == 0);
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::Ultra), "Ultra") == 0);
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::Balanced), "Balanced") == 0);
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::Eco), "Eco") == 0);
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::MaxPpw), "Max-PPW") == 0);
	ROJO_ASSERT(std::strcmp(MobilePpwPresetName(MobilePpwPreset::AutoBudget), "Auto-Budget") == 0);

	ROJO_ASSERT(std::strcmp(ThermalStateName(ThermalState::Unknown), "Unknown") == 0);
	ROJO_ASSERT(std::strcmp(ThermalStateName(ThermalState::Nominal), "Nominal") == 0);
	ROJO_ASSERT(std::strcmp(ThermalStateName(ThermalState::Fair), "Fair") == 0);
	ROJO_ASSERT(std::strcmp(ThermalStateName(ThermalState::Serious), "Serious") == 0);
	ROJO_ASSERT(std::strcmp(ThermalStateName(ThermalState::Critical), "Critical") == 0);

	const MobilePpwTuning ultra    = TuningForPreset(MobilePpwPreset::Ultra);
	const MobilePpwTuning balanced = TuningForPreset(MobilePpwPreset::Balanced);
	const MobilePpwTuning eco      = TuningForPreset(MobilePpwPreset::Eco);
	const MobilePpwTuning maxPpw   = TuningForPreset(MobilePpwPreset::MaxPpw);

	// Exact calibrated table from #213 + strict monotonicity across Ultra -> Balanced -> Eco -> Max-PPW.
	ROJO_ASSERT(!ultra.foveationEnabled && Approx(ultra.shLodPixels, 0.0) && Approx(ultra.ellipseTightness, 1.0));
	ROJO_ASSERT(balanced.foveationEnabled && Approx(balanced.foveaInnerRadius, 0.55) && Approx(balanced.foveaOuterRadius, 0.85));
	ROJO_ASSERT(eco.foveationEnabled && Approx(eco.foveaInnerRadius, 0.40) && Approx(eco.foveaOuterRadius, 0.72));
	ROJO_ASSERT(maxPpw.foveationEnabled && Approx(maxPpw.foveaInnerRadius, 0.28) && Approx(maxPpw.foveaOuterRadius, 0.55));

	ROJO_ASSERT(balanced.foveaInnerRadius > eco.foveaInnerRadius && eco.foveaInnerRadius > maxPpw.foveaInnerRadius);
	ROJO_ASSERT(balanced.foveaOuterRadius > eco.foveaOuterRadius && eco.foveaOuterRadius > maxPpw.foveaOuterRadius);
	ROJO_ASSERT(balanced.foveaOuterRadius > balanced.foveaInnerRadius);
	ROJO_ASSERT(eco.foveaOuterRadius > eco.foveaInnerRadius);
	ROJO_ASSERT(maxPpw.foveaOuterRadius > maxPpw.foveaInnerRadius);

	ROJO_ASSERT(ultra.shLodPixels < balanced.shLodPixels && balanced.shLodPixels < eco.shLodPixels && eco.shLodPixels < maxPpw.shLodPixels);
	ROJO_ASSERT(ultra.ellipseTightness > balanced.ellipseTightness && balanced.ellipseTightness > eco.ellipseTightness && eco.ellipseTightness > maxPpw.ellipseTightness);
	ROJO_ASSERT(ultra.transmittanceStop < balanced.transmittanceStop && balanced.transmittanceStop < eco.transmittanceStop && eco.transmittanceStop < maxPpw.transmittanceStop);
	ROJO_ASSERT(ultra.alphaCullThreshold < balanced.alphaCullThreshold && balanced.alphaCullThreshold < eco.alphaCullThreshold && eco.alphaCullThreshold < maxPpw.alphaCullThreshold);
	return true;
}

ROJO_TEST(ppw_governor_auto_budget_downshift_and_thermal)
{
	MobilePpwGovernor gov;
	gov.Reset(MobilePpwPreset::Ultra, 8.33f);
	ROJO_ASSERT_EQ(0, gov.Level());
	ROJO_ASSERT(Approx(gov.TargetMs(), 8.33f, 1e-4));

	// Fast downshift under sustained frame-time overshoot (> 1.05x target = 8.75 ms).
	MobilePpwTuning t = gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 12.0, ThermalState::Nominal);
	ROJO_ASSERT_EQ(1, gov.Level());
	ROJO_ASSERT(t.foveationEnabled);

	for (int f = 0; f < 16; ++f)
	{
		t = gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 12.0, ThermalState::Nominal);
	}
	ROJO_ASSERT_EQ(3, gov.Level());
	ROJO_ASSERT(Approx(t.ellipseTightness, TuningForPreset(MobilePpwPreset::MaxPpw).ellipseTightness, 1e-5));

	// Thermal caps immediately force >= Balanced (Fair), >= Eco (Serious), Max-PPW (Critical) even when GPU time is tiny.
	gov.Reset(MobilePpwPreset::Ultra, 8.33f);
	gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 2.0, ThermalState::Fair);
	ROJO_ASSERT_EQ(1, gov.Level());

	// Under ThermalState::Fair, even 120 frames of 1.0 ms must never step back up to Ultra.
	for (int f = 0; f < 120; ++f)
	{
		gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 1.0, ThermalState::Fair);
		ROJO_ASSERT(gov.Level() >= 1);
	}

	gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 2.0, ThermalState::Serious);
	ROJO_ASSERT_EQ(2, gov.Level());

	gov.Update(MobilePpwPreset::AutoBudget, 8.33f, 2.0, ThermalState::Critical);
	ROJO_ASSERT_EQ(3, gov.Level());

	// Non-AutoBudget presets track directly without hysteresis lag.
	const MobilePpwTuning eco = gov.Update(MobilePpwPreset::Eco, 8.33f, 15.0, ThermalState::Nominal);
	ROJO_ASSERT_EQ(2, gov.Level());
	ROJO_ASSERT(Approx(eco.shLodPixels, 6.0, 1e-5));
	return true;
}

ROJO_TEST(ppw_governor_hysteresis_zero_oscillation)
{
	MobilePpwGovernor gov;
	gov.Reset(MobilePpwPreset::MaxPpw, 10.0f);
	ROJO_ASSERT_EQ(3, gov.Level());

	// Trigger cooldown by briefly touching Critical, then drop to Nominal + 5.0 ms (< 0.85 * 10.0 ms).
	gov.Update(MobilePpwPreset::AutoBudget, 10.0f, 5.0, ThermalState::Critical);
	ROJO_ASSERT_EQ(3, gov.Level());

	// During the 30-frame cooldown, level must stay pinned at 3 (zero premature upshift).
	for (int f = 0; f < 30; ++f)
	{
		gov.Update(MobilePpwPreset::AutoBudget, 10.0f, 5.0, ThermalState::Nominal);
		ROJO_ASSERT_EQ(3, gov.Level());
	}

	// Over the next 200 frames of sustained headroom, it should smoothly step 3 -> 2 -> 1 -> 0 one tier at a time.
	int prevLevel     = gov.Level();
	int upshiftEvents = 0;
	int framesSince   = 30;
	for (int f = 0; f < 220; ++f)
	{
		gov.Update(MobilePpwPreset::AutoBudget, 10.0f, 5.0, ThermalState::Nominal);
		const int cur = gov.Level();
		ROJO_ASSERT(cur <= prevLevel);
		ROJO_ASSERT(prevLevel - cur <= 1);
		if (cur < prevLevel)
		{
			ROJO_ASSERT(framesSince >= 30);
			++upshiftEvents;
			framesSince = 0;
		}
		else
		{
			++framesSince;
		}
		prevLevel = cur;
	}
	ROJO_ASSERT_EQ(0, gov.Level());
	ROJO_ASSERT_EQ(3, upshiftEvents);

	// Oscillation immunity: alternating jitter inside deadband [0.86, 1.04] * target -> 0 transitions!
	gov.Reset(MobilePpwPreset::Balanced, 10.0f);
	int transitions = 0;
	int last        = gov.Level();
	for (int f = 0; f < 200; ++f)
	{
		const double ms = (f % 2 == 0) ? 8.6 : 10.4;
		gov.Update(MobilePpwPreset::AutoBudget, 10.0f, ms, ThermalState::Nominal);
		if (gov.Level() != last)
		{
			++transitions;
			last = gov.Level();
		}
	}
	ROJO_ASSERT_EQ(0, transitions);

	// Wider noisy jitter alternating 8.0 ms and 11.0 ms (mean 9.5 ms): EMA stays inside deadband -> 0 oscillation!
	gov.Reset(MobilePpwPreset::Balanced, 10.0f);
	gov.Update(MobilePpwPreset::AutoBudget, 10.0f, 9.5, ThermalState::Nominal);
	transitions = 0;
	last        = gov.Level();
	for (int f = 0; f < 200; ++f)
	{
		const double ms = (f % 2 == 0) ? 8.0 : 11.0;
		gov.Update(MobilePpwPreset::AutoBudget, 10.0f, ms, ThermalState::Nominal);
		if (gov.Level() != last)
		{
			++transitions;
			last = gov.Level();
		}
	}
	ROJO_ASSERT(transitions <= 1);
	return true;
}

ROJO_TEST(ppw_dram_energy_monotonic_and_formatting)
{
	constexpr rojoRHI::Extent2D k720p{1280, 720};
	constexpr uint32_t          kSceneSplats = 1000000;
	constexpr uint32_t          kTiles720p   = 40 * 45;        // 1800 32x16 super-tiles

	GpuTelemetrySample fakeTel{};
	fakeTel.gpuModel               = "Apple M4 Pro";
	fakeTel.gpuCoreCount           = 16;
	fakeTel.deviceUtilizationPct   = 72.0f;
	fakeTel.rendererUtilizationPct = 68.0f;
	fakeTel.tilerUtilizationPct    = 51.0f;
	fakeTel.allocatedPbBytes       = 60ull * 1024ull * 1024ull;
	fakeTel.tiledSceneBytes        = 10ull * 1024ull * 1024ull;
	fakeTel.splitSceneCount        = 0;
	fakeTel.thermalState           = ThermalState::Nominal;
	fakeTel.available              = true;

	// Representative 720p counter snapshots across Ultra -> Balanced -> Eco -> Max-PPW.
	const std::array<ComputeRasterStats, 4> statsTable{{
	    {.activePairs = 2400000, .visibleSplats = 650000, .shEvalSplats = 650000, .occludedSplats = 0, .activeTiles = 1750, .totalTiles = kTiles720p, .foveatedTiles = {1800, 0, 0}, .sortPasses = 3, .outputBpp = 4, .valid = true},
	    {.activePairs = 1650000, .visibleSplats = 560000, .shEvalSplats = 260000, .occludedSplats = 0, .activeTiles = 1680, .totalTiles = kTiles720p, .foveatedTiles = {540, 620, 640}, .sortPasses = 3, .outputBpp = 4, .valid = true},
	    {.activePairs = 1200000, .visibleSplats = 470000, .shEvalSplats = 120000, .occludedSplats = 0, .activeTiles = 1590, .totalTiles = kTiles720p, .foveatedTiles = {320, 560, 920}, .sortPasses = 3, .outputBpp = 4, .valid = true},
	    {.activePairs = 850000, .visibleSplats = 380000, .shEvalSplats = 45000, .occludedSplats = 0, .activeTiles = 1480, .totalTiles = kTiles720p, .foveatedTiles = {180, 420, 1200}, .sortPasses = 3, .outputBpp = 4, .valid = true},
	}};
	const std::array<double, 4>             gpuMsTable{5.8, 3.9, 3.0, 2.3};

	std::array<MobilePpwMetrics, 4> metrics{};
	for (size_t i = 0; i < 4; ++i)
	{
		metrics[i] = EstimateMobilePpwMetrics(statsTable[i], k720p, kSceneSplats, gpuMsTable[i], true, false, fakeTel);
		ROJO_ASSERT(metrics[i].valid);
		ROJO_ASSERT(metrics[i].totalDramMinMb <= metrics[i].totalDramNominalMb);
		ROJO_ASSERT(metrics[i].totalDramNominalMb <= metrics[i].totalDramMaxMb);
		ROJO_ASSERT(Approx(metrics[i].framebufferCompositeMb, 11.0592, 1e-4));
		ROJO_ASSERT(Approx(metrics[i].dramEnergyNominalMj, metrics[i].totalDramNominalMb * 0.096, 1e-6));
		ROJO_ASSERT(metrics[i].a18ProFpsPerWatt > metrics[i].sd8EliteFpsPerWatt);
	}

	// Strictly monotonic DRAM/energy savings & modelled PPW gain across Ultra -> Balanced -> Eco -> Max-PPW.
	for (size_t i = 0; i < 3; ++i)
	{
		ROJO_ASSERT(metrics[i].totalDramNominalMb > metrics[i + 1].totalDramNominalMb);
		ROJO_ASSERT(metrics[i].dramEnergyNominalMj > metrics[i + 1].dramEnergyNominalMj);
		ROJO_ASSERT(metrics[i].a18ProFpsPerWatt < metrics[i + 1].a18ProFpsPerWatt);
		ROJO_ASSERT(metrics[i].sd8EliteFpsPerWatt < metrics[i + 1].sd8EliteFpsPerWatt);
	}

	// Verify HDR RGBA16F (+8 B/px write+read) and separate UI pass (+8 B/px) and Hi-Z depth (+4 B/px + 4 B/tile).
	ComputeRasterStats hdrStats = statsTable[0];
	hdrStats.outputBpp          = 8;
	const auto hdrUnified       = EstimateMobilePpwMetrics(hdrStats, k720p, kSceneSplats, 6.0, true, false, fakeTel);
	const auto sdrSeparateUi    = EstimateMobilePpwMetrics(statsTable[0], k720p, kSceneSplats, 6.0, false, false, fakeTel);
	const auto sdrWithHiz       = EstimateMobilePpwMetrics(statsTable[0], k720p, kSceneSplats, 6.0, true, true, fakeTel);
	ROJO_ASSERT(Approx(hdrUnified.framebufferCompositeMb, 18.432, 1e-4));
	ROJO_ASSERT(Approx(sdrSeparateUi.framebufferCompositeMb, 18.432, 1e-4));
	ROJO_ASSERT(Approx(sdrWithHiz.hizDepthMb, (4.0 * 1280.0 * 720.0 + 4.0 * kTiles720p) / 1e6, 1e-5));

	// Verify FormatMobilePpw output contains all required fields and transparent Modelled labels.
	const std::string report = FormatMobilePpw(sdrWithHiz);
	for (const char *token : {"ActivePairs", "Visible / SH / Occluded", "Tiles (1x1 / 2x1 / 2x2)",
	                          "DRAM MB/frame", "DRAM Energy", "Modelled A18 Pro PPW", "Modelled SD 8 Elite PPW",
	                          "Thermal: Nominal", "GPU Util: 72%", "SplitSceneCount: 0", "hiz "})
	{
		if (report.find(token) == std::string::npos)
		{
			std::cerr << "FormatMobilePpw missing token '" << token << "':\n"
			          << report;
			return false;
		}
	}
	return true;
}

ROJO_TEST(ppw_cli_options_parsing)
{
	const auto balanced = ParseOptions(std::array{"--technique", "compute", "--ppw-preset", "balanced", "--foveation-vis", "--demo-occluder"});
	ROJO_ASSERT(balanced.has_value());
	ROJO_ASSERT(balanced->splats.ppwPreset == MobilePpwPreset::Balanced);
	ROJO_ASSERT(balanced->splats.foveationEnabled);
	ROJO_ASSERT(Approx(balanced->splats.foveaInnerRadius, 0.55, 1e-5));
	ROJO_ASSERT(Approx(balanced->splats.foveaOuterRadius, 0.85, 1e-5));
	ROJO_ASSERT(Approx(balanced->splats.shLodPixels, 3.0, 1e-5));
	ROJO_ASSERT(Approx(balanced->splats.ellipseTightness, 0.85, 1e-5));
	ROJO_ASSERT(balanced->splats.foveationVis);
	ROJO_ASSERT(balanced->splats.demoOccluder);
	ROJO_ASSERT(!balanced->splats.hdrComputeOutput);

	// --target-ms automatically enables Auto-Budget governor.
	const auto autoBudget = ParseOptions(std::array{"--target-ms", "6.25", "--hdr-compute-output"});
	ROJO_ASSERT(autoBudget.has_value());
	ROJO_ASSERT(autoBudget->splats.ppwPreset == MobilePpwPreset::AutoBudget);
	ROJO_ASSERT(Approx(autoBudget->splats.targetFrameMs, 6.25, 1e-5));
	ROJO_ASSERT(autoBudget->splats.hdrComputeOutput);

	// Manual tuning overrides after a preset keep the rest of the preset and switch to Custom so governor won't clobber them.
	const auto custom = ParseOptions(std::array{
	    "--ppw-preset", "eco", "--foveation", "0.35,0.68", "--ellipse-tightness", "0.62",
	    "--stop-transmittance", "0.02", "--alpha-cull", "0.015"});
	ROJO_ASSERT(custom.has_value());
	ROJO_ASSERT(custom->splats.ppwPreset == MobilePpwPreset::Custom);
	ROJO_ASSERT(custom->splats.foveationEnabled);
	ROJO_ASSERT(Approx(custom->splats.foveaInnerRadius, 0.35, 1e-5));
	ROJO_ASSERT(Approx(custom->splats.foveaOuterRadius, 0.68, 1e-5));
	ROJO_ASSERT(Approx(custom->splats.shLodPixels, 6.0, 1e-5));
	ROJO_ASSERT(Approx(custom->splats.ellipseTightness, 0.62, 1e-5));
	ROJO_ASSERT(Approx(custom->splats.transmittanceStop, 0.02, 1e-5));
	ROJO_ASSERT(Approx(custom->splats.alphaCullThreshold, 0.015, 1e-5));

	const auto noFov = ParseOptions(std::array{"--ppw-preset", "max-ppw", "--no-foveation"});
	ROJO_ASSERT(noFov.has_value() && !noFov->splats.foveationEnabled && noFov->splats.ppwPreset == MobilePpwPreset::Custom);

	// Usage documents every new flag.
	for (const char *flag : {"--ppw-preset", "--target-ms", "--foveation", "--no-foveation", "--foveation-vis",
	                         "--ellipse-tightness", "--stop-transmittance", "--alpha-cull", "--hdr-compute-output", "--demo-occluder"})
	{
		ROJO_ASSERT(kUsage.find(flag) != std::string_view::npos);
	}

	// Bad inputs rejected with error naming the option.
	ROJO_ASSERT(Refused({"--ppw-preset", "turbo"}));
	ROJO_ASSERT(Refused({"--target-ms", "0"}));
	ROJO_ASSERT(Refused({"--target-ms", "-5"}));
	ROJO_ASSERT(Refused({"--foveation", "0.8,0.5"}));
	ROJO_ASSERT(Refused({"--foveation", "0.5"}));
	ROJO_ASSERT(Refused({"--ellipse-tightness", "0.05"}));
	ROJO_ASSERT(Refused({"--stop-transmittance", "0.9"}));
	ROJO_ASSERT(Refused({"--alpha-cull", "0"}));
	return true;
}

ROJO_TEST(ppw_macos_non_root_telemetry_smoke)
{
	const GpuTelemetrySample first = SampleGpuTelemetry();
	const auto               t0    = std::chrono::steady_clock::now();
	GpuTelemetrySample       cached{};
	for (int i = 0; i < 64; ++i)
	{
		cached = SampleGpuTelemetry();
	}
	const double repeatUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

#if defined(__APPLE__)
	ROJO_ASSERT(first.available);
	ROJO_ASSERT(first.thermalState != ThermalState::Unknown);
	ROJO_ASSERT(!first.gpuModel.empty());
	ROJO_ASSERT(first.gpuCoreCount > 0u);
	ROJO_ASSERT(first.deviceUtilizationPct >= 0.0f && first.deviceUtilizationPct <= 100.0f);
	ROJO_ASSERT(cached.gpuModel == first.gpuModel);
	ROJO_ASSERT(cached.gpuCoreCount == first.gpuCoreCount);
	std::cout << "  [ppw_macos_non_root_telemetry_smoke] " << first.gpuModel << " (" << first.gpuCoreCount
	          << "c) thermal=" << ThermalStateName(first.thermalState)
	          << " util=" << first.deviceUtilizationPct << "% (R " << first.rendererUtilizationPct
	          << "% / T " << first.tilerUtilizationPct << "%) PB=" << (double(first.allocatedPbBytes) / (1024.0 * 1024.0))
	          << " MiB splits=" << first.splitSceneCount << " 64x-cached=" << repeatUs << " us" << std::endl;
#else
	(void) repeatUs;
	ROJO_ASSERT(!first.available);
	ROJO_ASSERT(first.thermalState == ThermalState::Unknown);
	ROJO_ASSERT(!cached.available);
#endif
	return true;
}

ROJO_TEST(ppw_ui_prepare_render_in_pass_smoke)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	rojoRHI::Device            &device = test.device;
	constexpr rojoRHI::Extent2D kSize{320, 240};

	auto targetRes = device.createTexture({.format = kColorFormat, .extent = {kSize.width, kSize.height, 1}, .usage = rojoRHI::TextureUsage::RenderTarget, .label = "ppw-ui-target"});
	auto fenceRes  = device.createFence(0, "ppw-ui-fence");
	ROJO_ASSERT(targetRes.has_value() && fenceRes.has_value());

	Ui                 ui(device, nullptr, {.backend = "Test", .adapter = "TestGPU", .splatCount = 100, .shDegree = 3}, true);
	SplatSettings      settings{};
	ComputeRasterStats fakeStats{.activePairs = 12345, .visibleSplats = 456, .shEvalSplats = 234, .activeTiles = 42, .totalTiles = 150, .foveatedTiles = {50, 50, 50}, .sortPasses = 3, .outputBpp = 4, .valid = true};
	ui.SetPpwMetrics(EstimateMobilePpwMetrics(fakeStats, kSize, 1000, 3.2, true, false, SampleGpuTelemetry()));
	ui.NewFrame(msplat::app::Camera{}, kSize, true, settings);

	device.beginFrame();
	rojoRHI::CommandList list  = device.acquireCommandList(rojoRHI::QueueType::Graphics, "ppw-ui-singlepass");
	const bool           hasUi = ui.Prepare(list);
	ROJO_ASSERT(hasUi);

	const std::array toTarget{rojoRHI::TextureBarrier{
	    .texture   = *targetRes,
	    .srcStage  = rojoRHI::Stage::ColorAttachment,
	    .dstStage  = rojoRHI::Stage::ColorAttachment,
	    .dstAccess = rojoRHI::Access::ColorAttachmentRead | rojoRHI::Access::ColorAttachmentWrite,
	    .oldLayout = rojoRHI::Layout::Undefined,
	    .newLayout = rojoRHI::Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);

	const std::array colors{rojoRHI::ColorAttachment{.texture = *targetRes, .load = rojoRHI::LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, kSize.width, kSize.height}, .label = "unified-ui-test"});
	ui.RenderInPass(list);
	list.endRenderPass();

	Submit(device, list, *fenceRes, 1);
	device.wait({*fenceRes, 1}, UINT64_MAX);
	device.destroy(*fenceRes);
	device.destroy(*targetRes);
	return true;
}

ROJO_TEST(ppw_flat_scale_reg_schedule_and_gpu_gradient)
{
	// Part 1: Verify TrainOptimizer schedules flat-surfel regularization only in final 50% of steps with floor 5e-4 * extent.
	{
		TrainConfig cfg{};
		cfg.totalSteps                   = 1000;
		cfg.hyper.opacityRegWeight       = 0.0f;
		cfg.hyper.lateOpacityRegWeight   = 0.0f;
		cfg.hyper.scaleRegWeight         = 0.0f;
		cfg.hyper.flatScaleRegWeight     = 0.0f;
		cfg.hyper.flatScaleStartFraction = 0.5f;
		const float bg[3]                = {0.0f, 0.0f, 0.0f};

		const auto offParams = TrainOptimizer::BuildStepParams(cfg, 750, 4.0f, bg);
		ROJO_ASSERT_EQ(0.0f, offParams.flatScaleRegWeight);
		ROJO_ASSERT_EQ(0.0f, offParams.flatScaleMin);
		ROJO_ASSERT(!offParams.enableReg);

		cfg.hyper.flatScaleRegWeight = 1e-5f;
		for (uint32_t earlyStep : {1u, 250u, 499u})
		{
			const auto sp = TrainOptimizer::BuildStepParams(cfg, earlyStep, 4.0f, bg);
			ROJO_ASSERT_EQ(0.0f, sp.flatScaleRegWeight);
			ROJO_ASSERT_EQ(0.0f, sp.flatScaleMin);
			ROJO_ASSERT(!sp.enableReg);
		}
		for (uint32_t lateStep : {500u, 750u, 1000u})
		{
			const auto sp = TrainOptimizer::BuildStepParams(cfg, lateStep, 4.0f, bg);
			ROJO_ASSERT(Approx(sp.flatScaleRegWeight, 1e-5, 1e-10));
			ROJO_ASSERT(Approx(sp.flatScaleMin, 5e-4 * 4.0, 1e-8));
			ROJO_ASSERT(sp.enableReg);
		}
	}

#ifdef MSPLAT_ROJO_NULL
	return true;
#else
	// Part 2: GPU finite-difference + Adam direction verification of flatScaleRegGrad inside TrainBackwardStep.
	TestDevice td;
	ROJO_ASSERT(td.valid);
	rojoRHI::Device &device = td.device;

	constexpr uint32_t kWidth  = 64;
	constexpr uint32_t kHeight = 64;
	constexpr uint32_t kCount  = 4;
	const TrainCamera  cam     = MakeFlatRegCamera(kWidth, kHeight);

	// 4 visible splats exercising all 4 branches of flatScaleRegGrad:
	//   Splat 0: shortest axis = X (-2.2) -> exp(-2.2) ~= 0.1108 > flatMin (0.01)
	//   Splat 1: shortest axis = Y (-2.5) -> exp(-2.5) ~= 0.0821 > flatMin (0.01)
	//   Splat 2: shortest axis = Z (-2.0) -> exp(-2.0) ~= 0.1353 > flatMin (0.01)
	//   Splat 3: shortest axis = Y (-6.0) -> exp(-6.0) ~= 0.00248 <= flatMin (0.01) => gated to 0!
	TrainInitData init{};
	init.count = kCount;
	init.posOpacity.assign({
	    -0.55f,
	    0.35f,
	    0.0f,
	    1.0f,
	    0.55f,
	    0.35f,
	    0.0f,
	    1.0f,
	    -0.55f,
	    -0.35f,
	    0.0f,
	    1.0f,
	    0.55f,
	    -0.35f,
	    0.0f,
	    1.0f,
	});
	init.logScale.assign({
	    -2.20f,
	    -1.30f,
	    -1.50f,
	    0.0f,
	    -1.20f,
	    -2.50f,
	    -1.40f,
	    0.0f,
	    -1.10f,
	    -1.30f,
	    -2.00f,
	    0.0f,
	    -1.20f,
	    -6.00f,
	    -1.40f,
	    0.0f,
	});
	init.quat.assign({
	    0.0f,
	    0.0f,
	    0.0f,
	    1.0f,
	    0.0f,
	    0.0f,
	    0.0f,
	    1.0f,
	    0.0f,
	    0.0f,
	    0.0f,
	    1.0f,
	    0.0f,
	    0.0f,
	    0.0f,
	    1.0f,
	});
	init.shDC.assign({
	    0.5f,
	    0.2f,
	    0.1f,
	    0.0f,
	    0.1f,
	    0.5f,
	    0.2f,
	    0.0f,
	    0.2f,
	    0.1f,
	    0.5f,
	    0.0f,
	    0.4f,
	    0.4f,
	    0.4f,
	    0.0f,
	});
	init.shRest.assign(kCount * kShRestStride, 0.0f);

	auto buffers  = TrainBuffers::Create(device, {.maxSplats = 16, .width = kWidth, .height = kHeight, .tilesPerSplat = 16, .enableDebugGrads = true}).value();
	auto forward  = TrainForward::Create(device).value();
	auto backward = TrainBackward::Create(device).value();
	auto fence    = device.createFence(0, "flat-reg-fence").value();
	ROJO_ASSERT(buffers.UploadInitialSplats(device, init).has_value());

	const std::vector<float> dPixels(size_t(kWidth) * kHeight * 4u, 0.001f);
	uint64_t                 fenceVal = 0;

	auto runDump = [&](bool enableReg, float flatWeight, float flatMin) -> std::vector<TrainParamGrad> {
		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "flat-reg-dump");
		tx.Upload<float>(list, dPixels, buffers.DL_DPixels());
		list.barrier(std::array{kCopyToCompute});

		TrainForwardParams fwd{};
		fwd.activeShDegree   = 0;
		fwd.uncappedEllipseT = true;
		forward.Record(device, list, buffers, cam, fwd);

		TrainStepParams step{};
		step.activeShDegree     = 0;
		step.skipAdam           = true;
		step.dumpDebugGrads     = true;
		step.accumDensify       = false;
		step.enableReg          = enableReg;
		step.opacityRegWeight   = 0.0f;
		step.scaleRegWeight     = 0.0f;
		step.flatScaleRegWeight = flatWeight;
		step.flatScaleMin       = flatMin;
		backward.Record(device, list, buffers, cam, step);

		list.barrier(std::array{kComputeToCopy});
		auto rb = tx.Readback(list, buffers.DebugGrads(), kCount * sizeof(TrainParamGrad));
		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);
		return tx.Read<TrainParamGrad>(rb, kCount);
	};

	constexpr float kFlatWeight = 0.05f;
	constexpr float kFlatMin    = 0.01f;
	const auto      baseGrads   = runDump(false, 0.0f, 0.0f);
	const auto      flatGrads   = runDump(true, kFlatWeight, kFlatMin);

	// Double-precision central finite difference of L_flat(logScale) = w * min(exp(lx), exp(ly), exp(lz)).
	auto evalLFlat = [&](double lx, double ly, double lz) -> double {
		const double sx   = std::exp(lx);
		const double sy   = std::exp(ly);
		const double sz   = std::exp(lz);
		const double sMin = std::min({sx, sy, sz});
		return sMin > double(kFlatMin) ? double(kFlatWeight) * sMin : 0.0;
	};

	constexpr double kEps = 1e-5;
	for (uint32_t i = 0; i < kCount; ++i)
	{
		const double lx = init.logScale[i * 4 + 0];
		const double ly = init.logScale[i * 4 + 1];
		const double lz = init.logScale[i * 4 + 2];
		const double fd[3]{
		    (evalLFlat(lx + kEps, ly, lz) - evalLFlat(lx - kEps, ly, lz)) / (2.0 * kEps),
		    (evalLFlat(lx, ly + kEps, lz) - evalLFlat(lx, ly - kEps, lz)) / (2.0 * kEps),
		    (evalLFlat(lx, ly, lz + kEps) - evalLFlat(lx, ly, lz - kEps)) / (2.0 * kEps),
		};
		for (int axis = 0; axis < 3; ++axis)
		{
			const double gpuDelta = double(flatGrads[i].dLogScale[axis]) - double(baseGrads[i].dLogScale[axis]);
			ROJO_ASSERT(std::abs(gpuDelta - fd[axis]) < 1e-5);
		}
	}
	// Verify exact active axes & floor gate:
	ROJO_ASSERT(flatGrads[0].dLogScale[0] - baseGrads[0].dLogScale[0] > 0.005f);
	ROJO_ASSERT(Approx(flatGrads[0].dLogScale[1], baseGrads[0].dLogScale[1], 1e-6));
	ROJO_ASSERT(Approx(flatGrads[0].dLogScale[2], baseGrads[0].dLogScale[2], 1e-6));
	ROJO_ASSERT(flatGrads[1].dLogScale[1] - baseGrads[1].dLogScale[1] > 0.003f);
	ROJO_ASSERT(flatGrads[2].dLogScale[2] - baseGrads[2].dLogScale[2] > 0.006f);
	for (int axis = 0; axis < 3; ++axis)
	{
		ROJO_ASSERT(Approx(flatGrads[3].dLogScale[axis], baseGrads[3].dLogScale[axis], 1e-7));
	}

	// Verify an actual Adam step shrinks ONLY the shortest axis when flat-surfel reg is enabled,
	// while leaving non-shortest axes and the floor-gated splat (splat 3) identical to flatWeight == 0.
	auto runAdamStep = [&](float flatWeight, TrainInitData &out) -> bool {
		if (!buffers.UploadInitialSplats(device, init).has_value())
		{
			return false;
		}
		Transfer tx(device);
		device.beginFrame();
		auto list = device.acquireCommandList(rojoRHI::QueueType::Graphics, "flat-reg-adam");
		tx.Upload<float>(list, dPixels, buffers.DL_DPixels());
		list.barrier(std::array{kCopyToCompute});

		TrainForwardParams fwd{};
		fwd.activeShDegree   = 0;
		fwd.uncappedEllipseT = true;
		forward.Record(device, list, buffers, cam, fwd);

		TrainStepParams step{};
		step.activeShDegree     = 0;
		step.lrPos              = 0.0f;
		step.lrOpacity          = 0.0f;
		step.lrScale            = 0.05f;
		step.lrQuat             = 0.0f;
		step.lrShDC             = 0.0f;
		step.lrShRest           = 0.0f;
		step.skipAdam           = false;
		step.dumpDebugGrads     = false;
		step.accumDensify       = false;
		step.enableReg          = true;
		step.flatScaleRegWeight = flatWeight;
		step.flatScaleMin       = kFlatMin;
		backward.Record(device, list, buffers, cam, step);

		Submit(device, list, fence, ++fenceVal);
		device.wait({fence, fenceVal}, UINT64_MAX);
		return buffers.ReadbackSplats(device, out).has_value();
	};

	TrainInitData afterBase{};
	TrainInitData afterFlat{};
	ROJO_ASSERT(runAdamStep(0.0f, afterBase));
	ROJO_ASSERT(runAdamStep(1.0f, afterFlat));

	// Active splats 0 (X), 1 (Y), 2 (Z): shortest axis shrinks (~0.05), other two axes are unchanged vs flatWeight == 0.
	ROJO_ASSERT(afterFlat.logScale[0 * 4 + 0] < init.logScale[0 * 4 + 0] - 0.04f);
	ROJO_ASSERT(Approx(afterFlat.logScale[0 * 4 + 1], afterBase.logScale[0 * 4 + 1], 1e-6));
	ROJO_ASSERT(Approx(afterFlat.logScale[0 * 4 + 2], afterBase.logScale[0 * 4 + 2], 1e-6));

	ROJO_ASSERT(Approx(afterFlat.logScale[1 * 4 + 0], afterBase.logScale[1 * 4 + 0], 1e-6));
	ROJO_ASSERT(afterFlat.logScale[1 * 4 + 1] < init.logScale[1 * 4 + 1] - 0.04f);
	ROJO_ASSERT(Approx(afterFlat.logScale[1 * 4 + 2], afterBase.logScale[1 * 4 + 2], 1e-6));

	ROJO_ASSERT(Approx(afterFlat.logScale[2 * 4 + 0], afterBase.logScale[2 * 4 + 0], 1e-6));
	ROJO_ASSERT(Approx(afterFlat.logScale[2 * 4 + 1], afterBase.logScale[2 * 4 + 1], 1e-6));
	ROJO_ASSERT(afterFlat.logScale[2 * 4 + 2] < init.logScale[2 * 4 + 2] - 0.04f);

	// Floor-gated splat 3 (min(s) <= kFlatMin): ALL 3 axes match flatWeight == 0 identically.
	for (int axis = 0; axis < 3; ++axis)
	{
		ROJO_ASSERT(Approx(afterFlat.logScale[3 * 4 + axis], afterBase.logScale[3 * 4 + axis], 1e-6));
	}

	device.destroy(fence);
	backward.Destroy(device);
	forward.Destroy(device);
	buffers.Destroy(device);
	return true;
#endif
}
