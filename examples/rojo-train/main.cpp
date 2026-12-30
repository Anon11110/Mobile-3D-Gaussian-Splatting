#include "debug_failures.h"
#include "splat_scene.h"
#include "synthetic_dataset.h"
#include "trainer.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <msplat/engine/dataset/colmap_loader.h>
#include <msplat/engine/splat/splat_writer.h>
#include <rojoRHI/RHI.h>
#include <string>
#include <string_view>

namespace
{

struct CliOptions
{
	std::filesystem::path syntheticPath;
	std::filesystem::path colmapDir;
	std::filesystem::path exportPath;
	std::filesystem::path evalDir;
	uint32_t              views          = 48;
	uint32_t              width          = 640;
	uint32_t              height         = 360;
	bool                  sizeExplicit   = false;
	uint32_t              steps          = 1000;
	uint32_t              batch          = 16;
	uint32_t              initSplats     = 10000;
	uint32_t              maxSplats      = 400000;
	float                 initJitter     = 0.02f;
	uint32_t              shDegree       = 3;
	uint32_t              evalEvery      = 250;
	uint32_t              seed           = 42;
	float                 lambdaL2       = -1.0f;        // < 0 uses TrainHyperParams default
	float                 gradThresh     = -1.0f;        // < 0 uses TrainHyperParams default
	float                 compactBox     = -1.0f;        // < 0 uses TrainHyperParams default
	float                 lateEntropyReg = -1.0f;        // < 0 uses TrainHyperParams default
	float                 flatReg        = -1.0f;        // < 0 uses TrainHyperParams default (0.0)
	bool                  hasOrbitTarget = false;
	float                 orbitTarget[3] = {0.0f, 0.0f, 0.0f};
	float                 orbitRadius    = 0.0f;
	bool                  flipUp         = true;
	bool                  densify        = true;
	bool                  progressiveRes = true;
	bool                  ssim           = true;
	bool                  morton         = true;
	bool                  noWaveOps      = false;
	bool                  timings        = false;
	bool                  help           = false;
};

void PrintUsage()
{
	std::cout
	    << "Usage: rojo-train (--synthetic <scene.ply> | --colmap <dir>) [options]\n"
	    << "  --synthetic <ply>      Track A: generate multi-view GT directly on GPU from PLY\n"
	    << "  --colmap <dir>         Track B: load COLMAP sparse/0/*.bin + images/\n"
	    << "  --views <N>            Synthetic orbit views (default: 48)\n"
	    << "  --size <WxH>           Target image resolution (default: 640x360)\n"
	    << "  --width <W>            Override target width\n"
	    << "  --height <H>           Override target height\n"
	    << "  --orbit-target <x,y,z> Synthetic orbit look-at target (overrides auto hero-core framing)\n"
	    << "  --orbit-radius <R>     Synthetic camera orbit distance from target (0 = auto)\n"
	    << "  --flip-up              Flip synthetic camera up vector to -Y (default, for COLMAP Y-down scenes)\n"
	    << "  --no-flip-up           Keep synthetic camera up vector as +Y (for Y-up scenes)\n"
	    << "  --steps <N>            Total training steps (default: 1000)\n"
	    << "  --batch <N>            Training steps recorded per GPU submit (default: 16)\n"
	    << "  --init-splats <N>      Initial sparse point count for synthetic mode (default: 10000)\n"
	    << "  --max-splats <N>       GPU pool capacity (default: 400000)\n"
	    << "  --init-jitter <F>      Gaussian jitter fraction of framing radius (default: 0.02)\n"
	    << "  --sh-degree <0..3>     Max spherical harmonics degree (default: 3)\n"
	    << "  --lambda-l2 <F>        Override fused L2 loss weight (default: 4.0)\n"
	    << "  --grad-thresh <F>      Override densification gradient threshold (default: 0.001)\n"
	    << "  --compact-box <F>      Override training ellipse-vs-tile box multiplier (default: 0.75)\n"
	    << "  --late-entropy-reg <F> Override late binary-entropy opacity reg weight (default: 0.002)\n"
	    << "  --flat-reg <F>         2DGS flat-surfel shortest-axis L1 scale reg weight (default: 0.0, final 50% steps)\n"
	    << "  --eval-every <N>       Run holdout evaluation every N steps (default: 250, 0 disables)\n"
	    << "  --seed <N>             PRNG seed (default: 42)\n"
	    << "  --no-densify           Disable adaptive densification and pruning\n"
	    << "  --no-morton            Disable post-densify/prune GPU Morton reorder\n"
	    << "  --no-progressive-res   Train at full resolution from step 1\n"
	    << "  --no-ssim              Disable fused 3x3 SSIM loss (use L1/L2 only)\n"
	    << "  --no-wave-ops          Force portable TGSM backward reduction\n"
	    << "  --export <out.ply>     Export trained splats as standard 3DGS binary PLY\n"
	    << "  --eval-dir <dir>       Write holdout gt_XX.ppm and render_XX.ppm for FLIP eval\n"
	    << "  --timings              Print detailed phase timings\n"
	    << "  --help, -h             Show this help message\n";
}

bool ParseFloat(std::string_view text, float &out)
{
	try
	{
		size_t            pos = 0;
		const std::string s(text);
		out = std::stof(s, &pos);
		return pos == s.size();
	}
	catch (...)
	{
		return false;
	}
}

bool ParseVec3(std::string_view text, float out[3])
{
	const size_t c1 = text.find(',');
	if (c1 == std::string_view::npos)
	{
		return false;
	}
	const size_t c2 = text.find(',', c1 + 1);
	if (c2 == std::string_view::npos)
	{
		return false;
	}
	return ParseFloat(text.substr(0, c1), out[0]) &&
	       ParseFloat(text.substr(c1 + 1, c2 - c1 - 1), out[1]) &&
	       ParseFloat(text.substr(c2 + 1), out[2]);
}

bool ParseUint(std::string_view text, uint32_t &out)
{
	const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
	return ec == std::errc{} && ptr == text.data() + text.size();
}

bool ParseSize(std::string_view text, uint32_t &w, uint32_t &h)
{
	const size_t x = text.find('x');
	if (x == std::string_view::npos)
	{
		return false;
	}
	return ParseUint(text.substr(0, x), w) && ParseUint(text.substr(x + 1), h) && w > 0 && h > 0;
}

bool ParseArgs(int argc, char *argv[], CliOptions &opts, std::string &err)
{
	for (int i = 1; i < argc; ++i)
	{
		const std::string_view arg(argv[i]);
		auto                   next = [&](std::string_view &val) -> bool {
			if (i + 1 >= argc)
			{
				err = std::format("missing value after {}", arg);
				return false;
			}
			val = argv[++i];
			return true;
		};

		std::string_view val;
		if (arg == "--help" || arg == "-h")
		{
			opts.help = true;
			return true;
		}
		if (arg == "--synthetic")
		{
			if (!next(val))
				return false;
			opts.syntheticPath = val;
		}
		else if (arg == "--colmap")
		{
			if (!next(val))
				return false;
			opts.colmapDir = val;
		}
		else if (arg == "--export")
		{
			if (!next(val))
				return false;
			opts.exportPath = val;
		}
		else if (arg == "--eval-dir")
		{
			if (!next(val))
				return false;
			opts.evalDir = val;
		}
		else if (arg == "--size")
		{
			if (!next(val) || !ParseSize(val, opts.width, opts.height))
			{
				err = "invalid --size value (expected WxH)";
				return false;
			}
			opts.sizeExplicit = true;
		}
		else if (arg == "--views")
		{
			if (!next(val) || !ParseUint(val, opts.views) || opts.views == 0)
			{
				err = "invalid --views value";
				return false;
			}
		}
		else if (arg == "--width")
		{
			if (!next(val) || !ParseUint(val, opts.width) || opts.width == 0)
			{
				err = "invalid --width value";
				return false;
			}
			opts.sizeExplicit = true;
		}
		else if (arg == "--height")
		{
			if (!next(val) || !ParseUint(val, opts.height) || opts.height == 0)
			{
				err = "invalid --height value";
				return false;
			}
			opts.sizeExplicit = true;
		}
		else if (arg == "--orbit-target")
		{
			if (!next(val) || !ParseVec3(val, opts.orbitTarget))
			{
				err = "invalid --orbit-target value (expected x,y,z)";
				return false;
			}
			opts.hasOrbitTarget = true;
		}
		else if (arg == "--orbit-radius")
		{
			if (!next(val) || !ParseFloat(val, opts.orbitRadius) || opts.orbitRadius < 0.0f)
			{
				err = "invalid --orbit-radius value";
				return false;
			}
		}
		else if (arg == "--flip-up")
		{
			opts.flipUp = true;
		}
		else if (arg == "--no-flip-up")
		{
			opts.flipUp = false;
		}
		else if (arg == "--lambda-l2")
		{
			if (!next(val) || !ParseFloat(val, opts.lambdaL2) || opts.lambdaL2 < 0.0f)
			{
				err = "invalid --lambda-l2 value";
				return false;
			}
		}
		else if (arg == "--grad-thresh")
		{
			if (!next(val) || !ParseFloat(val, opts.gradThresh) || opts.gradThresh <= 0.0f)
			{
				err = "invalid --grad-thresh value";
				return false;
			}
		}
		else if (arg == "--compact-box")
		{
			if (!next(val) || !ParseFloat(val, opts.compactBox) || !std::isfinite(opts.compactBox) || opts.compactBox <= 0.0f)
			{
				err = "invalid --compact-box value (expected > 0)";
				return false;
			}
		}
		else if (arg == "--late-entropy-reg")
		{
			if (!next(val) || !ParseFloat(val, opts.lateEntropyReg) || !std::isfinite(opts.lateEntropyReg) || opts.lateEntropyReg < 0.0f)
			{
				err = "invalid --late-entropy-reg value (expected >= 0)";
				return false;
			}
		}
		else if (arg == "--flat-reg")
		{
			if (!next(val) || !ParseFloat(val, opts.flatReg) || !std::isfinite(opts.flatReg) || opts.flatReg < 0.0f)
			{
				err = "invalid --flat-reg value (expected >= 0)";
				return false;
			}
		}
		else if (arg == "--steps")
		{
			if (!next(val) || !ParseUint(val, opts.steps))
			{
				err = "invalid --steps value";
				return false;
			}
		}
		else if (arg == "--batch")
		{
			if (!next(val) || !ParseUint(val, opts.batch) || opts.batch == 0)
			{
				err = "invalid --batch value";
				return false;
			}
		}
		else if (arg == "--init-splats")
		{
			if (!next(val) || !ParseUint(val, opts.initSplats))
			{
				err = "invalid --init-splats value";
				return false;
			}
		}
		else if (arg == "--max-splats")
		{
			if (!next(val) || !ParseUint(val, opts.maxSplats) || opts.maxSplats == 0)
			{
				err = "invalid --max-splats value";
				return false;
			}
		}
		else if (arg == "--init-jitter")
		{
			if (!next(val))
				return false;
			try
			{
				opts.initJitter = std::stof(std::string(val));
			}
			catch (...)
			{
				err = "invalid --init-jitter value";
				return false;
			}
		}
		else if (arg == "--sh-degree")
		{
			if (!next(val) || !ParseUint(val, opts.shDegree) || opts.shDegree > 3)
			{
				err = "invalid --sh-degree value (expected 0..3)";
				return false;
			}
		}
		else if (arg == "--eval-every")
		{
			if (!next(val) || !ParseUint(val, opts.evalEvery))
			{
				err = "invalid --eval-every value";
				return false;
			}
		}
		else if (arg == "--seed")
		{
			if (!next(val) || !ParseUint(val, opts.seed))
			{
				err = "invalid --seed value";
				return false;
			}
		}
		else if (arg == "--no-densify")
		{
			opts.densify = false;
		}
		else if (arg == "--no-morton")
		{
			opts.morton = false;
		}
		else if (arg == "--no-progressive-res")
		{
			opts.progressiveRes = false;
		}
		else if (arg == "--no-ssim")
		{
			opts.ssim = false;
		}
		else if (arg == "--no-wave-ops")
		{
			opts.noWaveOps = true;
		}
		else if (arg == "--timings")
		{
			opts.timings = true;
		}
		else
		{
			err = std::format("unknown option: {}", arg);
			return false;
		}
	}
	return true;
}

double ElapsedMs(std::chrono::steady_clock::time_point start)
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}        // namespace

int main(int argc, char *argv[])
{
	msplat::test::disable_failure_dialogs();

	CliOptions  opts;
	std::string parseErr;
	if (!ParseArgs(argc, argv, opts, parseErr))
	{
		std::cerr << "Error: " << parseErr << "\n";
		PrintUsage();
		return 1;
	}
	if (opts.help)
	{
		PrintUsage();
		return 0;
	}
	if (opts.syntheticPath.empty() == opts.colmapDir.empty())
	{
		std::cerr << "Error: specify exactly one of --synthetic <ply> or --colmap <dir>\n";
		PrintUsage();
		return 1;
	}

	auto deviceRes = rojoRHI::createDevice({
#ifdef NDEBUG
	    .validation = false,
#else
	    .validation = true,
#endif
	    .framesInFlight = 3,
	    .label          = "rojo-train"});
	if (!deviceRes)
	{
		std::cerr << "createDevice failed: " << deviceRes.error().message << "\n";
		return 1;
	}
	rojoRHI::Device device = *deviceRes;

	const auto                                             tDatasetStart = std::chrono::steady_clock::now();
	rojoRHI::Result<msplat::rojo::train::SyntheticDataset> datasetRes =
	    std::unexpected(rojoRHI::Error{rojoRHI::ErrorCategory::Unsupported, "uninitialized"});

	if (!opts.syntheticPath.empty())
	{
		auto splatsRes = msplat::rojo::LoadSplats(opts.syntheticPath);
		if (!splatsRes)
		{
			std::cerr << "LoadSplats failed: " << splatsRes.error().message << "\n";
			rojoRHI::destroyDevice(device);
			return 1;
		}
		msplat::rojo::train::SyntheticDatasetConfig dsCfg{};
		dsCfg.width          = opts.width;
		dsCfg.height         = opts.height;
		dsCfg.numViews       = opts.views;
		dsCfg.initPointCount = opts.initSplats;
		dsCfg.initJitter     = opts.initJitter;
		dsCfg.seed           = opts.seed;
		dsCfg.hasOrbitTarget = opts.hasOrbitTarget;
		dsCfg.orbitTarget[0] = opts.orbitTarget[0];
		dsCfg.orbitTarget[1] = opts.orbitTarget[1];
		dsCfg.orbitTarget[2] = opts.orbitTarget[2];
		dsCfg.orbitRadius    = opts.orbitRadius;
		dsCfg.flipOrbitUp    = opts.flipUp;
		datasetRes           = msplat::rojo::train::SyntheticDataset::Create(device, **splatsRes, dsCfg);
	}
	else
	{
		msplat::engine::ColmapDataset     colmap;
		msplat::engine::ColmapLoadOptions loadOpts{};
		if (opts.sizeExplicit)
		{
			loadOpts.targetWidth  = opts.width;
			loadOpts.targetHeight = opts.height;
		}
		else
		{
			// Preserve native COLMAP aspect ratio while keeping GT buffers under the 512 MiB Vulkan floor.
			loadOpts.maxDimension       = 800u;
			loadOpts.maxTotalImageBytes = 384ull * 1024ull * 1024ull;
		}
		loadOpts.loadImages = true;
		std::string colmapErr;
		if (!msplat::engine::LoadColmapDataset(opts.colmapDir, colmap, loadOpts, &colmapErr))
		{
			std::cerr << "LoadColmapDataset failed: " << colmapErr << "\n";
			rojoRHI::destroyDevice(device);
			return 1;
		}
		datasetRes = msplat::rojo::train::SyntheticDataset::FromColmap(device, colmap);
	}

	if (!datasetRes)
	{
		std::cerr << "Dataset creation failed: " << datasetRes.error().message << "\n";
		rojoRHI::destroyDevice(device);
		return 1;
	}
	msplat::rojo::train::SyntheticDataset dataset   = std::move(*datasetRes);
	const double                          datasetMs = ElapsedMs(tDatasetStart);

	std::cout << std::format(
	    "rojo-train [{}] — {} train / {} eval views, {}x{}, init {} splats, GT {:.1f} MiB\n",
	    MSPLAT_ROJO_BACKEND, dataset.TrainViews().size(), dataset.EvalViews().size(),
	    dataset.MipWidth(0), dataset.MipHeight(0), dataset.InitData().count,
	    double(dataset.GpuMemoryBytes()) / (1024.0 * 1024.0));

	msplat::rojo::train::TrainConfig cfg{};
	cfg.maxSplats                  = std::max(opts.maxSplats, dataset.InitData().count);
	cfg.totalSteps                 = opts.steps;
	cfg.stepsPerBatch              = opts.batch;
	cfg.seed                       = opts.seed;
	cfg.forceNoWaveOps             = opts.noWaveOps;
	cfg.hyper.shDegreeMax          = opts.shDegree;
	cfg.hyper.enableDensify        = opts.densify;
	cfg.hyper.enableProgressiveRes = opts.progressiveRes;
	cfg.hyper.enableSsim           = opts.ssim;
	cfg.hyper.lambdaSsim           = opts.ssim ? 0.2f : 0.0f;
	cfg.hyper.lambdaL1             = opts.ssim ? 0.8f : 1.0f;
	if (opts.lambdaL2 >= 0.0f)
	{
		cfg.hyper.lambdaL2 = opts.lambdaL2;
	}
	if (opts.gradThresh > 0.0f)
	{
		cfg.hyper.densifyGradThresh = opts.gradThresh;
	}
	if (opts.compactBox > 0.0f)
	{
		cfg.hyper.compactBoxMult = opts.compactBox;
	}
	if (opts.lateEntropyReg >= 0.0f)
	{
		cfg.hyper.lateOpacityRegWeight = opts.lateEntropyReg;
	}
	if (opts.flatReg >= 0.0f)
	{
		cfg.hyper.flatScaleRegWeight = opts.flatReg;
	}
	cfg.hyper.enableMortonReorder = opts.morton ? 1u : 0u;

	const auto tCreateStart = std::chrono::steady_clock::now();
	auto       trainerRes   = msplat::rojo::train::Trainer::Create(device, cfg, dataset.InitData(), dataset.AsDatasetView());
	if (!trainerRes)
	{
		std::cerr << "Trainer::Create failed: " << trainerRes.error().message << "\n";
		dataset.Destroy(device);
		rojoRHI::destroyDevice(device);
		return 1;
	}
	msplat::rojo::train::Trainer trainer  = std::move(*trainerRes);
	const double                 createMs = ElapsedMs(tCreateStart);

	if (opts.timings)
	{
		std::cout << std::format("  setup: dataset={:.1f} ms, trainer={:.1f} ms, pool={:.1f} MiB\n",
		                         datasetMs, createMs, double(trainer.GpuMemoryBytes()) / (1024.0 * 1024.0));
	}

	if (opts.evalEvery > 0 && !dataset.EvalViews().empty())
	{
		if (auto eval0 = trainer.Evaluate(device, 0))
		{
			std::cout << std::format("  step {:5d}/{:5d} | splats {:7d} | init eval ({} views): PSNR {:.2f} dB, L1 {:.5f}, SSIM-loss {:.5f}\n",
			                         0u, opts.steps, trainer.ActiveSplats(), eval0->viewCount,
			                         eval0->meanPsnr, eval0->meanL1Loss, eval0->meanSsimLoss);
		}
	}

	const auto tTrainStart = std::chrono::steady_clock::now();
	uint32_t   peakSplats  = trainer.ActiveSplats();
	uint32_t   remaining   = opts.steps;
	while (remaining > 0)
	{
		const uint32_t chunk = (opts.evalEvery > 0) ? std::min(remaining, opts.evalEvery) : remaining;
		auto           res   = trainer.RunSteps(device, chunk);
		if (!res)
		{
			std::cerr << "RunSteps failed: " << res.error().message << "\n";
			trainer.Destroy(device);
			dataset.Destroy(device);
			rojoRHI::destroyDevice(device);
			return 1;
		}
		remaining -= chunk;
		peakSplats = std::max(peakSplats, res->activeSplats);

		std::cout << std::format(
		    "  step {:5d}/{:5d} | splats {:7d} (peak {:7d}) | sh {} | mip {} | loss {:.5f} | psnr {:5.2f} dB | {:.2f} ms/step\n",
		    res->step, opts.steps, res->activeSplats, peakSplats, res->activeShDegree, res->mipLevel,
		    res->loss.totalLoss, res->loss.psnr, res->msPerStep);

		if (opts.evalEvery > 0 && !dataset.EvalViews().empty())
		{
			auto evalRes = trainer.Evaluate(device, 0);
			if (evalRes)
			{
				std::cout << std::format("    eval ({} views): PSNR {:.2f} dB, L1 {:.5f}, SSIM-loss {:.5f}\n",
				                         evalRes->viewCount, evalRes->meanPsnr, evalRes->meanL1Loss, evalRes->meanSsimLoss);
			}
		}
	}
	const double trainMs = ElapsedMs(tTrainStart);

	if (opts.timings)
	{
		if (opts.steps > 0)
		{
			std::cout << std::format("  train total: {:.1f} ms ({:.2f} ms/step avg)\n",
			                         trainMs, trainMs / static_cast<double>(opts.steps));
		}
		auto profRes = trainer.ProfileOneStep(device, 0);
		if (profRes)
		{
			const msplat::rojo::train::TrainPerPassTimings &t     = *profRes;
			const double                                    denom = t.totalMs > 0.0 ? t.totalMs : 1.0;
			const auto                                      row   = [denom](const char *label, double ms) {
				std::cout << std::format("    {:<22} {:8.3f} ms ({:5.1f}%)\n", label, ms, (ms / denom) * 100.0);
			};
			std::cout << std::format("  per-pass profile (view 0, {}):\n",
			                         t.usingWallClock ? "wall-clock" : "GPU scopes");
			row("Preprocess", t.preprocessMs);
			row("Sort", t.sortMs);
			row("TileRanges+Schedule", t.tileRangesMs);
			row("ForwardTile", t.forwardMs);
			row("Loss", t.lossMs);
			row("BackwardTile", t.backwardTileMs);
			row("BackwardStep+Adam", t.backwardStepMs);
			std::cout << std::format("    {:<22} {:8.3f} ms (100.0%)\n", "Total", t.totalMs);
			std::cout << std::format("    ActivePairs: {} | ActiveTiles: {}\n", t.activePairs, t.activeTiles);
		}
		else
		{
			std::cout << std::format("  per-pass profile unavailable: {}\n", profRes.error().message);
		}
	}

	if (!opts.evalDir.empty() && !dataset.EvalViews().empty())
	{
		std::error_code ec;
		std::filesystem::create_directories(opts.evalDir, ec);
		for (size_t i = 0; i < dataset.EvalViews().size(); ++i)
		{
			const auto &view  = dataset.EvalViews()[i];
			const auto  gtRes = dataset.ReadbackGtView(device, view.imageIndex, 0);
			const auto  rdRes = trainer.RenderViewRgba8(device, view.camera, opts.shDegree);
			if (gtRes && rdRes)
			{
				std::string err;
				msplat::engine::WritePpmRgba8(opts.evalDir / std::format("gt_{:02d}.ppm", i),
				                              dataset.MipWidth(0), dataset.MipHeight(0), gtRes->data(), &err);
				msplat::engine::WritePpmRgba8(opts.evalDir / std::format("render_{:02d}.ppm", i),
				                              view.camera.width, view.camera.height, rdRes->data(), &err);
			}
		}
		std::cout << std::format("  wrote {} holdout GT/render PPM pairs to {}\n",
		                         dataset.EvalViews().size(), opts.evalDir.string());
	}

	if (!opts.exportPath.empty())
	{
		const auto tExportStart = std::chrono::steady_clock::now();
		auto       initRes      = trainer.ExtractSplats(device);
		if (!initRes)
		{
			std::cerr << "ExtractSplats failed: " << initRes.error().message << "\n";
			trainer.Destroy(device);
			dataset.Destroy(device);
			rojoRHI::destroyDevice(device);
			return 1;
		}
		const msplat::engine::SplatSoA soa = msplat::rojo::train::TrainInitDataToSplatSoA(*initRes, opts.shDegree);
		std::string                    writeErr;
		if (!msplat::engine::SaveSplatPly(opts.exportPath, soa, true, &writeErr))
		{
			std::cerr << "SaveSplatPly failed: " << writeErr << "\n";
			trainer.Destroy(device);
			dataset.Destroy(device);
			rojoRHI::destroyDevice(device);
			return 1;
		}
		std::cout << std::format("  exported {} splats to {} ({:.1f} ms)\n",
		                         soa.numSplats, opts.exportPath.string(), ElapsedMs(tExportStart));
	}

	trainer.Destroy(device);
	dataset.Destroy(device);
	rojoRHI::destroyDevice(device);
	return 0;
}
