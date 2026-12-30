#include "backend_name.h"
#include "capture.h"
#include "check.h"
#include "debug_failures.h"
#include "frame.h"
#include "models.h"
#include "options.h"
#include "platform.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "window.h"

#include <cstdlib>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <rojoRHI/RHI.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace rojoRHI;
using namespace msplat::rojo;
using namespace msplat::rojo::renderer;

namespace
{

#ifdef NDEBUG
constexpr bool kValidation = false;
#else
constexpr bool kValidation = true;
#endif

void LogMessage(MessageSeverity severity, std::string_view message, void *)
{
	const char *level = severity == MessageSeverity::Error ? "error" : severity == MessageSeverity::Warning ? "warning" :
	                                                                                                          "info";
	std::cerr << "[RojoRHI " << level << "] " << message << std::endl;
}

void Run(const Options &options, std::vector<Model> loaded)
{
	// Before the device: on WARP, glfwCreateWindow aborts inside Windows when a device already exists. It stays
	// hidden until its title is known, and it outlives the device, whose swapchain presents to it.
	std::optional<Window> window;
	if (options.capture.empty())
	{
		window.emplace(options.size);
	}
	// While pipelines are recorded, Metal keeps the compiled shaders out of the system's cache, and every start
	// compiles them again. Nothing here saves the recorded ones. Direct3D 12 and Vulkan use them when passes are rebuilt.
	constexpr bool kRecordPipelines = std::string_view(MSPLAT_ROJO_BACKEND) != "metal4";
	Device         device           = Check(createDevice({.validation = kValidation, .scopeTimings = window.has_value() || options.timings, .framesInFlight = 2, .label = "rojo-renderer", .pipelineCacheData = kRecordPipelines}), "createDevice");

	const std::string_view backend = BackendName(MSPLAT_ROJO_BACKEND);
	const std::string_view adapter = device.capabilities().adapterName;
	std::cout << "RojoRHI device: " << adapter << ", backend " << backend << " (" << device.capabilities().floorName << ")" << std::endl;

	const SplatSettings &s = options.splats;
	if (s.ppwPreset != MobilePpwPreset::Ultra || s.foveationEnabled || s.foveationVis ||
	    s.hdrComputeOutput || s.demoOccluder || s.shLodPixels > 0.0f || s.ellipseTightness != 1.0f)
	{
		std::cout << std::format(
		                 "Mobile PPW: preset {}{}, foveation {}, shLod {:.1f} px, tightness {:.2f}, stop {:.4f}, alphaCull {:.4f}, output {}, occluder {}",
		                 MobilePpwPresetName(s.ppwPreset),
		                 s.ppwPreset == MobilePpwPreset::AutoBudget ? std::format(" (target {:.2f} ms)", s.targetFrameMs) : "",
		                 s.foveationEnabled ? std::format("({:.2f},{:.2f}){}", s.foveaInnerRadius, s.foveaOuterRadius, s.foveationVis ? "+vis" : "") : "off",
		                 s.shLodPixels, s.ellipseTightness, s.transmittanceStop, s.alphaCullThreshold,
		                 s.hdrComputeOutput ? "HDR-RGBA16F" : "SDR-RGBA8",
		                 s.demoOccluder ? "on" : "off")
		          << std::endl;
	}

	Result<SceneModels> created = SceneModels::Create(device, std::move(loaded));
	if (!created)
	{
		// Here and below the device goes before the error is thrown: the app's process lives on after its activity
		destroyDevice(device);
	}
	SceneModels models = Check(std::move(created), "Loading the scene");

	const UiInfo info{.backend = std::string(backend), .adapter = std::string(adapter), .waveOps = device.capabilities().waveOps};

	Result<void> drawn;
	if (window)
	{
		window->Show(std::format("3DGS Renderer (RojoRHI, {}, {})", backend, adapter));
		drawn = RunWindow(device, *window, models, options, info);
	}
	else
	{
		drawn = RunCapture(device, models.Renderer(), models.Scene(), options, info, &models);
	}

	models.Destroy(device);
	destroyDevice(device);
	// Thrown only now, so that the device is gone before the window
	Check(drawn, "Rendering");
}

}        // namespace

int main(int argc, char **argv)
{
	msplat::test::disable_failure_dialogs();

	const std::expected<Options, std::string> options = ParseOptions({argv + 1, argv + argc});
	if (!options)
	{
		std::cerr << options.error() << std::endl
		          << kUsage;
		return 1;
	}
	if (options->help)
	{
		std::cout << kUsage;
		return 0;
	}

	setMessageCallback(LogMessage, nullptr);
	try
	{
		// Before the device and the window, so that a wrong path fails at once. The app has no download script and
		// no say in what is where, so it takes any model that was put in its folder.
		const std::vector<std::filesystem::path> scenes = ChooseScenes(*options, kAndroid);
		if (scenes.empty())
		{
			std::cerr << "No scene found: none of the files that the panel offers is in " << (std::filesystem::current_path() / "assets/splats").string() << std::endl;
			return 1;
		}
		std::vector<Model> models;
		for (const std::filesystem::path &scene : scenes)
		{
			Result<Model> model = LoadModel(scene);
			if (!model)
			{
				std::cerr << model.error().message << std::endl;
				if (scene == std::filesystem::path(kDefaultScene))
				{
					std::cerr << "The default scene, " << kDefaultScene << ", is downloaded with: python3 scripts/download_assets.py flowers_1" << std::endl;
				}
				return 1;
			}
			models.push_back(*std::move(model));
		}
		Run(*options, std::move(models));
		return 0;
	}
	catch (const std::exception &e)
	{
		std::cerr << e.what() << std::endl;
		return 1;
	}
}
