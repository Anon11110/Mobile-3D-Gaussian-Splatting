#include "backend_name.h"
#include "capture.h"
#include "check.h"
#include "debug_failures.h"
#include "frame.h"
#include "models.h"
#include "options.h"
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

	SceneModels models = Check(SceneModels::Create(device, std::move(loaded)), "Loading the scene");

	const UiInfo info{.backend = std::string(backend), .adapter = std::string(adapter)};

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
	Check(drawn, "Resizing the splat passes");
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
		// Before the device and the window, so that a wrong path fails at once
		std::vector<Model> models;
		for (const std::filesystem::path &scene : options->scenes)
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
