#include "backend_name.h"
#include "capture.h"
#include "check.h"
#include "debug_failures.h"
#include "frame.h"
#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "window.h"

#include <cstdlib>
#include <format>
#include <iostream>
#include <memory>
#include <msplat/engine/splat/splat_soa.h>
#include <optional>
#include <rojoRHI/RHI.h>
#include <string>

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

void Run(const Options &options, const msplat::engine::SplatSoA &splats)
{
	// Before the device: on WARP, glfwCreateWindow aborts inside Windows when a device already exists. It stays
	// hidden until its title is known, and it outlives the device, whose swapchain presents to it.
	std::optional<Window> window;
	if (options.capture.empty())
	{
		window.emplace(options.size);
	}
	Device device = Check(createDevice({.validation = kValidation, .scopeTimings = window.has_value() || options.timings, .framesInFlight = 2, .label = "rojo-renderer"}), "createDevice");

	const std::string_view backend = BackendName(MSPLAT_ROJO_BACKEND);
	const std::string_view adapter = device.capabilities().adapterName;
	std::cout << "RojoRHI device: " << adapter << ", backend " << backend << " (" << device.capabilities().floorName << ")" << std::endl;

	SplatScene    scene    = Check(SplatScene::Create(device, splats), "Loading the scene");
	SplatRenderer renderer = Check(SplatRenderer::Create(device, scene.Count(), kColorFormat), "Creating the splat passes");

	const UiInfo info{.backend = std::string(backend), .adapter = std::string(adapter), .splatCount = scene.Count(), .shDegree = scene.ShDegree()};

	Result<void> drawn;
	if (window)
	{
		window->Show(std::format("3DGS Renderer (RojoRHI, {}, {})", backend, adapter));
		drawn = RunWindow(device, *window, renderer, scene, options, info);
	}
	else
	{
		drawn = RunCapture(device, renderer, scene, options, info);
	}

	renderer.Destroy(device);
	scene.Destroy(device);
	destroyDevice(device);
	// Thrown only now, so that the device is gone before the window
	Check(drawn, "Resizing the splat passes");
}

}        // namespace

int main(int argc, char **argv)
{
	rhi::test::disable_failure_dialogs();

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
		const Result<std::shared_ptr<msplat::engine::SplatSoA>> splats = LoadSplats(options->scene);
		if (!splats)
		{
			std::cerr << splats.error().message << std::endl
			          << "The default scene, " << Options{}.scene.generic_string() << ", is downloaded with: python3 scripts/download_assets.py flowers_1" << std::endl;
			return 1;
		}
		Run(*options, **splats);
		return 0;
	}
	catch (const std::exception &e)
	{
		std::cerr << e.what() << std::endl;
		return 1;
	}
}
