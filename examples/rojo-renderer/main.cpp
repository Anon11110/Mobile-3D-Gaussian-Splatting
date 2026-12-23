#include "native_surface.h"

#include <GLFW/glfw3.h>
#include <array>
#include <cstdlib>
#include <iostream>
#include <rojoRHI/RHI.h>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace rojoRHI;

namespace
{

#ifdef NDEBUG
constexpr bool kValidation = false;
#else
constexpr bool kValidation = true;
#endif

template <class T>
T Check(Result<T> result, const char *what)
{
	if (!result)
	{
		throw std::runtime_error(std::string(what) + " failed: " + result.error().message);
	}
	return *result;
}

void LogMessage(MessageSeverity severity, std::string_view message, void *)
{
	const char *level = severity == MessageSeverity::Error ? "error" : severity == MessageSeverity::Warning ? "warning" :
	                                                                                                          "info";
	std::cerr << "[RojoRHI " << level << "] " << message << std::endl;
}

Extent2D FramebufferSize(GLFWwindow *window)
{
	int width = 0, height = 0;
	glfwGetFramebufferSize(window, &width, &height);
	return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

// Clears the swapchain image. Returns false when no image was available.
bool RenderFrame(Device &device, Swapchain &swapchain, Extent2D extent)
{
	device.beginFrame();
	const Texture image    = swapchain.acquire();
	const bool    acquired = image.bits != 0;
	if (acquired)
	{
		CommandList      list = device.acquireCommandList(QueueType::Graphics, "frame");
		const std::array toTarget{TextureBarrier{.texture = image, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
		list.barrier({}, {}, toTarget);

		const std::array colors{ColorAttachment{.texture = image, .load = LoadOp::Clear, .clear = {0.1f, 0.2f, 0.4f, 1.0f}}};
		list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "clear"});
		list.endRenderPass();

		const std::array toPresent{TextureBarrier{.texture = image, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::Present}};
		list.barrier({}, {}, toPresent);
		list.end();

		Queue graphics = device.queue(QueueType::Graphics);
		graphics.submit(std::array{list});
		graphics.present(swapchain);
	}
	device.endFrame();
	return acquired;
}

void Run(GLFWwindow *window, uint32_t maxFrames)
{
	Device device = Check(createDevice({.validation = kValidation, .framesInFlight = 2, .label = "rojo-renderer"}), "createDevice");
	std::cout << "RojoRHI device: " << device.capabilities().adapterName << " (" << device.capabilities().floorName << ")" << std::endl;

	Extent2D  extent    = FramebufferSize(window);
	Swapchain swapchain = Check(device.createSwapchain({.nativeSurface = GetNativeSurface(window), .label = "main"}), "createSwapchain");

	uint32_t presented = 0;
	while (!glfwWindowShouldClose(window) && (maxFrames == 0 || presented < maxFrames))
	{
		glfwPollEvents();
		const Extent2D current = FramebufferSize(window);
		if (current.width == 0 || current.height == 0)
		{
			glfwWaitEvents();        // minimised
			continue;
		}
		if (current.width != extent.width || current.height != extent.height)
		{
			swapchain.resize(current);
			extent = current;
		}
		presented += RenderFrame(device, swapchain, extent) ? 1 : 0;
	}
	std::cout << "Presented " << presented << " frames at " << extent.width << "x" << extent.height << std::endl;

	device.destroy(swapchain);
	destroyDevice(device);
}

}        // namespace

// Usage: rojo-renderer [--frames N]   Exits after N presented frames; runs until closed by default.
int main(int argc, char **argv)
{
#ifdef _WIN32
	// A Debug build shows a dialog on abort(), which would block an unattended run
	_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
	_set_error_mode(_OUT_TO_STDERR);
#endif

	const uint32_t maxFrames = argc == 3 && std::string_view(argv[1]) == "--frames" ? static_cast<uint32_t>(std::atoi(argv[2])) : 0;

	setMessageCallback(LogMessage, nullptr);
	if (!glfwInit())
	{
		std::cerr << "Failed to initialize GLFW" << std::endl;
		return 1;
	}
	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
	GLFWwindow *window = glfwCreateWindow(1280, 720, "3DGS Renderer (RojoRHI)", nullptr, nullptr);

	int status = 1;
	if (window)
	{
		try
		{
			Run(window, maxFrames);
			status = 0;
		}
		catch (const std::exception &e)
		{
			std::cerr << e.what() << std::endl;
		}
		glfwDestroyWindow(window);
	}
	glfwTerminate();
	return status;
}
