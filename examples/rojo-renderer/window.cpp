#include "window.h"
#include "check.h"
#include "frame.h"
#include "native_surface.h"
#include "view.h"

#include <GLFW/glfw3.h>
#include <array>
#include <iostream>
#include <optional>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The camera's time step when a run has a set number of frames, so that it does not depend on their speed
constexpr float kFixedTimeStep = 1.0f / 60.0f;

// What the callbacks act on, as the window's user pointer
struct Input
{
	app::Camera &camera;
	Ui          *ui = nullptr;
};

Input &InputOf(GLFWwindow *window)
{
	return *static_cast<Input *>(glfwGetWindowUserPointer(window));
}

// Events reach the camera only through these callbacks, and held keys only through Camera::Update. Dear ImGui's
// GLFW backend calls them before it takes an event itself.
void OnKey(GLFWwindow *window, int key, int, int action, int)
{
	Ui &ui = *InputOf(window).ui;
	if (action != GLFW_PRESS || ui.WantsKeyboard())
	{
		return;
	}
	if (key == GLFW_KEY_ESCAPE)
	{
		glfwSetWindowShouldClose(window, GLFW_TRUE);
	}
	else if (key == GLFW_KEY_H)
	{
		ui.Toggle();
	}
}

void OnMouseButton(GLFWwindow *window, int button, int action, int mods)
{
	const Input &input = InputOf(window);
	ForwardMouseButton(input.camera, button, action, mods, input.ui->WantsMouse());
}

// Every move reaches the camera, which turns only during a drag that began outside the panel
void OnMouseMove(GLFWwindow *window, double x, double y)
{
	InputOf(window).camera.OnMouseMove(x, y);
}

Extent2D FramebufferSize(GLFWwindow *window)
{
	int width = 0, height = 0;
	glfwGetFramebufferSize(window, &width, &height);
	return {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
}

// Draws into the swapchain's image and presents it. Returns false when no image was available.
bool PresentFrame(Device &device, Swapchain &swapchain, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera, Ui &ui, Extent2D extent,
                  const SplatSettings &settings, FrameTimings &timings, double seconds)
{
	device.beginFrame();
	timings.Collect(device, seconds);
	const Texture image    = swapchain.acquire();
	const bool    acquired = image.bits != 0;
	if (acquired)
	{
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		RecordSplats(device, list, renderer, scene, camera, image, extent, settings);
		timings.Recorded(renderer.CpuTimes());
		ui.Record(list, image, extent);

		const std::array toPresent{TextureBarrier{.texture = image, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::Present}};
		list.barrier({}, {}, toPresent);
		list.end();

		Queue graphics = device.queue(QueueType::Graphics);
		graphics.submit(std::array{list});
		graphics.present(swapchain);
		renderer.JoinCompute(device);
	}
	else
	{
		renderer.DropLastResult();
	}
	device.endFrame();
	return acquired;
}

}        // namespace

Window::Window(Extent2D size)
{
	if (!glfwInit())
	{
		throw std::runtime_error("Failed to initialize GLFW");
	}
	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
	glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
	m_handle = glfwCreateWindow(static_cast<int>(size.width), static_cast<int>(size.height), "", nullptr, nullptr);
	if (!m_handle)
	{
		glfwTerminate();
		throw std::runtime_error("Failed to create a window");
	}
}

Window::~Window()
{
	glfwDestroyWindow(m_handle);
	glfwTerminate();
}

void Window::Show(const std::string &title)
{
	glfwSetWindowTitle(m_handle, title.c_str());
	glfwShowWindow(m_handle);
}

Result<void> RunWindow(Device &device, const Window &window, SceneModels &models, const Options &options, const UiInfo &info)
{
	GLFWwindow *handle    = window.Handle();
	Swapchain   swapchain = Check(device.createSwapchain({.nativeSurface = GetNativeSurface(handle), .format = kColorFormat, .label = "main"}), "createSwapchain");
	// Empty, so that the first frame gives the swapchain the window's size. What it takes at creation is the
	// surface's own, which on the null backend is always 1280x720.
	Extent2D extent{};

	app::Camera camera = MakeCamera(options);
	// Set before the Ui, so that ImGui's callbacks call them. No event arrives before the first poll.
	Input input{.camera = camera};
	glfwSetWindowUserPointer(handle, &input);
	glfwSetKeyCallback(handle, OnKey);
	glfwSetMouseButtonCallback(handle, OnMouseButton);
	glfwSetCursorPosCallback(handle, OnMouseMove);
	std::optional<Ui> ui(std::in_place, device, handle, info, !options.noUi);
	input.ui = &*ui;

	SplatSettings settings  = options.splats;        // As the panel has them
	uint32_t      presented = 0;
	double        lastTime  = glfwGetTime();
	Result<void>  resized;
	FrameTimings  timings(options.timings);
	while (!glfwWindowShouldClose(handle) && (options.frames == 0 || presented < options.frames))
	{
		glfwPollEvents();
		const Extent2D current = FramebufferSize(handle);
		// A minimised window has no size on Windows, but keeps it on macOS
		if (current.width == 0 || current.height == 0 || glfwGetWindowAttrib(handle, GLFW_ICONIFIED))
		{
			glfwWaitEvents();        // minimised
			lastTime = glfwGetTime();
			continue;
		}
		if (current.width != extent.width || current.height != extent.height)
		{
			swapchain.resize(current);
			extent = current;
			SetAspect(camera, extent);
		}

		const double time = glfwGetTime();
		if (options.orbit)
		{
			PlaceOrbitCamera(camera, options, presented);
		}
		else if (!ui->WantsKeyboard())
		{
			camera.Update(options.frames > 0 ? kFixedTimeStep : TimeStep(time, lastTime), handle);
		}
		const double seconds = time - lastTime;
		lastTime             = time;

		// --orbit places the camera every frame, so there is nothing to reset then
		ui->SetTimings(timings.Shown());
		if (ui->NewFrame(camera, extent, !options.orbit, settings, &models))
		{
			camera = MakeCamera(options);
			SetAspect(camera, extent);
		}
		// A scene that Apply replaces comes with a renderer that is resized already
		if (!models.Apply(device, extent, settings))
		{
			resized = models.Renderer().Resize(device, extent, settings, &models.Scene().Positions());
			if (!resized)
			{
				break;
			}
		}
		presented += PresentFrame(device, swapchain, models.Renderer(), models.Scene(), camera, *ui, extent, settings, timings, seconds) ? 1 : 0;
	}
	std::cout << "Presented " << presented << " frames at " << extent.width << "x" << extent.height << std::endl;
	if (options.timings)
	{
		std::cout << timings.Finish(device) << std::flush;
	}

	ui.reset();        // Before the device and the window go
	// The callbacks must not outlive the camera
	glfwSetKeyCallback(handle, nullptr);
	glfwSetMouseButtonCallback(handle, nullptr);
	glfwSetCursorPosCallback(handle, nullptr);
	device.destroy(swapchain);
	return resized;
}

}        // namespace msplat::rojo::renderer
