#pragma once

#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "ui.h"
#include <rojoRHI/RHI.h>
#include <string>

struct GLFWwindow;

namespace msplat::rojo::renderer
{

// A GLFW window without a client API, hidden until Show, and GLFW itself while it exists. Throws on failure.
class Window
{
  public:
	explicit Window(rojoRHI::Extent2D size);
	~Window();
	Window(const Window &)            = delete;
	Window &operator=(const Window &) = delete;

	void Show(const std::string &title);

	GLFWwindow *Handle() const
	{
		return m_handle;
	}

  private:
	GLFWwindow *m_handle = nullptr;
};

// Presents the splats and the panel until the window is closed, or until options.frames frames are presented if
// that is not 0. WASD and QE move the camera, dragging with the right button turns it, H shows or hides the
// panel, and Escape closes. Returns the error of SplatRenderer::Resize, with no device frame open and the
// swapchain, the panel and the callbacks gone, so that the caller can destroy the rest before the window.
// Throws on other failures.
rojoRHI::Result<void> RunWindow(rojoRHI::Device &device, const Window &window, SplatRenderer &renderer, const SplatScene &scene, const Options &options, const UiInfo &info);

}        // namespace msplat::rojo::renderer
