#pragma once

#include "models.h"
#include "options.h"
#include "ui.h"
#include <rojoRHI/RHI.h>
#include <string>

struct GLFWwindow;

namespace msplat::rojo::renderer
{

// A GLFW window without a client API, hidden until Show, and GLFW itself while it exists. Throws on failure.
// On Android it stands for the window of the app's activity, which the system makes and sizes: `size` and Show do
// nothing, and the constructor throws in the command-line program, which has no activity.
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
// panel, and Escape closes. On Android one finger turns the camera, two fingers pinch it forward and back or
// slide it, the panel starts collapsed, and Back or Escape ends the run, which goes on through a pause, a
// resume and a rotation. The panel loads and removes models. Returns the error of CreateSwapchain or of
// SplatRenderer::Resize, with no device frame open and the swapchain, the panel and the callbacks gone, so that the
// caller can destroy the rest before the window. Throws on other failures.
rojoRHI::Result<void> RunWindow(rojoRHI::Device &device, const Window &window, SceneModels &models, const Options &options, const UiInfo &info);

}        // namespace msplat::rojo::renderer
