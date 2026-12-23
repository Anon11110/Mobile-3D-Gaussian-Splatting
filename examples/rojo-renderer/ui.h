#pragma once

#include "splat_renderer.h"
#include "timings.h"
#include <cstdint>
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>
#include <string>

struct GLFWwindow;

namespace msplat::rojo::renderer
{

class SceneModels;

// What the panel says about a run.
struct UiInfo
{
	std::string backend;
	std::string adapter;
	uint32_t    splatCount = 0;
	uint32_t    shDegree   = 0;
};

// Dear ImGui and the renderer's panel, drawn over the splats. ImGui's state is one per process, so there is at
// most one Ui at a time, and it is destroyed before the device.
class Ui
{
  public:
	// With a window, ImGui takes its input from it, after calling the callbacks already set on it. Without one, as
	// for a capture, there is no input, one ImGui unit is one pixel and frame times are not shown. Throws on failure.
	Ui(rojoRHI::Device &device, GLFWwindow *window, UiInfo info, bool visible);
	~Ui();
	Ui(const Ui &)            = delete;
	Ui &operator=(const Ui &) = delete;

	void Toggle()
	{
		m_visible = !m_visible;
	}

	// The lines the Performance section shows under the frame times, from the next NewFrame on.
	void SetTimings(std::vector<TimeLine> timings)
	{
		m_timings = std::move(timings);
	}

	// Whether the mouse or the keyboard is the panel's, as of the last NewFrame.
	bool WantsMouse() const;
	bool WantsKeyboard() const;

	// Builds the panel for one frame into a target of `framebuffer` pixels. Call once per frame, with no device
	// frame open. The panel shows and changes `settings`, and `models` if given, whose splats it then counts in
	// place of UiInfo's. With canResetCamera the panel offers to reset the camera; returns true when that was
	// pressed.
	bool NewFrame(const app::Camera &camera, rojoRHI::Extent2D framebuffer, bool canResetCamera, SplatSettings &settings,
	              SceneModels *models = nullptr);

	// Draws what NewFrame built over `target`, in a render pass of its own. Call once after NewFrame, inside the
	// device frame and outside a render pass. The target is in Layout::ColorAttachment, last written by colour
	// attachment writes, and is left that way.
	void Record(rojoRHI::CommandList &list, rojoRHI::Texture target, rojoRHI::Extent2D extent);

  private:
	UiInfo                m_info;
	std::vector<TimeLine> m_timings;
	bool                  m_window  = false;
	bool                  m_visible = true;
};

}        // namespace msplat::rojo::renderer
