#pragma once

#include "mobile_ppw.h"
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
	bool        waveOps    = true;        // Whether the device has the wave operations the GPU sorts may use
};

// The factor that sizes and fonts grow by on a touch screen of `density` dpi, as AConfiguration_getDensity gives
// it: the density over 240, at least 1. The values that stand for "any" and "none", and 0, are taken as unknown.
float DensityScale(uint32_t density);

// Dear ImGui and the renderer's panel, drawn over the splats. ImGui's state is one per process, so there is at
// most one Ui at a time, and it is destroyed before the device.
class Ui
{
  public:
	// With a window, ImGui takes its input from it, after calling the callbacks already set on it. Without one, as
	// for a capture, there is no input, one ImGui unit is one pixel and frame times are not shown. Throws on failure.
	// A `touchScale` above 0 makes the Ui that of a touch screen, which has no window of GLFW's but gives it input:
	// frame times are shown, the panel starts collapsed and cannot be closed, and its fonts and sizes grow by
	// `touchScale`, by Dear ImGui's FontScaleDpi and ScaleAllSizes. The caller feeds input to Dear ImGui, and the
	// frame's time to SetFrameSeconds.
	Ui(rojoRHI::Device &device, GLFWwindow *window, UiInfo info, bool visible, float touchScale = 0.0f);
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

	// Latest measured Mobile PPW & DRAM/energy/thermal snapshot shown in the Mobile PPW panel section.
	void SetPpwMetrics(const MobilePpwMetrics &metrics)
	{
		m_ppwMetrics = metrics;
	}

	// The time since the last frame, for the next NewFrame of a touch Ui; a GLFW window's Ui gets it from GLFW's backend, and a
	// capture, which has none, keeps Dear ImGui's default.
	// A time that is not above 0 counts as 1/60 s.
	void SetFrameSeconds(double seconds)
	{
		m_seconds = seconds;
	}

	// Whether the mouse or the keyboard is the panel's, as of the last NewFrame.
	bool WantsMouse() const;
	bool WantsKeyboard() const;

	// Whether a touch at this pixel is the panel's: a window of Dear ImGui's is there as of the last NewFrame, or a
	// popup such as a list is open. Unlike WantsMouse it does not depend on the input that Dear ImGui still holds back.
	bool Covers(float x, float y) const;

	// Ends a touch Ui's press without a click, for a gesture or a window that the system took away.
	void ReleaseTouch();

	// Builds the panel for one frame into a target of `framebuffer` pixels. Call once per frame, with no device
	// frame open. The panel shows and changes `settings`, and `models` if given, whose splats it then counts in
	// place of UiInfo's. With canResetCamera the panel offers to reset the camera; returns true when that was
	// pressed.
	bool NewFrame(const app::Camera &camera, rojoRHI::Extent2D framebuffer, bool canResetCamera, SplatSettings &settings,
	              SceneModels *models = nullptr);

	// Uploads Dear ImGui buffers outside a render pass. Returns true when there are vertices to draw in RenderInPass.
	bool Prepare(rojoRHI::CommandList &list);

	// Draws the prepared ImGui draw lists inside an already-open render pass targeting the color attachment.
	void RenderInPass(rojoRHI::CommandList &list);

	// Draws what NewFrame built over `target`, in a render pass of its own. Call once after NewFrame, inside the
	// device frame and outside a render pass. The target is in Layout::ColorAttachment, last written by colour
	// attachment writes, and is left that way.
	void Record(rojoRHI::CommandList &list, rojoRHI::Texture target, rojoRHI::Extent2D extent);

  private:
	UiInfo                m_info;
	std::vector<TimeLine> m_timings;
	MobilePpwMetrics      m_ppwMetrics{};
	bool                  m_measured = false;        // Frame times are real: a GLFW window, or a touch screen
	bool                  m_glfw     = false;        // ImGui takes its input from a GLFW window
	bool                  m_touch    = false;
	float                 m_scale    = 1.0f;        // Of fonts and sizes
	double                m_seconds  = 0.0;
	rojoRHI::Extent2D     m_panelDisplay;        // The display's size when the panel was last built
	bool                  m_visible = true;
};

}        // namespace msplat::rojo::renderer
