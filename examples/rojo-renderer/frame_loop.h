#pragma once

#include "depth_occluder.h"
#include "frame.h"
#include "mobile_ppw.h"
#include "models.h"
#include "options.h"
#include "timings.h"
#include "ui.h"
#include <cstdint>
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::renderer
{

// A swapchain for the window whose surface is `nativeSurface`, of kColorFormat. Returns an error, which names
// createSwapchain, if the device's surfaces take another format (CheckSwapchainFormat), or if the swapchain cannot
// be made, as on a device without present waits.
rojoRHI::Result<rojoRHI::Swapchain> CreateSwapchain(rojoRHI::Device &device, void *nativeSurface);

// What a window run does each frame, whatever the window: the clock, the orbit camera, the panel, the models, the
// renderer's size and the present. The window loops handle their own events and sizes, and move the camera by
// them, around Begin and Draw. The camera, the panel, the models and the device outlive the FrameLoop.
class FrameLoop
{
  public:
	FrameLoop(rojoRHI::Device &device, SceneModels &models, const Options &options, Ui &ui, app::Camera &camera);
	~FrameLoop();
	FrameLoop(const FrameLoop &)            = delete;
	FrameLoop &operator=(const FrameLoop &) = delete;

	// Makes the next frame's time step start at `now`, in seconds on any clock the caller keeps, so that a
	// stretch in which nothing was drawn does not count.
	void Restart(double now);

	// The camera's time step for a frame at `now`: fixed for a run with a set number of frames, so that the
	// result does not depend on their speed, else the time since the last Begin or Restart, at most
	// kMaxTimeStep.
	float TimeStep(double now) const;

	// Whether options.frames frames were presented, if that is not 0.
	bool Finished() const;

	// Starts a frame at `now` on a target of `extent`: places the --orbit camera, builds the panel, and resets the
	// camera if the panel's button was pressed. Call once per frame, with no device frame open.
	void Begin(rojoRHI::Extent2D extent, double now);

	// Ends the frame: applies the changes that the panel asked for, sizes the renderer, and draws into the
	// swapchain's next image and presents it. If there is no image, the frame draws nothing, and the renderer
	// forgets what the frame before found. Returns false when the renderer could not be resized, with nothing
	// drawn and no device frame open; Resized has the error.
	bool Draw(rojoRHI::Swapchain &swapchain, rojoRHI::Extent2D extent);

	// The frames presented so far.
	uint32_t Presented() const
	{
		return m_presented;
	}

	// The error of the last renderer Resize, if it failed.
	const rojoRHI::Result<void> &Resized() const
	{
		return m_resized;
	}

	// Prints the number of frames presented at `extent`, and with options.timings the GPU times. Call after the
	// last Draw, with no device frame open.
	void Report(rojoRHI::Extent2D extent);

  private:
	rojoRHI::Device      &m_device;
	SceneModels          &m_models;
	const Options        &m_options;
	Ui                   &m_ui;
	app::Camera          &m_camera;
	SplatSettings         m_settings;        // As the panel has them
	FrameTimings          m_timings;
	MobilePpwGovernor     m_governor;
	MobilePpwMetrics      m_ppwMetrics{};
	DepthOccluder         m_occluder;
	DepthComposite        m_depthComposite;
	bool                  m_occluderCreated = false;
	rojoRHI::Result<void> m_resized;
	uint32_t              m_presented      = 0;
	double                m_last           = 0.0;        // The time of the last Begin or Restart
	double                m_seconds        = 0.0;        // Since the one before
	float                 m_elapsedSeconds = 0.0f;
};

}        // namespace msplat::rojo::renderer
