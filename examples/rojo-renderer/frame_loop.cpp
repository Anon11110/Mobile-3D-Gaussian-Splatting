#include "frame_loop.h"
#include "frame.h"
#include "view.h"
#include <array>
#include <iostream>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The camera's time step when a run has a set number of frames, so that it does not depend on their speed
constexpr float kFixedTimeStep = 1.0f / 60.0f;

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

Result<Swapchain> CreateSwapchain(Device &device, void *nativeSurface)
{
	const std::expected<void, std::string> checked = CheckSwapchainFormat(device.capabilities().sdrSwapchainFormat);
	if (!checked)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "createSwapchain: " + checked.error()});
	}
	Result<Swapchain> created = device.createSwapchain({.nativeSurface = nativeSurface, .format = kColorFormat, .label = "main", .latencyBound = LatencyBound::Images});
	if (!created)
	{
		return std::unexpected(Error{created.error().category, "createSwapchain: " + created.error().message});
	}
	return created;
}

FrameLoop::FrameLoop(Device &device, SceneModels &models, const Options &options, Ui &ui, app::Camera &camera) :
    m_device(device), m_models(models), m_options(options), m_ui(ui), m_camera(camera), m_settings(options.splats), m_timings(options.timings)
{
}

void FrameLoop::Restart(double now)
{
	m_last = now;
}

float FrameLoop::TimeStep(double now) const
{
	return m_options.frames > 0 ? kFixedTimeStep : renderer::TimeStep(now, m_last);
}

bool FrameLoop::Finished() const
{
	return m_options.frames != 0 && m_presented >= m_options.frames;
}

void FrameLoop::Begin(Extent2D extent, double now)
{
	if (m_options.orbit)
	{
		PlaceOrbitCamera(m_camera, m_options, m_presented);
	}
	m_seconds = now - m_last;
	m_last    = now;

	// --orbit places the camera every frame, so there is nothing to reset then
	m_ui.SetTimings(m_timings.Shown());
	m_ui.SetFrameSeconds(m_seconds);
	if (m_ui.NewFrame(m_camera, extent, !m_options.orbit, m_settings, &m_models))
	{
		m_camera = MakeCamera(m_options);
		SetAspect(m_camera, extent);
	}
}

bool FrameLoop::Draw(Swapchain &swapchain, Extent2D extent)
{
	// A scene that Apply replaces comes with a renderer that is resized already
	if (!m_models.Apply(m_device, extent, m_settings))
	{
		m_resized = m_models.Renderer().Resize(m_device, extent, m_settings, &m_models.Scene().Positions());
		if (!m_resized)
		{
			return false;
		}
	}
	m_presented += PresentFrame(m_device, swapchain, m_models.Renderer(), m_models.Scene(), m_camera, m_ui, extent, m_settings, m_timings, m_seconds) ? 1 : 0;
	return true;
}

void FrameLoop::Report(Extent2D extent)
{
	std::cout << "Presented " << m_presented << " frames at " << extent.width << "x" << extent.height << std::endl;
	if (m_options.timings)
	{
		std::cout << m_timings.Finish(m_device)
		          << FormatProcessMemory(profiling::GetProcessMemoryStats())
		          << FormatGpuMemory(m_models.Scene().GpuMemoryBytes(), m_models.Renderer().GpuMemoryUsage()) << std::flush;
	}
}

}        // namespace msplat::rojo::renderer
