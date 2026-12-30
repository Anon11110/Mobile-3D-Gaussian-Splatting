#include "frame_loop.h"
#include "view.h"
#include <array>
#include <iostream>
#include <msplat/core/profiling/gpu_telemetry.h>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The camera's time step when a run has a set number of frames, so that it does not depend on their speed
constexpr float kFixedTimeStep = 1.0f / 60.0f;

void ApplyTuning(SplatSettings &settings, const MobilePpwTuning &tuning)
{
	settings.foveationEnabled   = tuning.foveationEnabled;
	settings.foveaInnerRadius   = tuning.foveaInnerRadius;
	settings.foveaOuterRadius   = tuning.foveaOuterRadius;
	settings.shLodPixels        = tuning.shLodPixels;
	settings.ellipseTightness   = tuning.ellipseTightness;
	settings.transmittanceStop  = tuning.transmittanceStop;
	settings.alphaCullThreshold = tuning.alphaCullThreshold;
}

// Draws into the swapchain's image and presents it. Returns false when no image was available.
bool PresentFrame(Device &device, Swapchain &swapchain, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera, Ui &ui, Extent2D extent,
                  const SplatSettings &settings, FrameTimings &timings, double seconds,
                  DepthOccluder *occluder, DepthComposite *depthComposite, float elapsedSeconds)
{
	device.beginFrame();
	timings.Collect(device, seconds);
	const Texture image    = swapchain.acquire();
	const bool    acquired = image.bits != 0;
	if (acquired)
	{
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		RecordSplats(device, list, renderer, scene, camera, image, extent, settings, &ui, occluder, depthComposite, elapsedSeconds);
		timings.Recorded(renderer.CpuTimes());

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
	m_governor.Reset(m_settings.ppwPreset, m_settings.targetFrameMs);
}

FrameLoop::~FrameLoop()
{
	if (m_occluderCreated)
	{
		m_depthComposite.Destroy(m_device);
		m_occluder.Destroy(m_device);
		m_occluderCreated = false;
	}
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
	if (m_presented > 0 && m_seconds > 0.0)
	{
		m_elapsedSeconds += static_cast<float>(m_seconds);
	}

	const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
	m_ppwMetrics                                  = EstimateMobilePpwMetrics(m_models.Renderer().LatestComputeStats(), extent, m_models.Scene().Count(),
	                                                                         m_timings.LastGpuMs(), true, m_settings.demoOccluder, telemetry);
	m_ui.SetPpwMetrics(m_ppwMetrics);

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
	SplatSettings effective = m_settings;
	if (m_settings.ppwPreset == MobilePpwPreset::AutoBudget)
	{
		const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
		ApplyTuning(effective, m_governor.Update(m_settings.ppwPreset, m_settings.targetFrameMs, m_timings.LastGpuMs(), telemetry.thermalState));
	}
	else if (m_settings.ppwPreset != MobilePpwPreset::Custom)
	{
		ApplyTuning(effective, TuningForPreset(m_settings.ppwPreset));
	}

	// Lazily initialize DepthOccluder + DepthComposite only when the AR occluder demo is enabled.
	if (effective.demoOccluder)
	{
		if (!m_occluderCreated)
		{
			Result<DepthOccluder> occluder = DepthOccluder::Create(m_device, kColorFormat);
			if (!occluder)
			{
				m_resized = std::unexpected(occluder.error());
				return false;
			}
			Result<DepthComposite> composite = DepthComposite::Create(m_device, kColorFormat);
			if (!composite)
			{
				occluder->Destroy(m_device);
				m_resized = std::unexpected(composite.error());
				return false;
			}
			m_occluder        = *occluder;
			m_depthComposite  = *composite;
			m_occluderCreated = true;
		}
		m_resized = m_occluder.Resize(m_device, extent);
		if (!m_resized)
		{
			return false;
		}
	}

	// A scene that Apply replaces comes with a renderer that is resized already
	if (!m_models.Apply(m_device, extent, effective))
	{
		m_resized = m_models.Renderer().Resize(m_device, extent, effective, &m_models.Scene().Positions());
		if (!m_resized)
		{
			return false;
		}
	}
	DepthOccluder  *occluder  = effective.demoOccluder && m_occluderCreated ? &m_occluder : nullptr;
	DepthComposite *composite = effective.demoOccluder && m_occluderCreated ? &m_depthComposite : nullptr;
	m_presented += PresentFrame(m_device, swapchain, m_models.Renderer(), m_models.Scene(), m_camera, m_ui, extent, effective, m_timings, m_seconds, occluder, composite, m_elapsedSeconds) ? 1 : 0;
	return true;
}

void FrameLoop::Report(Extent2D extent)
{
	std::cout << "Presented " << m_presented << " frames at " << extent.width << "x" << extent.height << std::endl;
	if (m_options.timings)
	{
		std::cout << m_timings.Finish(m_device)
		          << FormatProcessMemory(profiling::GetProcessMemoryStats())
		          << FormatGpuMemory(m_models.Scene().GpuMemoryBytes(), m_models.Renderer().GpuMemoryUsage());
		const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
		const MobilePpwMetrics              metrics   = EstimateMobilePpwMetrics(m_models.Renderer().LatestComputeStats(), extent, m_models.Scene().Count(),
		                                                                         m_timings.MedianTotalGpuMs(), true, m_settings.demoOccluder, telemetry);
		std::cout << FormatMobilePpw(metrics) << std::flush;
	}
}

}        // namespace msplat::rojo::renderer
