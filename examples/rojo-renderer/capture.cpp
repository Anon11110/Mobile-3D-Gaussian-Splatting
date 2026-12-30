#include "capture.h"
#include "check.h"
#include "depth_occluder.h"
#include "frame.h"
#include "mobile_ppw.h"
#include "ppm.h"
#include "timings.h"
#include "view.h"
#include <algorithm>
#include <array>
#include <format>
#include <iostream>
#include <msplat/core/profiling/gpu_telemetry.h>
#include <optional>
#include <span>
#include <stdexcept>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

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

}        // namespace

Result<void> RunCapture(Device &device, SplatRenderer &renderer, const SplatScene &scene, const Options &options, const UiInfo &info, SceneModels *models)
{
	const Extent2D extent = options.size;
	// Buffer rows of a texture copy are a multiple of 256 bytes apart
	const uint32_t rowPitch = (extent.width * 4 + 255) / 256 * 256;
	const uint64_t size     = uint64_t(rowPitch) * extent.height;

	const Texture target   = Check(device.createTexture({.format = kColorFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "capture"}), "createTexture");
	const Buffer  readback = Check(device.createBuffer({.size = size, .memory = Memory::Readback, .label = "capture"}), "createBuffer");
	const Fence   fence    = Check(device.createFence(0, "capture"), "createFence");

	app::Camera       camera = MakeCamera(options);
	const uint32_t    frames = options.frames > 0 ? options.frames : 1;
	std::optional<Ui> ui;
	SplatSettings     settings = options.splats;
	// The image must not depend on how far the sort thread got
	settings.waitForSort = true;
	if (options.ui)
	{
		ui.emplace(device, nullptr, info, true);
	}

	std::optional<DepthOccluder>  occluder;
	std::optional<DepthComposite> depthComposite;
	auto                          cleanup = [&]() {
		if (depthComposite)
		{
			depthComposite->Destroy(device);
			depthComposite.reset();
		}
		if (occluder)
		{
			occluder->Destroy(device);
			occluder.reset();
		}
		device.destroy(fence);
		device.destroy(readback);
		device.destroy(target);
	};

	if (settings.demoOccluder)
	{
		Result<DepthOccluder> createdOccluder = DepthOccluder::Create(device, kColorFormat);
		if (!createdOccluder)
		{
			cleanup();
			return std::unexpected(createdOccluder.error());
		}
		Result<DepthComposite> createdComposite = DepthComposite::Create(device, kColorFormat);
		if (!createdComposite)
		{
			createdOccluder->Destroy(device);
			cleanup();
			return std::unexpected(createdComposite.error());
		}
		occluder.emplace(*createdOccluder);
		depthComposite.emplace(*createdComposite);
		Result<void> occluderResized = occluder->Resize(device, extent);
		if (!occluderResized)
		{
			cleanup();
			return occluderResized;
		}
	}

	MobilePpwGovernor governor;
	governor.Reset(settings.ppwPreset, settings.targetFrameMs);

	Result<void> resized;
	FrameTimings timings(options.timings);
	// With the compute queue a frame shows what the one before found. One more frame, with the last camera,
	// shows that camera.
	const uint32_t drawn = frames + (settings.UsesComputeQueue() ? 1 : 0);
	// As in the window, a frame waits only for the one that had its frame slot, so frames overlap
	for (uint32_t frame = 0; frame < drawn; ++frame)
	{
		const bool last = frame + 1 == drawn;
		if (options.orbit)
		{
			PlaceOrbitCamera(camera, options, std::min(frame, frames - 1));
		}

		SplatSettings effective = settings;
		if (settings.ppwPreset == MobilePpwPreset::AutoBudget)
		{
			const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
			ApplyTuning(effective, governor.Update(settings.ppwPreset, settings.targetFrameMs, timings.LastGpuMs(), telemetry.thermalState));
		}
		else if (settings.ppwPreset != MobilePpwPreset::Custom)
		{
			ApplyTuning(effective, TuningForPreset(settings.ppwPreset));
		}

		if (ui)
		{
			const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
			ui->SetPpwMetrics(EstimateMobilePpwMetrics(renderer.LatestComputeStats(), extent, scene.Count(),
			                                           timings.LastGpuMs(), true, effective.demoOccluder, telemetry));
			ui->SetTimings(timings.Shown());
			ui->NewFrame(camera, extent, !options.orbit, settings, models);
		}
		resized = renderer.Resize(device, extent, effective, &scene.Positions());
		if (!resized)
		{
			break;
		}
		device.beginFrame();
		timings.Collect(device, 1.0 / 60.0);
		CommandList list = device.acquireCommandList(QueueType::Graphics, "capture");
		RecordSplats(device, list, renderer, scene, camera, target, extent, effective,
		             ui ? &*ui : nullptr,
		             occluder ? &*occluder : nullptr,
		             depthComposite ? &*depthComposite : nullptr,
		             options.frames > 1 ? float(frame) / 60.0f : 0.0f);
		timings.Recorded(renderer.CpuTimes());
		if (last)
		{
			const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
			list.barrier({}, {}, toCopy);
			list.copyTextureToBuffer(target, {.extent = {extent.width, extent.height, 1}}, readback, {.rowPitch = rowPitch});
		}
		list.end();

		const std::array signal{FenceValue{fence, 1}};
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, std::span(signal).first(last ? 1 : 0));
		renderer.JoinCompute(device);
		device.endFrame();
	}
	if (!resized)
	{
		cleanup();
		return resized;
	}
	if (!device.wait({fence, 1}, UINT64_MAX))
	{
		cleanup();
		throw std::runtime_error("the GPU did not finish the captured frames");
	}

	const std::span<const std::byte> pixels(device.cpuPointer(readback), size);
	const auto                       written = WritePpm(options.capture, extent.width, extent.height, kColorFormat, pixels, rowPitch);

	cleanup();
	if (!written)
	{
		throw std::runtime_error(written.error());
	}

	// The position is printed so that --camera reads back the same floats
	const math::vec3 position = camera.GetPosition();
	std::cout << std::format("Wrote {}: {}x{}, frame {} of {}, camera position {},{},{}", options.capture.string(), extent.width, extent.height, frames, frames, position.x, position.y, position.z) << std::endl;
	if (options.timings)
	{
		std::cout << timings.Finish(device)
		          << FormatProcessMemory(profiling::GetProcessMemoryStats())
		          << FormatGpuMemory(scene.GpuMemoryBytes(), renderer.GpuMemoryUsage());
		const profiling::GpuTelemetrySample telemetry = profiling::SampleGpuTelemetry();
		const MobilePpwMetrics              metrics   = EstimateMobilePpwMetrics(renderer.LatestComputeStats(), extent, scene.Count(),
		                                                                         timings.MedianTotalGpuMs(), options.ui, settings.demoOccluder, telemetry);
		std::cout << FormatMobilePpw(metrics) << std::flush;
	}
	return {};
}

}        // namespace msplat::rojo::renderer
