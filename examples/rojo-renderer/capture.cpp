#include "capture.h"
#include "check.h"
#include "frame.h"
#include "ppm.h"
#include "timings.h"
#include "view.h"
#include <algorithm>
#include <array>
#include <format>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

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
		if (ui)
		{
			ui->SetTimings(timings.Shown());
			ui->NewFrame(camera, extent, !options.orbit, settings, models);
		}
		resized = renderer.Resize(device, extent, settings, &scene.Positions());
		if (!resized)
		{
			break;
		}
		device.beginFrame();
		timings.Collect(device, 1.0 / 60.0);
		CommandList list = device.acquireCommandList(QueueType::Graphics, "capture");
		RecordSplats(device, list, renderer, scene, camera, target, extent, settings);
		timings.Recorded(renderer.CpuTimes());
		if (ui)
		{
			ui->Record(list, target, extent);
		}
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
		device.destroy(fence);
		device.destroy(readback);
		device.destroy(target);
		return resized;
	}
	if (!device.wait({fence, 1}, UINT64_MAX))
	{
		throw std::runtime_error("the GPU did not finish the captured frames");
	}

	const std::span<const std::byte> pixels(device.cpuPointer(readback), size);
	const auto                       written = WritePpm(options.capture, extent.width, extent.height, kColorFormat, pixels, rowPitch);

	device.destroy(fence);
	device.destroy(readback);
	device.destroy(target);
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
		          << FormatGpuMemory(scene.GpuMemoryBytes(), renderer.GpuMemoryUsage()) << std::flush;
	}
	return {};
}

}        // namespace msplat::rojo::renderer
