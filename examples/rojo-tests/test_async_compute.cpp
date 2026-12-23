// Precompute and sort on the compute queue, while the graphics queue draws what the frame before found.

#include "capture.h"
#include "frame.h"
#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "ui.h"
#include "view.h"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <imgui.h>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using namespace msplat::rojo::renderer;

namespace
{

using Image = std::vector<uint8_t>;

constexpr Extent2D kSmall{64, 64};
constexpr Extent2D kWide{128, 96};

// Collects what a device says while this exists, its leak warnings included. A violation that the validation
// tracker finds ends the process by itself.
struct Messages
{
	std::vector<std::string> all;

	Messages()
	{
		setMessageCallback(
		    [](MessageSeverity severity, std::string_view message, void *user) {
			    if (severity != MessageSeverity::Info)
			    {
				    std::cerr << message << std::endl;
				    static_cast<std::vector<std::string> *>(user)->emplace_back(message);
			    }
		    },
		    &all);
	}
	~Messages()
	{
		setMessageCallback(nullptr, nullptr);
	}
};

// Large overlapping splats at distinct depths, so that the sorted order is the only one.
msplat::engine::SplatSoA Cloud(uint32_t count, uint32_t seed)
{
	std::mt19937                          random(seed);
	std::uniform_real_distribution<float> coordinate(-0.6f, 0.6f);
	msplat::engine::SplatSoA              splats;
	splats.Resize(count, 0);
	for (uint32_t i = 0; i < count; ++i)
	{
		splats.posX[i]   = coordinate(random);
		splats.posY[i]   = coordinate(random);
		splats.posZ[i]   = coordinate(random);
		splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = std::log(0.12f);
		splats.rotX[i]                                         = 1.0f;
		splats.opacity[i]                                      = 0.5f;
		splats.fDc0[i]                                         = 2.0f * coordinate(random);
		splats.fDc1[i]                                         = 2.0f * coordinate(random);
		splats.fDc2[i]                                         = 2.0f * coordinate(random);
	}
	return splats;
}

SplatSettings Async(SplatTechnique technique = SplatTechnique::Hardware, uint32_t chunks = 4)
{
	return {.technique = technique, .transmittance = {.chunkCount = chunks, .saturationThreshold = 0.05f}, .asyncCompute = true};
}

struct Frame
{
	SplatSettings settings = Async();
	Extent2D      extent   = kSmall;
	float         moved    = 0.0f;         // The model's translation along x
	bool          other    = false;        // Draws the second scene
	bool          skipped  = false;        // A device frame that draws nothing, as without a swapchain image
	int           camera   = 0;
};

// The camera circles by a large step each frame, so that no two frames look alike.
msplat::app::Camera CameraOf(const Frame &frame)
{
	Options     options;
	const float angle      = 0.5f * static_cast<float>(frame.camera);
	options.cameraPosition = {3.0f * std::sin(angle), 0.3f, 3.0f * std::cos(angle)};
	options.size           = frame.extent;
	return MakeCamera(options);
}

struct Scenes
{
	msplat::engine::SplatSoA splats      = Cloud(200, 21);
	msplat::engine::SplatSoA otherSplats = Cloud(150, 4);
	SplatScene               scene;
	SplatScene               other;
	explicit Scenes(Device &device) :
	    scene(SplatScene::Create(device, splats).value()), other(SplatScene::Create(device, otherSplats).value())
	{}
	void Destroy(Device &device)
	{
		scene.Destroy(device);
		other.Destroy(device);
	}
};

// Records each frame as the window does and submits it without waiting for the one before. Returns an image
// per frame, empty for a skipped one.
std::vector<Image> RunFrames(Device &device, SplatRenderer &renderer, Scenes &scenes, std::span<const Frame> frames)
{
	const Fence          fence = device.createFence(0, "frames").value();
	std::vector<Texture> targets;
	std::vector<Buffer>  readbacks;
	uint64_t             submitted = 0;
	for (const Frame &frame : frames)
	{
		const uint32_t rowPitch = (frame.extent.width * 4 + 255) / 256 * 256;
		targets.push_back(device.createTexture({.format = kColorFormat, .extent = {frame.extent.width, frame.extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "frame"}).value());
		readbacks.push_back(device.createBuffer({.size = uint64_t(rowPitch) * frame.extent.height, .memory = Memory::Readback, .label = "frame"}).value());

		renderer.Resize(device, frame.extent, frame.settings, &scenes.scene.Positions()).value();
		device.beginFrame();
		if (frame.skipped)
		{
			renderer.DropLastResult();
			device.endFrame();
			continue;
		}
		scenes.scene.SetMatrix(0, scenes.splats, msplat::math::Translate(msplat::math::vec3(frame.moved, 0.0f, 0.0f)));
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		RecordSplats(device, list, renderer, frame.other ? scenes.other : scenes.scene, CameraOf(frame), targets.back(), frame.extent, frame.settings);
		const std::array toCopy{TextureBarrier{.texture = targets.back(), .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(targets.back(), {.extent = {frame.extent.width, frame.extent.height, 1}}, readbacks.back(), {.rowPitch = rowPitch});
		list.end();
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, std::array{FenceValue{fence, ++submitted}});
		renderer.JoinCompute(device);
		device.endFrame();
	}
	device.wait({fence, submitted}, UINT64_MAX);

	std::vector<Image> images;
	for (size_t f = 0; f < frames.size(); ++f)
	{
		const uint32_t width = frames[f].extent.width, height = frames[f].extent.height;
		const uint32_t rowPitch = (width * 4 + 255) / 256 * 256;
		Image          image(frames[f].skipped ? 0 : size_t(width) * height * 4);
		const auto    *bytes = reinterpret_cast<const uint8_t *>(device.cpuPointer(readbacks[f]));
		for (uint32_t row = 0; row < height && !frames[f].skipped; ++row)
		{
			std::memcpy(image.data() + size_t(row) * width * 4, bytes + size_t(row) * rowPitch, width * 4);
		}
		images.push_back(std::move(image));
		device.destroy(readbacks[f]);
		device.destroy(targets[f]);
	}
	device.destroy(fence);
	return images;
}

struct Shown
{
	Frame frame;
	int   shows;        // The frame whose picture this one shows; ignored for a skipped frame
};

// Runs the frames on one renderer, and on another that is synchronous, and compares each image with the
// synchronous one of the frame it shows.
bool Check(std::vector<Shown> sequence)
{
	Messages messages;
	bool     same = true;
	{
		TestDevice test(2);
		RHI_ASSERT(test.valid);
		Device            &device = test.device;
		Scenes             scenes(device);
		std::vector<Frame> frames, synchronous;
		for (size_t f = 0; f < sequence.size(); ++f)
		{
			sequence[f].frame.camera = static_cast<int>(f);
			frames.push_back(sequence[f].frame);
			synchronous.push_back(sequence[f].frame);
			synchronous.back().settings.asyncCompute = false;
		}
		const auto run = [&](std::span<const Frame> drawn) {
			SplatRenderer            renderer = SplatRenderer::Create(device, scenes.scene.Count(), kColorFormat).value();
			const std::vector<Image> images   = RunFrames(device, renderer, scenes, drawn);
			renderer.Destroy(device);
			return images;
		};
		const std::vector<Image> images = run(frames);
#ifndef MSPLAT_ROJO_NULL
		const std::vector<Image> own = run(synchronous);
		for (size_t f = 0; f < frames.size(); ++f)
		{
			if (frames[f].skipped)
			{
				continue;
			}
			const size_t shows = static_cast<size_t>(sequence[f].shows);
			// A frame that shows another must not pass by showing its own
			if (shows != f && own[shows] == own[f])
			{
				std::cerr << "frame " << f << " looks like the frame it should show" << std::endl;
				same = false;
			}
			if (images[f] != own[shows])
			{
				std::cerr << "frame " << f << " does not show frame " << shows << std::endl;
				same = false;
			}
		}
#endif
		scenes.Destroy(device);
	}
	return same && messages.all.empty();
}

}        // namespace

// Six frames that overlap after the first two, with a moving camera, for each technique.
RHI_TEST(AsyncComputeShowsTheFrameBefore)
{
	std::vector<Shown> sequence;
	for (SplatTechnique technique : {SplatTechnique::Hardware, SplatTechnique::TransmittanceCulling})
	{
		const int first = static_cast<int>(sequence.size());
		for (int f = first; f < first + 8; ++f)
		{
			sequence.push_back({{.settings = Async(technique)}, f == first ? f : f - 1});
		}
	}
	return Check(std::move(sequence));
}

// A frame that cannot show what the one before found draws itself.
RHI_TEST(AsyncComputeFallsBackWhereTheLastResultDoesNotFit)
{
	const SplatSettings on        = Async();
	const SplatSettings culling   = Async(SplatTechnique::TransmittanceCulling, 4);
	const SplatSettings twoChunks = Async(SplatTechnique::TransmittanceCulling, 2);
	const SplatSettings compute   = Async(SplatTechnique::ComputeRaster);
	SplatSettings       off       = on;
	off.asyncCompute              = false;
	SplatSettings cpu             = on;
	cpu.sort                      = SortDevice::Cpu;
	cpu.waitForSort               = true;
	SplatSettings otherSort       = on;
	otherSort.sortMethod          = RadixSorter::SortMethod::IntegratedScan;

	return Check({
	    {{.settings = on}, 0},
	    {{.settings = on}, 0},
	    {{.settings = on}, 1},
	    {{.settings = off}, 3},
	    {{.settings = on}, 4},
	    {{.settings = on}, 4},
	    {{.settings = culling}, 6},
	    {{.settings = culling}, 6},
	    {{.settings = twoChunks}, 7},        // The chunks of the frame it shows
	    {{.settings = twoChunks}, 8},
	    {{.settings = on}, 10},
	    {{.settings = cpu}, 11},
	    {{.settings = on}, 12},
	    {{.settings = on}, 12},
	    {{.settings = compute}, 14},
	    {{.settings = on}, 15},
	    {{.settings = on, .extent = kWide}, 16},
	    {{.settings = on, .extent = kWide}, 16},
	    {{.settings = on}, 18},
	    {{.skipped = true}, 0},
	    {{.settings = on}, 20},
	    {{.settings = on}, 20},
	    {{.settings = otherSort}, 22},        // A new sorter has nothing yet
	    {{.settings = otherSort}, 22},
	    {{.settings = otherSort, .moved = 0.4f}, 23},
	    {{.settings = otherSort, .moved = 0.4f}, 24},
	    {{.settings = otherSort, .other = true}, 26},
	    {{.settings = otherSort, .other = true}, 26},
	});
}

// The second set of what the draw reads is made when the setting is first on, and only then.
RHI_TEST(AsyncComputeMakesItsBuffersWhenFirstOn)
{
	Messages messages;
	{
		TestDevice test(2);
		RHI_ASSERT(test.valid);
		Device       &device   = test.device;
		SplatRenderer renderer = SplatRenderer::Create(device, 100, kColorFormat).value();
		const auto    made     = [&](const SplatSettings &settings) {
			const uint64_t before = device.counters().gpuAllocations;
			renderer.Resize(device, kSmall, settings).value();
			return device.counters().gpuAllocations - before;
		};
		SplatSettings off          = Async();
		off.asyncCompute           = false;
		const uint64_t synchronous = made(off);
		made(Async(SplatTechnique::ComputeRaster));        // Its textures; the setting has no effect
		const uint64_t first = made(Async());
		const uint64_t again = made(Async());
		RHI_ASSERT_EQ(uint64_t(0), synchronous);
		// Records, draw arguments, count, sorted indices and chunk draw arguments
		RHI_ASSERT_EQ(uint64_t(5), first);
		RHI_ASSERT_EQ(uint64_t(0), again);
		renderer.Destroy(device);
	}
	RHI_ASSERT(messages.all.empty());
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// A buffer of the second set cannot be made: the buffer table is full, with room for `room` more. The null
// backend's buffers on the GPU hold no memory, so the table can be filled. It holds 4 million, too many for the
// validation tracker to follow quickly, so it is off here.
RHI_TEST(AsyncComputeKeepsWhatThereWasWhenItsBuffersCannotBeMade)
{
	Messages messages;
	{
		TestDevice test(2, false, false);
		RHI_ASSERT(test.valid);
		Device &device = test.device;
		Scenes  scenes(device);

		SplatRenderer       renderer = SplatRenderer::Create(device, scenes.scene.Count(), kColorFormat).value();
		std::vector<Buffer> fillers;
		const auto          fill = [&] {
			size_t made = 0;
			while (auto buffer = device.createBuffer({.size = 4, .usage = BufferUsage::ShaderWrite, .label = "filler"}))
			{
				fillers.push_back(*buffer);
				++made;
			}
			return made;
		};
		const auto giveBack = [&](size_t count) {
			for (size_t i = 0; i < count; ++i)
			{
				device.destroy(fillers.back());
				fillers.pop_back();
			}
			GiveBackViews(device);        // Runs the frames that free the slots
		};
		fill();
		for (size_t room = 0; room < 5; ++room)
		{
			giveBack(room);
			RHI_ASSERT(!renderer.Resize(device, kSmall, Async()).has_value());
			// What the failed call made is gone again
			GiveBackViews(device);
			RHI_ASSERT_EQ(room, fill());
		}
		// A sorter that is to be replaced stays too: it needs 7 buffers and 2 more, after the other 3
		SplatSettings other = Async();
		other.sortMethod    = RadixSorter::SortMethod::IntegratedScan;
		giveBack(11);
		RHI_ASSERT(!renderer.Resize(device, kSmall, other).has_value());
		GiveBackViews(device);
		RHI_ASSERT_EQ(size_t(11), fill());

		giveBack(fillers.size());
		const std::array frames{Frame{.settings = Async()}, Frame{.settings = Async()}, Frame{.settings = other}, Frame{.settings = other}};
		RunFrames(device, renderer, scenes, frames);
		renderer.Destroy(device);
		scenes.Destroy(device);
	}
	RHI_ASSERT(messages.all.empty());
	return true;
}
#endif

// The passes are timed on the queue they run on: the first frame on the graphics queue, and later ones on the
// compute queue.
RHI_TEST(AsyncComputeTimesPrecomputeAndSortOnTheComputeQueue)
{
	TestDevice test(2, true);
	RHI_ASSERT(test.valid);
	Device       &device = test.device;
	Scenes        scenes(device);
	SplatRenderer renderer = SplatRenderer::Create(device, scenes.scene.Count(), kColorFormat).value();
	const Frame   frame{.settings = Async(SplatTechnique::TransmittanceCulling)};
	RunFrames(device, renderer, scenes, std::array{frame, frame, frame});

	std::vector<std::string> names;
	device.beginFrame();
	for (const ScopeTiming &scope : device.scopeTimings())
	{
		if (scope.depth == 0)
		{
			names.push_back(std::string(scope.label) + (scope.queue == QueueType::Compute ? " (compute)" : ""));
		}
	}
	device.endFrame();
	std::ranges::sort(names);
	renderer.Destroy(device);
	scenes.Destroy(device);
	const std::vector<std::string> expected{"precompute (compute)", "sort (compute)", "splats", "transmittance culling"};
	if (names != expected)
	{
		for (const std::string &name : names)
		{
			std::cerr << "[" << name << "] ";
		}
		std::cerr << std::endl;
	}
	RHI_ASSERT(names == expected);
	return true;
}

// A capture shows its own camera: it draws one frame more, which shows the last one. The extra frame also
// runs the compute queue.
RHI_TEST(AsyncComputeCaptureShowsItsOwnCamera)
{
	Messages messages;
	{
		TestDevice test(2, true);
		RHI_ASSERT(test.valid);
		Device       &device = test.device;
		Scenes        scenes(device);
		SplatRenderer renderer = SplatRenderer::Create(device, scenes.scene.Count(), kColorFormat).value();
		const auto    capture  = [&](uint32_t frames, bool async, std::string &printed) {
			Options options;
			options.size                = kWide;
			options.frames              = frames;
			options.orbit               = true;
			options.timings             = true;
			options.splats.asyncCompute = async;
			options.capture             = std::filesystem::temp_directory_path() / std::format("msplat-async-{}.ppm", std::random_device{}());
			std::ostringstream    out;
			std::streambuf *const before = std::cout.rdbuf(out.rdbuf());
			const bool            drawn  = RunCapture(device, renderer, scenes.scene, options, {}).has_value();
			std::cout.rdbuf(before);
			printed = out.str();
			std::ifstream     file(options.capture, std::ios::binary);
			const std::string image{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
			file.close();        // Windows does not remove an open file
			std::filesystem::remove(options.capture);
			return drawn ? image : std::string();
		};
		for (uint32_t frames : {1u, 12u})
		{
			std::string       syncOut, asyncOut;
			const std::string expected = capture(frames, false, syncOut);
			const std::string actual   = capture(frames, true, asyncOut);
			RHI_ASSERT(!expected.empty());
#ifndef MSPLAT_ROJO_NULL
			RHI_ASSERT(expected == actual);
#endif
			RHI_ASSERT(syncOut.find("(compute)") == std::string::npos);
			RHI_ASSERT(asyncOut.find("\nsort (compute) ") != std::string::npos);
			RHI_ASSERT(asyncOut.find(std::format("frame {} of {},", frames, frames)) != std::string::npos);
		}
		renderer.Destroy(device);
		scenes.Destroy(device);
	}
	RHI_ASSERT(messages.all.empty());
	return true;
}

RHI_TEST(AsyncComputeOptionIsRead)
{
	const std::array arguments{"--async", "--frames", "3"};
	const auto       options = ParseOptions(arguments);
	RHI_ASSERT(options.has_value() && options->splats.asyncCompute && options->frames == 3);
	RHI_ASSERT(!ParseOptions({})->splats.asyncCompute);
	RHI_ASSERT(kUsage.find("--async") != std::string_view::npos);
	return true;
}

// The checkbox is below the sort's shaders, and offered with the GPU sort of the sorting techniques only.
RHI_TEST(AsyncComputeCheckbox)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	Device       &device = test.device;
	SplatSettings settings;
	Ui            ui(device, nullptr, {}, true);
	// A frame for NewFrame's input events, which needs no drawing
	const auto frame = [&] {
		ui.NewFrame(msplat::app::Camera{}, {640, 500}, true, settings);
	};
	const auto click = [&](float x, float y) {
		ImGuiIO &io = ImGui::GetIO();
		frame();
		io.AddMousePosEvent(x, y);
		frame();
		io.AddMouseButtonEvent(0, true);
		frame();
		io.AddMouseButtonEvent(0, false);
		frame();
	};
	constexpr float kX = 27.0f, kRow = 23.0f;
	constexpr float kY = 337.0f + 4 * kRow;        // Two rows of technique sliders lower with transmittance

	click(kX, kY);
	RHI_ASSERT(settings.asyncCompute);
	click(kX, kY);
	RHI_ASSERT(!settings.asyncCompute);
	settings.technique = SplatTechnique::TransmittanceCulling;
	click(kX, kY + 2 * kRow);
	RHI_ASSERT(settings.asyncCompute);

	// Every row where it could be
	for (const auto &[technique, sort] : {std::pair{SplatTechnique::Hardware, SortDevice::Cpu}, std::pair{SplatTechnique::ComputeRaster, SortDevice::Gpu}})
	{
		for (int row = 0; row <= 4; ++row)
		{
			settings = {.technique = technique, .sort = sort};
			click(kX, 337.0f + row * kRow);
			RHI_ASSERT(!settings.asyncCompute);
		}
	}
	return true;
}
