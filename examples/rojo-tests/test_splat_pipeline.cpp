// Precompute, sort and draw chained on one command list by SplatRenderer.

#include "splat_renderer.h"
#include "splat_scene.h"
#include "splat_types.h"
#include "test_support.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <glm/gtc/packing.hpp>
#include <msplat/core/math/math.h>
#include <msplat/engine/sorting/cpu_splat_sorter.h>
#include <numeric>
#include <random>
#include <set>
#include <thread>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatFrame;
using msplat::rojo::SplatInputs;
using msplat::rojo::SplatRenderer;

namespace
{

constexpr uint32_t kSize     = 64;        // Of the target; 256-byte rows, the copy pitch alignment
constexpr uint32_t kRowPitch = kSize * 4;

using Image = std::vector<uint8_t>;        // RGBA8, row 0 at the top

// An isotropic splat in a mesh with an identity model matrix.
struct Splat
{
	glm::vec3 position;
	float     sigma;
	glm::vec4 color;
};

// `viewport` is what the splats are sized for. The picture scales to the target, so the two need not match.
SplatFrame MakeFrame(const glm::mat4 &view, glm::vec2 viewport)
{
	const glm::mat4 projection = glm::perspectiveRH_ZO(glm::radians(60.0f), viewport.x / viewport.y, 0.1f, 100.0f);
	const glm::vec3 eye(glm::inverse(view)[3]);

	// The splat filter is off, so colour and alpha reach the raster records unchanged
	SplatFrame frame{
	    .cameraPos          = {eye.x, eye.y, eye.z, 1.0f},
	    .viewport           = {viewport.x, viewport.y},
	    .focal              = {projection[0][0] * viewport.x * 0.5f, projection[1][1] * viewport.y * 0.5f},
	    .splatScale         = 1.0f,
	    .alphaCullThreshold = 0.5f,
	    .maxSplatRadius     = 100.0f,
	    .enableSplatFilter  = 0,
	    .screenRotation     = {1.0f, 0.0f, 0.0f, 1.0f},
	    .basisViewport      = {1.0f / viewport.x, 1.0f / viewport.y},
	    .inverseFocalAdj    = 1.0f,
	    .sortAscending      = 0};
	std::memcpy(frame.view, &view[0][0], sizeof(frame.view));
	std::memcpy(frame.projection, &projection[0][0], sizeof(frame.projection));
	return frame;
}

// The world position that appears at `ndc`, at `depth` in front of the camera (behind it if negative).
glm::vec3 WorldPosition(const SplatFrame &frame, glm::vec2 ndc, float depth)
{
	const glm::vec4 viewPosition(ndc.x * std::abs(depth) / frame.projection[0], ndc.y * std::abs(depth) / frame.projection[5], -depth, 1.0f);
	return glm::vec3(glm::inverse(glm::make_mat4(frame.view)) * viewPosition);
}

// ---- The chain on the GPU ----

struct FrameResult
{
	std::vector<RasterSplat> drawn;        // The records of the visible splats, in draw order
	Image                    image;
};

// Records precompute, sort and draw on one list per camera, over the same buffers and target.
std::vector<FrameResult> RunChain(Device &device, const std::vector<Splat> &splats, std::span<const SplatFrame> frames)
{
	const uint32_t count    = static_cast<uint32_t>(splats.size());
	SplatRenderer  renderer = SplatRenderer::Create(device, count, Format::RGBA8Unorm).value();
	Fence          fence    = device.createFence(0, "chain").value();
	Texture        target   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();

	std::vector<msplat::rojo::PackedPosition>  positions;
	std::vector<msplat::rojo::PackedQuatScale> quatScale;
	std::vector<glm::uvec2>                    colors;
	positions.reserve(count);
	quatScale.reserve(count);
	colors.reserve(count);
	for (const Splat &splat : splats)
	{
		positions.push_back(msplat::rojo::PackedPosition{
		    splat.position.x,
		    splat.position.y,
		    splat.position.z,
		    msplat::rojo::PackOpacityMesh(splat.color.a, 0)});
		quatScale.push_back(msplat::rojo::PackQuatScale({splat.sigma, splat.sigma, splat.sigma}, {1.0f, 0.0f, 0.0f, 0.0f}));
		colors.emplace_back(glm::packHalf2x16({splat.color.r, splat.color.g}), glm::packHalf2x16({splat.color.b, splat.color.a}));
	}
	const std::array modelMatrices{glm::mat4(1.0f)};

	std::vector<Buffer> buffers;
	const auto          upload = [&](const auto &data) {
		const auto bytes = std::as_bytes(std::span(data));
		buffers.push_back(device.createBuffer({.size = bytes.size(), .memory = Memory::Upload, .label = "splat input"}, bytes).value());
		return device.address(buffers.back());
	};
	const SplatInputs inputs{.positions     = upload(positions),
	                         .quatScale     = upload(quatScale),
	                         .colors        = upload(colors),
	                         .modelMatrices = upload(modelMatrices),
	                         .count         = count};

	std::vector<FrameResult> results;
	{
		Transfer transfer(device);
		struct Readbacks
		{
			Buffer count, values, records, image;
		};
		std::vector<Readbacks> readbacks;

		for (size_t f = 0; f < frames.size(); ++f)
		{
			Readbacks back;
			back.image = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "image"}).value();
			buffers.push_back(back.image);

			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "splat chain");

			renderer.Prepare(device, list, inputs, frames[f]);

			// The last frame's copy of the image is still reading the target
			const std::array toTarget{TextureBarrier{.texture = target, .srcStage = Stage::Copy, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
			list.barrier({}, {}, toTarget);
			const std::array attachments{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 0.0f}}};
			list.beginRenderPass({.colors = attachments, .area = {0, 0, kSize, kSize}, .label = "splats"});
			list.setViewport({.width = float(kSize), .height = float(kSize)});
			list.setScissor({0, 0, kSize, kSize});
			renderer.Draw(device, list);
			list.endRenderPass();

			const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
			list.barrier(std::array{kComputeToCopy}, {}, toCopy);
			list.copyTextureToBuffer(target, {.extent = {kSize, kSize, 1}}, back.image, {.rowPitch = kRowPitch});
			back.count   = transfer.Readback(list, renderer.VisibleCount(), sizeof(uint32_t));
			back.values  = transfer.Readback(list, renderer.SortedValues(), count * sizeof(uint32_t));
			back.records = transfer.Readback(list, renderer.RasterSplats(), count * sizeof(RasterSplat));
			readbacks.push_back(back);

			Submit(device, list, fence, f + 1);
		}
		device.wait({fence, frames.size()}, UINT64_MAX);

		for (const Readbacks &back : readbacks)
		{
			const uint32_t visible = std::min(transfer.Read<uint32_t>(back.count, 1)[0], count);
			const auto     values  = transfer.Read<uint32_t>(back.values, visible);
			const auto     records = transfer.Read<RasterSplat>(back.records, count);

			FrameResult result{.image = transfer.Read<uint8_t>(back.image, kRowPitch * kSize)};
			for (uint32_t index : values)
			{
				result.drawn.push_back(records.at(index));
			}
			results.push_back(std::move(result));
		}
	}

	for (Buffer buffer : buffers)
	{
		device.destroy(buffer);
	}
	device.destroy(target);
	device.destroy(fence);
	renderer.Destroy(device);
	return results;
}

// ---- The expected picture ----

// A splat described by where it appears on the target, for a frame whose viewport is the target's size.
struct ScreenSplat
{
	glm::vec2 ndc;
	float     depth;
	float     pixelSigma;
	glm::vec4 color;
};

// On the axis, an isotropic splat has a screen sigma of sigma * focal / depth. Off it, its ellipse is
// longer along the line from the centre.
Splat ToWorld(const SplatFrame &frame, const ScreenSplat &splat)
{
	return {WorldPosition(frame, splat.ndc, splat.depth), splat.pixelSigma * splat.depth / frame.focal[0], splat.color};
}

// The colour of one pixel after blending Gaussians, cut off at sqrt(8) sigma, in the order given.
glm::vec4 Blend(std::span<const ScreenSplat> farToNear, glm::uvec2 pixel)
{
	glm::vec4 result(0.0f);
	for (const ScreenSplat &splat : farToNear)
	{
		const glm::vec2 centre((splat.ndc.x + 1.0f) * 0.5f * kSize, (1.0f - splat.ndc.y) * 0.5f * kSize);
		const glm::vec2 offset   = (glm::vec2(pixel) + 0.5f - centre) / splat.pixelSigma;
		const float     distance = glm::dot(offset, offset);
		if (distance > 8.0f)
		{
			continue;
		}
		const float alpha = splat.color.a * std::exp(-0.5f * distance);
		result            = glm::vec4(glm::mix(glm::vec3(result), glm::vec3(splat.color), alpha), std::min(alpha + result.a, 1.0f));
	}
	return result;
}

bool PixelMatches(const Image &image, std::span<const ScreenSplat> farToNear, glm::uvec2 pixel)
{
	// Two 8-bit roundings, and the renderer's ellipse differs from a circle by well under a step
	constexpr float kTolerance = 2.0f / 255.0f;

	const glm::vec4 expected = Blend(farToNear, pixel);
	for (int channel = 0; channel < 4; ++channel)
	{
		const float actual = image[pixel.y * kRowPitch + pixel.x * 4 + channel] / 255.0f;
		if (std::abs(actual - expected[channel]) > kTolerance)
		{
			std::cerr << "pixel (" << pixel.x << ", " << pixel.y << ") channel " << channel << ": expected " << expected[channel] * 255.0f << " but got " << actual * 255.0f << std::endl;
			return false;
		}
	}
	return true;
}

// ---- Identifying splats ----

// A distinct colour per index, exact in half floats: ten bits each in red and green.
glm::vec4 TagColor(uint32_t index, float alpha)
{
	return {float(index % 1024) / 1024.0f, float(index / 1024) / 1024.0f, 0.0f, alpha};
}

std::vector<uint32_t> Tags(const std::vector<RasterSplat> &drawn)
{
	std::vector<uint32_t> tags;
	for (const RasterSplat &record : drawn)
	{
		const auto color = record.UnpackColor();
		tags.push_back(static_cast<uint32_t>(color[0] * 1024.0f) + 1024 * static_cast<uint32_t>(color[1] * 1024.0f));
	}
	return tags;
}

}        // namespace

ROJO_TEST(SplatPipelineOrdersLikeCpuSorter)
{
	constexpr uint32_t kCount = 20000;

	const glm::mat4  view  = glm::lookAt(glm::vec3(3.0f, 2.0f, 7.0f), glm::vec3(-1.0f, 0.5f, -2.0f), glm::vec3(0.0f, 1.0f, 0.0f));
	const SplatFrame frame = MakeFrame(view, {640.0f, 480.0f});

	// Every splat has its own view depth, at least 0.002 from any other. A float view depth is off by
	// about 2e-5 at these distances, on either side, so both sorts must find the same order.
	std::mt19937       random(11);
	std::vector<float> depths(kCount);
	for (uint32_t i = 0; i < kCount; ++i)
	{
		depths[i] = 2.0f + 0.002f * static_cast<float>(i);
	}
	std::shuffle(depths.begin(), depths.end(), random);

	std::uniform_real_distribution<float> inside(-0.9f, 0.9f);
	std::vector<Splat>                    splats;
	std::vector<bool>                     visible;
	for (uint32_t i = 0; i < kCount; ++i)
	{
		const uint32_t kind  = random() % 8;        // 0 behind the camera, 1 outside the frustum, 2 transparent
		glm::vec2      ndc   = {inside(random), inside(random)};
		float          depth = depths[i];
		if (kind == 0)
		{
			depth = -depth;
		}
		if (kind == 1)
		{
			ndc[i % 2] = i % 4 < 2 ? 2.5f : -2.5f;
		}
		splats.push_back({WorldPosition(frame, ndc, depth), 0.1f, TagColor(i, kind == 2 ? 0.25f : 0.75f)});
		visible.push_back(kind > 2);
	}

	msplat::container::vector<msplat::math::vec3> positions;
	for (const Splat &splat : splats)
	{
		positions.push_back(splat.position);
	}
	msplat::engine::CpuSplatSorter cpu(kCount);
	cpu.RequestSort(positions, view);
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	while (!cpu.IsSortComplete())
	{
		ROJO_ASSERT(std::chrono::steady_clock::now() < deadline);
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	std::vector<uint32_t> expected;
	for (uint32_t index : cpu.GetSortedIndices())
	{
		if (visible[index])
		{
			expected.push_back(index);
		}
	}
	ROJO_ASSERT(!expected.empty() && expected.size() < kCount);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const FrameResult result = RunChain(test.device, splats, std::array{frame}).front();
#ifndef MSPLAT_ROJO_NULL
	const std::vector<uint32_t> actual = Tags(result.drawn);
	ROJO_ASSERT_EQ(expected.size(), actual.size());
	for (size_t i = 0; i < expected.size(); ++i)
	{
		if (expected[i] != actual[i])
		{
			std::cerr << "draw position " << i << ": expected splat " << expected[i] << " but got " << actual[i] << std::endl;
			return false;
		}
	}
#endif
	return true;
}

ROJO_TEST(SplatPipelineDrawsNearSplatOnTop)
{
	const glm::mat4  view  = glm::lookAt(glm::vec3(2.0f, 1.0f, 4.0f), glm::vec3(0.5f, -0.5f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
	const SplatFrame frame = MakeFrame(view, {float(kSize), float(kSize)});

	const ScreenSplat farRed{{-0.45f, -0.3f}, 5.0f, 8.0f, {1.0f, 0.0f, 0.0f, 0.9f}};
	const ScreenSplat nearGreen{{-0.1f, -0.3f}, 3.0f, 8.0f, {0.0f, 1.0f, 0.0f, 0.9f}};
	const ScreenSplat sideBlue{{0.6f, 0.6f}, 4.0f, 3.0f, {0.0f, 0.0f, 1.0f, 0.9f}};        // Upper right
	const std::array  farToNear{farRed, sideBlue, nearGreen};

	// Red's centre, green's centre, between them, the side splat, and its mirror image in the lower half
	const std::array<glm::uvec2, 5> pixels{glm::uvec2{17, 41}, {28, 41}, {23, 41}, {51, 12}, {51, 51}};

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const std::vector<Splat> farFirst{ToWorld(frame, farRed), ToWorld(frame, nearGreen), ToWorld(frame, sideBlue)};
	const std::vector<Splat> nearFirst{ToWorld(frame, nearGreen), ToWorld(frame, farRed), ToWorld(frame, sideBlue)};
	const Image              first  = RunChain(test.device, farFirst, std::array{frame}).front().image;
	const Image              second = RunChain(test.device, nearFirst, std::array{frame}).front().image;
#ifndef MSPLAT_ROJO_NULL
	for (glm::uvec2 pixel : pixels)
	{
		ROJO_ASSERT(PixelMatches(first, farToNear, pixel));
		ROJO_ASSERT(PixelMatches(second, farToNear, pixel));
	}
	ROJO_ASSERT(first == second);
#endif
	return true;
}

ROJO_TEST(SplatPipelineRunsOverlappingFrames)
{
	constexpr uint32_t kCount  = 3000;
	constexpr uint32_t kFrames = 6;

	// A camera that circles the origin
	std::vector<glm::mat4>  views;
	std::vector<SplatFrame> frames;
	for (uint32_t f = 0; f < kFrames; ++f)
	{
		const float angle = 0.4f * static_cast<float>(f);
		views.push_back(glm::lookAt(glm::vec3(6.0f * std::sin(angle), 1.5f, 6.0f * std::cos(angle)), glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
		frames.push_back(MakeFrame(views.back(), {640.0f, 480.0f}));
	}

	// Splats of equal depth may draw in either order from run to run, so no two may come within
	// 1e-4 in view depth for any of the cameras.
	std::mt19937                          random(12);
	std::uniform_real_distribution<float> coordinate(-5.0f, 5.0f);
	std::uniform_real_distribution<float> channel(0.0f, 1.0f);
	std::vector<std::set<float>>          taken(kFrames);
	std::vector<Splat>                    splats;
	while (splats.size() < kCount)
	{
		const glm::vec3            position(coordinate(random), coordinate(random), coordinate(random));
		std::array<float, kFrames> depths{};
		bool                       clash = false;
		for (uint32_t f = 0; f < kFrames; ++f)
		{
			depths[f]       = (views[f] * glm::vec4(position, 1.0f)).z;
			const auto next = taken[f].lower_bound(depths[f] - 1e-4f);
			clash           = clash || (next != taken[f].end() && *next <= depths[f] + 1e-4f);
		}
		if (clash)
		{
			continue;
		}
		for (uint32_t f = 0; f < kFrames; ++f)
		{
			taken[f].insert(depths[f]);
		}
		splats.push_back({position, 0.1f, {channel(random), channel(random), channel(random), 0.75f}});
	}

	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	std::vector<FrameResult> alone;
	for (const SplatFrame &frame : frames)
	{
		alone.push_back(RunChain(test.device, splats, std::array{frame}).front());
	}
	const std::vector<FrameResult> overlapped = RunChain(test.device, splats, frames);
	ROJO_ASSERT_EQ(size_t(kFrames), overlapped.size());
#ifndef MSPLAT_ROJO_NULL
	for (uint32_t f = 0; f < kFrames; ++f)
	{
		ROJO_ASSERT(!alone[f].drawn.empty() && alone[f].drawn.size() < kCount);
		// A frame left over from the camera before must not pass for this one
		ROJO_ASSERT(f == 0 || alone[f].image != alone[f - 1].image);

		const std::vector<RasterSplat> &expected = alone[f].drawn;
		const std::vector<RasterSplat> &actual   = overlapped[f].drawn;
		if (expected.size() != actual.size() || std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(RasterSplat)) != 0)
		{
			std::cerr << "frame " << f << ": drew " << actual.size() << " splats where an isolated run draws " << expected.size() << ", or in another order" << std::endl;
			return false;
		}
		if (overlapped[f].image != alone[f].image)
		{
			std::cerr << "frame " << f << ": the image differs from an isolated run's" << std::endl;
			return false;
		}
	}
#endif
	return true;
}

// The compute passes use groups of 256x1x1 and 16x16x1 threads. Android guarantees only 128 threads in a group.
ROJO_TEST(SplatRendererChecksTheGroupSize)
{
	Limits limits{};
	limits.maxThreadsPerGroup = 256;
	limits.maxGroupSize[0]    = 256;
	limits.maxGroupSize[1]    = 16;
	ROJO_ASSERT(SplatRenderer::CheckGroupSize(limits).has_value());

	limits.maxThreadsPerGroup = 1'024;
	limits.maxGroupSize[0]    = 1'024;
	ROJO_ASSERT(SplatRenderer::CheckGroupSize(limits).has_value());

	// Too few threads in total
	limits.maxThreadsPerGroup = 128;
	limits.maxGroupSize[0]    = 256;
	const Result<void> total  = SplatRenderer::CheckGroupSize(limits);
	ROJO_ASSERT(!total.has_value());
	ROJO_ASSERT(total.error().category == ErrorCategory::Unsupported);

	// Too few on the first axis
	limits.maxThreadsPerGroup = 256;
	limits.maxGroupSize[0]    = 128;
	const Result<void> axis   = SplatRenderer::CheckGroupSize(limits);
	ROJO_ASSERT(!axis.has_value());
	ROJO_ASSERT(axis.error().category == ErrorCategory::Unsupported);

	// Too few on the second axis
	limits.maxGroupSize[0]    = 256;
	limits.maxGroupSize[1]    = 15;
	const Result<void> second = SplatRenderer::CheckGroupSize(limits);
	ROJO_ASSERT(!second.has_value());
	ROJO_ASSERT(second.error().category == ErrorCategory::Unsupported);

	// The message names what the device has and what is needed
	limits.maxThreadsPerGroup = 192;
	limits.maxGroupSize[0]    = 160;
	const Result<void> named  = SplatRenderer::CheckGroupSize(limits);
	ROJO_ASSERT(!named.has_value());
	const std::string &message = named.error().message;
	ROJO_ASSERT(message.find("192") != std::string::npos);
	ROJO_ASSERT(message.find("160") != std::string::npos);
	ROJO_ASSERT(message.find("256") != std::string::npos);
	return true;
}
