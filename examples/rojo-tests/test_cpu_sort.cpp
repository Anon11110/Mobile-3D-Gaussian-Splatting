// The choice of the sort in SplatRenderer: CPU against GPU, frames in flight, switching, and GPU sorter changes.

#include "frame.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "view.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <msplat/engine/splat/splat_math.h>
#include <random>
#include <string>
#include <thread>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatPositions;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
namespace math     = msplat::math;
namespace renderer = msplat::rojo::renderer;

namespace
{

constexpr Extent2D kSmall{64, 64};
constexpr Extent2D kWide{100, 60};

// Neither the identity, so that a sort of local positions shows
math::mat4 Model()
{
	const float c = std::cos(0.8f), s = std::sin(0.8f);
	math::mat4  model = math::Identity();
	model[0]          = {c, 0.0f, -s, 0.0f};
	model[2]          = {s, 0.0f, c, 0.0f};
	model[3]          = {0.2f, -0.1f, 0.15f, 1.0f};
	return model;
}

struct View
{
	math::vec3 position;
	math::vec3 target{0.0f, 0.0f, 0.0f};
};

const std::vector<View> kViews{
    {{0.0f, 0.0f, 3.0f}},
    {{1.5f, 0.5f, 2.5f}},
    {{-2.0f, 1.0f, 1.5f}},
    {{0.0f, 0.3f, -3.0f}},
    {{3.0f, -0.5f, 0.2f}},
    {{0.0f, 0.0f, 1.0f}, {0.4f, -0.2f, 0.0f}},        // Some splats behind, others outside
};

msplat::app::Camera CameraFor(const View &view, Extent2D extent)
{
	renderer::Options options;
	options.cameraPosition = view.position;
	options.cameraTarget   = view.target;
	options.size           = extent;
	return renderer::MakeCamera(options);
}

// Small translucent splats of many colours, which overlap, so that the order shows. No two come within 1e-5 in
// view depth for any of kViews: splats of equal depth may be drawn either way round.
msplat::engine::SplatSoA Cloud(uint32_t count)
{
	std::mt19937                          random(21);
	std::uniform_real_distribution<float> coordinate(-1.0f, 1.0f);
	std::uniform_real_distribution<float> colour(-1.5f, 1.5f);
	const math::mat4                      model = Model();
	// Keeping large clouds apart would take too long, and only their order is looked at
	const bool apart = count <= 5000;

	std::vector<math::mat4> views;
	for (const View &view : kViews)
	{
		views.push_back(CameraFor(view, kSmall).GetViewMatrix());
	}
	std::vector<std::vector<float>> taken(views.size());

	msplat::engine::SplatSoA splats;
	splats.Resize(count, 0);
	for (uint32_t i = 0; i < count;)
	{
		const math::vec3 local(coordinate(random), coordinate(random), coordinate(random));
		if (apart)
		{
			const math::vec3   world(model * math::vec4(local, 1.0f));
			std::vector<float> depths;
			bool               clash = false;
			for (size_t v = 0; v < views.size(); ++v)
			{
				depths.push_back(msplat::engine::ComputeViewSpaceDepth(world, views[v]));
				const auto next = std::lower_bound(taken[v].begin(), taken[v].end(), depths[v] - 1e-5f);
				clash           = clash || (next != taken[v].end() && *next <= depths[v] + 1e-5f);
			}
			if (clash)
			{
				continue;
			}
			for (size_t v = 0; v < views.size(); ++v)
			{
				taken[v].insert(std::lower_bound(taken[v].begin(), taken[v].end(), depths[v]), depths[v]);
			}
		}
		splats.posX[i]   = local.x;
		splats.posY[i]   = local.y;
		splats.posZ[i]   = local.z;
		splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = std::log(0.08f);
		splats.rotX[i]                                         = 1.0f;
		splats.opacity[i]                                      = 0.5f;
		splats.fDc0[i]                                         = colour(random);
		splats.fDc1[i]                                         = colour(random);
		splats.fDc2[i]                                         = colour(random);
		++i;
	}
	return splats;
}

struct Step
{
	View          view;
	Extent2D      extent = kSmall;
	SplatSettings settings;
};

SplatSettings Cpu(bool wait = true, SplatTechnique technique = SplatTechnique::Hardware)
{
	return {.technique = technique, .sort = SortDevice::Cpu, .waitForSort = wait};
}

struct Drawn
{
	std::vector<uint8_t>  image;
	uint32_t              count = 0;
	std::vector<uint32_t> order;        // The first `count` sorted indices; empty for ComputeRaster
};

struct Harness
{
	TestDevice                test;
	std::unique_ptr<Transfer> transfer;
	SplatScene                scene;
	SplatRenderer             renderer;
	Fence                     fence;
	std::vector<Texture>      targets;
	std::vector<Buffer>       buffers;
	uint64_t                  frame = 0;
	bool                      valid = false;

	struct Pending
	{
		Buffer   image, count, order;
		uint32_t rowPitch = 0;
		Extent2D extent{};
	};

	explicit Harness(const msplat::engine::SplatSoA &splats, uint32_t framesInFlight = 3) :
	    test(framesInFlight)
	{
		if (!test.valid)
		{
			return;
		}
		auto createdScene    = SplatScene::Create(test.device, splats, Model());
		auto createdRenderer = SplatRenderer::Create(test.device, splats.numSplats, renderer::kColorFormat);
		auto createdFence    = test.device.createFence(0, "frames");
		if (!createdScene || !createdRenderer || !createdFence)
		{
			return;
		}
		scene    = *std::move(createdScene);
		renderer = *std::move(createdRenderer);
		fence    = *createdFence;
		transfer = std::make_unique<Transfer>(test.device);
		valid    = true;
	}
	Harness(const Harness &)            = delete;
	Harness &operator=(const Harness &) = delete;
	~Harness()
	{
		if (!valid)
		{
			return;
		}
		Wait();
		transfer.reset();
		for (Texture target : targets)
		{
			test.device.destroy(target);
		}
		for (Buffer buffer : buffers)
		{
			test.device.destroy(buffer);
		}
		test.device.destroy(fence);
		renderer.Destroy(test.device);
		scene.Destroy(test.device);
	}

	void Wait()
	{
		test.device.wait({fence, frame}, UINT64_MAX);
	}

	bool Resize(const Step &step)
	{
		return renderer.Resize(test.device, step.extent, step.settings, &scene.Positions()).has_value();
	}

	// Records and submits one frame, without waiting for it. `before` records what the frame does first.
	template <class Before>
	Pending Submit(const Step &step, Before before)
	{
		Device        &device = test.device;
		const Extent2D extent = step.extent;
		const Texture  target = device.createTexture({.format = renderer::kColorFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
		targets.push_back(target);
		Pending pending{.rowPitch = (extent.width * 4 + 255) / 256 * 256, .extent = extent};
		pending.image = device.createBuffer({.size = uint64_t(pending.rowPitch) * extent.height, .memory = Memory::Readback, .label = "image"}).value();
		buffers.push_back(pending.image);

		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		before(list);
		renderer::RecordSplats(device, list, renderer, scene, CameraFor(step.view, extent), target, extent, step.settings);
		const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier(std::array{kComputeToCopy}, {}, toCopy);
		list.copyTextureToBuffer(target, {.extent = {extent.width, extent.height, 1}}, pending.image, {.rowPitch = pending.rowPitch});
		if (step.settings.technique != SplatTechnique::ComputeRaster)
		{
			pending.count = transfer->Readback(list, renderer.VisibleCount(), sizeof(uint32_t));
			pending.order = transfer->Readback(list, renderer.SortedValues(), scene.Count() * sizeof(uint32_t));
		}
		msplat::rojo::test::Submit(device, list, fence, ++frame);
		return pending;
	}
	Pending Submit(const Step &step)
	{
		return Submit(step, [](CommandList &) {});
	}

	// After Wait.
	Drawn Collect(const Pending &pending)
	{
		Drawn       drawn;
		const auto *pixels = reinterpret_cast<const uint8_t *>(test.device.cpuPointer(pending.image));
		for (uint32_t y = 0; y < pending.extent.height; ++y)
		{
			drawn.image.insert(drawn.image.end(), pixels + size_t(y) * pending.rowPitch, pixels + size_t(y) * pending.rowPitch + pending.extent.width * 4);
		}
		if (pending.count.bits != 0)
		{
			drawn.count = transfer->Read<uint32_t>(pending.count, 1)[0];
			drawn.order = transfer->Read<uint32_t>(pending.order, std::min(drawn.count, scene.Count()));
		}
		return drawn;
	}

	// One whole frame. Resize must succeed.
	Drawn Draw(const Step &step)
	{
		if (!Resize(step))
		{
			std::cerr << "Resize failed" << std::endl;
			return {};
		}
		const Pending pending = Submit(step);
		Wait();
		return Collect(pending);
	}
};

// Whether `order` holds every splat once.
bool IsPermutation(const std::vector<uint32_t> &order, uint32_t count)
{
	std::vector<bool> seen(count, false);
	for (uint32_t index : order)
	{
		if (index >= count || seen[index])
		{
			std::cerr << "index " << index << " is out of range or repeated" << std::endl;
			return false;
		}
		seen[index] = true;
	}
	if (order.size() != count)
	{
		std::cerr << order.size() << " indices for " << count << " splats" << std::endl;
		return false;
	}
	return true;
}

// The number of places where a splat comes before one that is farther from the camera of `view`.
size_t OutOfOrder(const std::vector<uint32_t> &order, const SplatPositions &positions, const View &view)
{
	const math::mat4 matrix = CameraFor(view, kSmall).GetViewMatrix();
	size_t           wrong  = 0;
	for (size_t i = 1; i < order.size(); ++i)
	{
		// Ascending view-space z is farthest first
		const float previous = msplat::engine::ComputeViewSpaceDepth(positions[order[i - 1]], matrix);
		const float current  = msplat::engine::ComputeViewSpaceDepth(positions[order[i]], matrix);
		wrong += current < previous - 1e-5f;
	}
	return wrong;
}

int LargestDifference(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
	if (a.size() != b.size())
	{
		return 256;
	}
	int largest = 0;
	for (size_t i = 0; i < a.size(); ++i)
	{
		largest = std::max(largest, std::abs(int(a[i]) - int(b[i])));
	}
	return largest;
}

}        // namespace

ROJO_TEST(CpuSortPositionsAreInWorldSpaceAndFinite)
{
	msplat::engine::SplatSoA splats = Cloud(3);
	splats.posX[1]                  = std::numeric_limits<float>::quiet_NaN();
	splats.posY[2]                  = std::numeric_limits<float>::infinity();

	TestDevice test;
	ROJO_ASSERT(test.valid);
	auto scene = SplatScene::Create(test.device, splats, Model());
	ROJO_ASSERT(scene.has_value());
	const SplatPositions &positions = scene->Positions();
	ROJO_ASSERT_EQ(size_t(3), positions.size());

	// Model() turns by 0.8 about y and moves by (0.2, -0.1, 0.15)
	const float      c = std::cos(0.8f), s = std::sin(0.8f);
	const math::vec3 expected(c * splats.posX[0] + s * splats.posZ[0] + 0.2f, splats.posY[0] - 0.1f, -s * splats.posX[0] + c * splats.posZ[0] + 0.15f);
	ROJO_ASSERT(math::Length(positions[0] - expected) < 1e-6f);
	ROJO_ASSERT(positions[1] == math::vec3(0.0f) && positions[2] == math::vec3(0.0f));
	scene->Destroy(test.device);
	return true;
}

namespace
{

// Whether a waiting frame of `turned` leaves `expected` in the order buffer, after a frame of `view` that left a
// sort of `view` running.
bool TurnsRound(const SplatPositions &positions, const math::mat4 &view, const math::mat4 &turned, const std::vector<uint32_t> &expected)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device  &device = test.device;
	auto     sort   = msplat::rojo::CpuSort::Create(device, positions);
	Fence    fence  = device.createFence(0, "huge").value();
	Transfer transfer(device);
	ROJO_ASSERT(sort.has_value());

	device.beginFrame();
	CommandList first = device.acquireCommandList(QueueType::Graphics, "first");
	sort->Record(device, first, view, false);
	Submit(device, first, fence, 1);
	device.wait({fence, 1}, UINT64_MAX);
	// Long enough for that sort to be done, so that its result is the next one there is
	std::this_thread::sleep_for(std::chrono::milliseconds(50));

	device.beginFrame();
	CommandList second = device.acquireCommandList(QueueType::Graphics, "second");
	second.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyRead | Access::CopyWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}});
	sort->Record(device, second, turned, true);
	const Buffer order = transfer.Readback(second, sort->Order(), positions.size() * sizeof(uint32_t));
	Submit(device, second, fence, 2);
	device.wait({fence, 2}, UINT64_MAX);
	bool ok = true;
#ifndef MSPLAT_ROJO_NULL
	const std::vector<uint32_t> actual = transfer.Read<uint32_t>(order, positions.size());
	ok                                 = actual == expected;
	if (!ok)
	{
		std::cerr << "order:";
		for (uint32_t index : actual)
		{
			std::cerr << " " << index;
		}
		std::cerr << std::endl;
	}
#endif
	sort->Destroy(device);
	device.destroy(fence);
	return ok;
}

}        // namespace

// The terms of these depths add up to more than the largest float.
ROJO_TEST(CpuSortChecksTheOrderOfHugePositions)
{
	// The depth is z, and then -z
	math::mat4 view   = math::Identity();
	math::mat4 turned = view;
	turned[2][2]      = -1.0f;
	const SplatPositions far{{0.0f, 0.0f, 2e38f}, {0.0f, 0.0f, -2e38f}};
	ROJO_ASSERT(TurnsRound(far, view, turned, {0, 1}));

	// Depths of plus and minus infinity: two terms of one sign
	view[0][2] = view[2][2] = 0.7f;
	turned                  = view;
	turned[0][2] = turned[2][2] = -0.7f;
	const SplatPositions farther{{3e38f, 0.0f, 3e38f}, {0.0f, 0.0f, 0.0f}, {-3e38f, 0.0f, -3e38f}};
	ROJO_ASSERT(TurnsRound(farther, view, turned, {0, 1, 2}));
	ROJO_ASSERT(TurnsRound(farther, turned, view, {2, 1, 0}));
	return true;
}

// The frames of the compute rasterizer leave the CPU's order behind, so the first frame back waits for one.
ROJO_TEST(CpuSortWaitsAfterTheComputeRasterizer)
{
	Harness harness(Cloud(3000));
	ROJO_ASSERT(harness.valid);
	harness.Draw({kViews[0], kSmall, Cpu(false)});
	harness.Draw({kViews[1], kSmall, {.technique = SplatTechnique::ComputeRaster}});
	const Drawn back = harness.Draw({kViews[3], kSmall, Cpu(false)});
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(IsPermutation(back.order, 3000));
	ROJO_ASSERT_EQ(size_t(0), OutOfOrder(back.order, harness.scene.Positions(), kViews[3]));
#endif
	return true;
}

// Counts on both sides of the precompute pass's groups, and of the CPU sorter's threading threshold.
ROJO_TEST(CpuSortDrawsEverySplatFarthestFirst)
{
	for (uint32_t count : {1u, 257u, 40000u})
	{
		Harness harness(Cloud(count));
		ROJO_ASSERT(harness.valid);
		for (const View &view : {kViews[1], kViews[5], kViews[3]})
		{
			const Drawn drawn = harness.Draw({view, kSmall, Cpu()});
#ifndef MSPLAT_ROJO_NULL
			ROJO_ASSERT_EQ(count, drawn.count);
			ROJO_ASSERT(IsPermutation(drawn.order, count));
			ROJO_ASSERT_EQ(size_t(0), OutOfOrder(drawn.order, harness.scene.Positions(), view));
#endif
		}
	}
	return true;
}

// The culling chunks of the CPU sort are over all splats and those of the GPU sort over the visible ones, so
// a saturated pixel stops at another splat. Each loses less than the threshold of 0.01, under 3 steps of 255.
ROJO_TEST(CpuSortDrawsTheImageOfTheGpuSort)
{
	Harness harness(Cloud(3000));
	ROJO_ASSERT(harness.valid);
	for (const auto &[technique, bound] : {std::pair{SplatTechnique::Hardware, 0}, std::pair{SplatTechnique::TransmittanceCulling, 3}})
	{
		std::vector<uint8_t> previous;
		for (const View &view : kViews)
		{
			SplatSettings gpu{.technique = technique};
			const Drawn   expected = harness.Draw({view, kWide, gpu});
			const Drawn   actual   = harness.Draw({view, kWide, Cpu(true, technique)});
#ifndef MSPLAT_ROJO_NULL
			ROJO_ASSERT(expected.image != previous);
			const int difference = LargestDifference(expected.image, actual.image);
			if (difference > bound)
			{
				std::cerr << "technique " << int(technique) << ": the images differ by " << difference << std::endl;
				return false;
			}
			previous = expected.image;
#endif
		}
	}
	return true;
}

// Frames that overlap on the queue, while the camera, the size, the sort and the technique change.
ROJO_TEST(CpuSortOverlappingFramesDrawTheirOwnOrder)
{
	const auto technique = [](SplatTechnique t) { return SplatSettings{.technique = t}; };

	const std::vector<Step> steps{
	    {kViews[0], kSmall, Cpu()},
	    {kViews[1], kSmall, Cpu()},
	    {kViews[2], kSmall, Cpu()},
	    {kViews[3], kWide, Cpu()},
	    {kViews[4], kWide, {}},
	    {kViews[0], kWide, Cpu()},
	    {kViews[1], kWide, Cpu(true, SplatTechnique::TransmittanceCulling)},
	    {kViews[2], kSmall, Cpu(true, SplatTechnique::TransmittanceCulling)},
	    {kViews[3], kSmall, technique(SplatTechnique::ComputeRaster)},
	    {kViews[4], kSmall, Cpu()},
	    {kViews[5], kSmall, technique(SplatTechnique::TransmittanceCulling)},
	    {kViews[0], kSmall, Cpu()},
	    {kViews[1], kSmall, {}},
	    {kViews[2], kSmall, Cpu()},
	};

	const msplat::engine::SplatSoA cloud = Cloud(3000);
	std::vector<Drawn>             alone;
	for (const Step &step : steps)
	{
		Harness harness(cloud);
		ROJO_ASSERT(harness.valid);
		alone.push_back(harness.Draw(step));
	}

	for (uint32_t framesInFlight : {2u, 3u})
	{
		Harness harness(cloud, framesInFlight);
		ROJO_ASSERT(harness.valid);
		std::vector<Harness::Pending> pending;
		for (const Step &step : steps)
		{
			ROJO_ASSERT(harness.Resize(step));
			pending.push_back(harness.Submit(step));
		}
		harness.Wait();
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < steps.size(); ++i)
		{
			const Drawn drawn = harness.Collect(pending[i]);
			// A frame left over from the step before must not pass for this one
			ROJO_ASSERT(i == 0 || alone[i].image != alone[i - 1].image);
			const int difference = LargestDifference(alone[i].image, drawn.image);
			// The GPU sort's indices are of compacted records, whose places differ from run to run
			const bool order = steps[i].settings.sort == SortDevice::Cpu && steps[i].settings.technique != SplatTechnique::ComputeRaster && drawn.order != alone[i].order;
			if (difference != 0 || drawn.count != alone[i].count || order)
			{
				std::cerr << "frame " << i << " with " << framesInFlight << " in flight differs from a frame alone, by up to " << difference << std::endl;
				return false;
			}
		}
#endif
	}
	return true;
}

// The GPU is kept busy while all the frames in flight are recorded, so none has copied its order when the last
// one writes. Each must still get its own.
ROJO_TEST(CpuSortKeepsTheOrderOfEveryFrameInFlight)
{
	constexpr uint32_t kBusyBytes  = 64 << 20;
	constexpr int      kBusyCopies = 300;

	for (uint32_t framesInFlight : {2u, 3u})
	{
		Harness harness(Cloud(3000), framesInFlight);
		ROJO_ASSERT(harness.valid);
		Device      &device = harness.test.device;
		const Buffer from   = device.createBuffer({.size = kBusyBytes, .usage = BufferUsage::ShaderWrite, .label = "busy"}).value();
		const Buffer to     = device.createBuffer({.size = kBusyBytes, .usage = BufferUsage::ShaderWrite, .label = "busy"}).value();
		harness.buffers.push_back(from);
		harness.buffers.push_back(to);

		std::vector<Harness::Pending> pending;
		for (uint32_t i = 0; i < framesInFlight; ++i)
		{
			const Step step{kViews[i], kSmall, Cpu()};
			ROJO_ASSERT(harness.Resize(step));
			pending.push_back(harness.Submit(step, [&](CommandList &list) {
				for (int copy = 0; i == 0 && copy < kBusyCopies; ++copy)
				{
					list.copyBuffer(from, 0, to, 0, kBusyBytes);
					list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}});
				}
			}));
		}
		harness.Wait();
#ifndef MSPLAT_ROJO_NULL
		for (uint32_t i = 0; i < framesInFlight; ++i)
		{
			const Drawn drawn = harness.Collect(pending[i]);
			ROJO_ASSERT(IsPermutation(drawn.order, 3000));
			ROJO_ASSERT_EQ(size_t(0), OutOfOrder(drawn.order, harness.scene.Positions(), kViews[i]));
		}
#endif
	}
	return true;
}

// The sort asked for by the second frame is still running when the third one is recorded, so the sorter drops
// the third frame's request and finishes the second's first.
ROJO_TEST(CpuSortWaitsForTheOrderOfItsOwnCamera)
{
	Harness harness(Cloud(200000));
	ROJO_ASSERT(harness.valid);
	for (int round = 0; round < 4; ++round)
	{
		const Step first{kViews[0], kSmall, Cpu(false)};
		const Step second{kViews[3], kSmall, Cpu(false)};
		const Step third{kViews[1 + round % 2], kSmall, Cpu(true)};
		ROJO_ASSERT(harness.Resize(first));
		harness.Submit(first);
		ROJO_ASSERT(harness.Resize(second));
		harness.Submit(second);
		const Harness::Pending pending = harness.Submit(third);
		harness.Wait();
#ifndef MSPLAT_ROJO_NULL
		const Drawn drawn = harness.Collect(pending);
		ROJO_ASSERT(IsPermutation(drawn.order, 200000));
		ROJO_ASSERT_EQ(size_t(0), OutOfOrder(drawn.order, harness.scene.Positions(), third.view));
#endif
	}
	return true;
}

ROJO_TEST(CpuSortAsyncDrawsAPermutationAndCatchesUp)
{
	constexpr uint32_t kCount = 100000;
	Harness            harness(Cloud(kCount));
	ROJO_ASSERT(harness.valid);

	// There is no order to draw yet, so the first frame waits
	const Drawn first = harness.Draw({kViews[0], kSmall, Cpu(false)});
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(IsPermutation(first.order, kCount));
	ROJO_ASSERT_EQ(size_t(0), OutOfOrder(first.order, harness.scene.Positions(), kViews[0]));
#endif

	Step last{kViews[0], kSmall, Cpu(false)};
	for (const View &view : kViews)
	{
		last.view         = view;
		const Drawn drawn = harness.Draw(last);
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT(IsPermutation(drawn.order, kCount));
#endif
	}

	// The camera has stopped: the order becomes that of the last view
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
#ifndef MSPLAT_ROJO_NULL
	while (OutOfOrder(harness.Draw(last).order, harness.scene.Positions(), last.view) != 0)
	{
		ROJO_ASSERT(std::chrono::steady_clock::now() < deadline);
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
#endif

	// After the GPU sort the CPU's last order is of another time, so the first frame back waits
	harness.Draw({kViews[4], kSmall, {}});
	const Drawn back = harness.Draw({kViews[2], kSmall, Cpu(false)});
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(size_t(0), OutOfOrder(back.order, harness.scene.Positions(), kViews[2]));
#endif
	return true;
}

ROJO_TEST(CpuSortIsDestroyedWhileSorting)
{
	const msplat::engine::SplatSoA cloud = Cloud(200000);
	for (int round = 0; round < 3; ++round)
	{
		Harness harness(cloud);
		ROJO_ASSERT(harness.valid);
		const Step step{kViews[0], kSmall, Cpu(false)};
		ROJO_ASSERT(harness.Resize(step));
		harness.Submit(step);
		ROJO_ASSERT(harness.Resize(step));
		harness.Submit(step);        // Leaves a sort running
	}
	return true;
}

ROJO_TEST(CpuSortTakesNoSplats)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device       &device   = test.device;
	SplatRenderer renderer = SplatRenderer::Create(device, 16, renderer::kColorFormat).value();
	Fence         fence    = device.createFence(0, "empty").value();

	const SplatPositions            positions;
	const msplat::rojo::SplatFrame  frame = msplat::rojo::MakeSplatFrame(math::Identity(), math::Identity(), math::vec3(0.0f), kSmall);
	Buffer                          input = device.createBuffer({.size = 64, .label = "no splats"}).value();
	const msplat::rojo::SplatInputs inputs{.positions = device.address(input), .covariances = device.address(input), .colors = device.address(input), .meshIndices = device.address(input), .modelMatrices = device.address(input)};
	for (uint64_t value = 1; value <= 2; ++value)
	{
		ROJO_ASSERT(renderer.Resize(device, kSmall, Cpu(value == 1), &positions).has_value());
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "empty");
		renderer.Prepare(device, list, inputs, frame, Cpu(value == 1));
		Transfer transfer(device);
		list.barrier(std::array{kComputeToCopy});
		const Buffer count = transfer.Readback(list, renderer.VisibleCount(), sizeof(uint32_t));
		Submit(device, list, fence, value);
		device.wait({fence, value}, UINT64_MAX);
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(uint32_t(0), transfer.Read<uint32_t>(count, 1)[0]);
#endif
	}
	device.destroy(input);
	device.destroy(fence);
	renderer.Destroy(device);
	return true;
}

ROJO_TEST(CpuSortNeedsThePositions)
{
	Harness harness(Cloud(100));
	ROJO_ASSERT(harness.valid);
	Device &device = harness.test.device;

	const Result<void> none = harness.renderer.Resize(device, kSmall, Cpu());
	ROJO_ASSERT(!none.has_value() && none.error().category == ErrorCategory::Unsupported);
	const SplatPositions tooMany(101, math::vec3(0.0f));
	ROJO_ASSERT(!harness.renderer.Resize(device, kSmall, Cpu(), &tooMany).has_value());
	// Not needed by the GPU sort, nor by the compute rasterizer
	ROJO_ASSERT(harness.renderer.Resize(device, kSmall, {}).has_value());
	SplatSettings compute = Cpu();
	compute.technique     = SplatTechnique::ComputeRaster;
	ROJO_ASSERT(harness.renderer.Resize(device, kSmall, compute).has_value());

	const Drawn drawn = harness.Draw({kViews[0], kSmall, Cpu()});
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(uint32_t(100), drawn.count);
#endif
	return true;
}

// A new method or variant makes a new sorter, and nothing else does.
ROJO_TEST(SortMethodAndVariantTakeEffect)
{
	using Method  = RadixSorter::SortMethod;
	using Variant = RadixSorter::ShaderVariant;

	Harness harness(Cloud(3000));
	ROJO_ASSERT(harness.valid);
	const Drawn expected = harness.Draw({kViews[1], kSmall, {}});

	// The pipelines a sorter has: 7 with a prescan, 4 with an integrated scan
	const auto change = [&](SplatSettings settings, uint64_t created) {
		const uint64_t before = harness.test.device.counters().pipelinesCreated;
		const Drawn    drawn  = harness.Draw({kViews[1], kSmall, settings});
		const uint64_t after  = harness.test.device.counters().pipelinesCreated;
		if (after - before != created)
		{
			std::cerr << "method " << int(settings.sortMethod) << ", variant " << int(settings.sortVariant) << ": " << after - before << " pipelines, not " << created << std::endl;
			return false;
		}
#ifndef MSPLAT_ROJO_NULL
		if (drawn.image != expected.image || drawn.count != expected.count)
		{
			std::cerr << "another picture with method " << int(settings.sortMethod) << ", variant " << int(settings.sortVariant) << std::endl;
			return false;
		}
#endif
		return true;
	};
	ROJO_ASSERT(change({}, 0));
	ROJO_ASSERT(change({.sortMethod = Method::IntegratedScan}, 4));
	ROJO_ASSERT(change({.sortMethod = Method::IntegratedScan}, 0));
	ROJO_ASSERT(change({.sortMethod = Method::IntegratedScan, .sortVariant = Variant::SubgroupOptimized}, 4));
	ROJO_ASSERT(change({.sortVariant = Variant::SubgroupOptimized}, 7));
	// The CPU sort and the compute rasterizer leave the GPU sorter alone. The rasterizer makes its own
	// pipelines on its first Resize, so that comes before counting.
	ROJO_ASSERT(harness.Resize({kViews[1], kSmall, {.technique = SplatTechnique::ComputeRaster}}));
	const uint64_t before = harness.test.device.counters().pipelinesCreated;
	SplatSettings  cpu    = Cpu();
	cpu.sortMethod        = Method::IntegratedScan;
	ROJO_ASSERT(harness.Resize({kViews[1], kSmall, cpu}));
	ROJO_ASSERT(harness.Resize({kViews[1], kSmall, {.technique = SplatTechnique::ComputeRaster, .sortMethod = Method::IntegratedScan}}));
	ROJO_ASSERT_EQ(before, harness.test.device.counters().pipelinesCreated);
	ROJO_ASSERT(change({}, 7));
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// Fills the device's buffer table, so that the next buffer cannot be made. Only the null backend's buffers are
// cheap enough for that.
ROJO_TEST(SortChangesThatFailKeepWhatThereWas)
{
	msplat::engine::SplatSoA cloud = Cloud(100);
	Harness                  harness(cloud);
	ROJO_ASSERT(harness.valid);
	Device &device = harness.test.device;
	harness.Draw({kViews[0], kSmall, {}});
	const Buffer values = harness.renderer.SortedValues();

	std::vector<Buffer> filled;
	for (;;)
	{
		const Result<Buffer> buffer = device.createBuffer({.size = 4, .label = "filler"});
		if (!buffer)
		{
			break;
		}
		filled.push_back(*buffer);
	}

	const SplatSettings integrated{.sortMethod = RadixSorter::SortMethod::IntegratedScan};
	ROJO_ASSERT(!harness.renderer.Resize(device, kSmall, integrated, &harness.scene.Positions()).has_value());
	ROJO_ASSERT(!harness.renderer.Resize(device, kSmall, Cpu(), &harness.scene.Positions()).has_value());
	ROJO_ASSERT(harness.renderer.SortedValues() == values);

	for (Buffer buffer : filled)
	{
		device.destroy(buffer);
	}
	GiveBackViews(device);

	// The same calls succeed now, and the sorter is replaced after all
	const uint64_t before = device.counters().pipelinesCreated;
	harness.Draw({kViews[0], kSmall, integrated});
	ROJO_ASSERT_EQ(before + 4, device.counters().pipelinesCreated);
	ROJO_ASSERT(!(harness.renderer.SortedValues() == values));
	harness.Draw({kViews[0], kSmall, Cpu()});
	return true;
}
#endif
