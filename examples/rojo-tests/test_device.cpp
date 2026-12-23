#include "RojoShaders.h"
#include "test_framework.h"
#include <array>
#include <cstring>
#include <rojoRHI/RHI.h>

using namespace rojoRHI;

namespace
{

// Owns a validating device for one test; the tests create few enough objects to destroy by hand.
struct TestDevice
{
	Device device;
	bool   valid = false;

	TestDevice()
	{
		Result<Device> created = createDevice({.validation = kValidation, .label = "rojo-tests"});
		if (!created)
		{
			std::cerr << "createDevice: " << created.error().message << std::endl;
			return;
		}
		device = *created;
		valid  = true;
	}
	~TestDevice()
	{
		if (valid)
		{
			destroyDevice(device);
		}
	}

#ifdef NDEBUG
	static constexpr bool kValidation = false;
#else
	static constexpr bool kValidation = true;
#endif
};

// Submits one graphics list and waits for it.
void SubmitAndWait(Device &device, CommandList &list, Fence fence)
{
	list.end();
	const std::array signal{FenceValue{fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.endFrame();
	device.wait({fence, 1}, UINT64_MAX);
}

// Matches SquaresRoot in shaders/slang/TestSquares.slang.
struct alignas(16) SquaresRoot
{
	Addr     values;
	uint32_t count;
	uint32_t pad = 0;
};
static_assert(sizeof(SquaresRoot) == 16);

}        // namespace

RHI_TEST(ComputeShaderWritesBuffer)
{
	constexpr uint32_t kCount = 1000;
	constexpr uint64_t kBytes = kCount * sizeof(uint32_t);

	TestDevice test;
	RHI_ASSERT(test.valid);
	Device &device = test.device;

	auto library = device.loadShaderLibrary(embedded::kTestSquaresLibrary, "squares");
	RHI_ASSERT(library.has_value());
	auto pipeline = device.createPipeline(ComputePipelineDesc{.compute = {*library, "squares"}, .label = "squares"});
	RHI_ASSERT(pipeline.has_value());
	auto values = device.createBuffer({.size = kBytes, .usage = BufferUsage::ShaderWrite, .label = "values"});
	RHI_ASSERT(values.has_value());
	auto readback = device.createBuffer({.size = kBytes, .memory = Memory::Readback, .label = "readback"});
	RHI_ASSERT(readback.has_value());
	auto fence = device.createFence(0, "done");
	RHI_ASSERT(fence.has_value());

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "squares");
	list.setPipeline(*pipeline);
	list.pushRoot(SquaresRoot{.values = device.address(*values), .count = kCount});
	list.dispatch((kCount + 63) / 64, 1, 1);
	const std::array toCopy{BufferBarrier{.buffer = *values, .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead}};
	list.barrier({}, toCopy);
	list.copyBuffer(*values, 0, *readback, 0, kBytes);
	SubmitAndWait(device, list, *fence);

#ifndef MSPLAT_ROJO_NULL
	std::array<uint32_t, kCount> output;
	std::memcpy(output.data(), device.cpuPointer(*readback), kBytes);
	for (uint32_t i = 0; i < kCount; ++i)
	{
		RHI_ASSERT_EQ(i * i, output[i]);
	}
#endif

	device.destroy(*fence);
	device.destroy(*readback);
	device.destroy(*values);
	device.destroy(*pipeline);
	device.destroy(*library);
	return true;
}

RHI_TEST(RenderPassClearsTexture)
{
	constexpr uint32_t kSize     = 64;        // 256-byte rows, the copy pitch alignment
	constexpr uint32_t kRowPitch = kSize * 4;

	TestDevice test;
	RHI_ASSERT(test.valid);
	Device &device = test.device;

	auto target = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "target"});
	RHI_ASSERT(target.has_value());
	auto readback = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "readback"});
	RHI_ASSERT(readback.has_value());
	auto fence = device.createFence(0, "done");
	RHI_ASSERT(fence.has_value());

	device.beginFrame();
	CommandList      list = device.acquireCommandList(QueueType::Graphics, "clear");
	const std::array toTarget{TextureBarrier{.texture = *target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);
	const std::array colors{ColorAttachment{.texture = *target, .load = LoadOp::Clear, .clear = {1.0f, 0.0f, 0.2f, 1.0f}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, kSize, kSize}, .label = "clear"});
	list.endRenderPass();
	const std::array toCopy{TextureBarrier{.texture = *target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(*target, {.extent = {kSize, kSize, 1}}, *readback, {.rowPitch = kRowPitch});
	SubmitAndWait(device, list, *fence);

#ifndef MSPLAT_ROJO_NULL
	const auto *pixels = reinterpret_cast<const uint8_t *>(device.cpuPointer(*readback));
	for (uint32_t i = 0; i < kSize * kSize; ++i)
	{
		RHI_ASSERT_EQ(255, int(pixels[i * 4 + 0]));
		RHI_ASSERT_EQ(0, int(pixels[i * 4 + 1]));
		RHI_ASSERT_EQ(51, int(pixels[i * 4 + 2]));
		RHI_ASSERT_EQ(255, int(pixels[i * 4 + 3]));
	}
#endif

	device.destroy(*fence);
	device.destroy(*readback);
	device.destroy(*target);
	return true;
}
