#pragma once

#include "test_framework.h"
#include <array>
#include <cstring>
#include <rojoRHI/RHI.h>
#include <span>
#include <vector>

namespace msplat::rojo::test
{

// While pipelines are recorded, Metal does not cache the compiled shaders, and the tests, which create the same passes
// many times, compile them each time. Direct3D 12 and Vulkan reuse the recorded ones.
#ifdef __APPLE__
inline constexpr bool kRecordPipelines = false;
#else
inline constexpr bool kRecordPipelines = true;
#endif

// Owns a validating device for one test; the tests create few enough objects to destroy by hand.
struct TestDevice
{
	rojoRHI::Device device;
	bool            valid = false;

	explicit TestDevice(uint32_t framesInFlight = 3, bool scopeTimings = false, bool validation = kValidation)
	{
		rojoRHI::Result<rojoRHI::Device> created = rojoRHI::createDevice({.validation = validation, .scopeTimings = scopeTimings, .framesInFlight = framesInFlight, .label = "rojo-tests", .pipelineCacheData = kRecordPipelines});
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
			rojoRHI::destroyDevice(device);
		}
	}

#ifdef NDEBUG
	static constexpr bool kValidation = false;
#else
	static constexpr bool kValidation = true;
#endif
};

// Whether Counters::gpuAllocations counts every buffer. On Vulkan small ones share an allocation.
#ifdef MSPLAT_ROJO_VULKAN
inline constexpr bool kCountsEveryBuffer = false;
#else
inline constexpr bool kCountsEveryBuffer = true;
#endif

// Whether a device made with scope timings must report them. Only a Vulkan device may be unable to.
inline bool TimesScopes(const rojoRHI::Device &device)
{
#ifdef MSPLAT_ROJO_VULKAN
	return device.capabilities().scopeTimings;
#else
	return true;
#endif
}

// Submits one graphics list, which signals `value` on `fence`, and ends the frame.
inline void Submit(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Fence fence, uint64_t value)
{
	list.end();
	const std::array signal{rojoRHI::FenceValue{fence, value}};
	device.queue(rojoRHI::QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.endFrame();
}

// Submits the only list on a new fence and waits for it.
inline void SubmitAndWait(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Fence fence)
{
	Submit(device, list, fence, 1);
	device.wait({fence, 1}, UINT64_MAX);
}

// Moves small amounts of test data in and out of GPU buffers, and destroys what it created.
class Transfer
{
  public:
	explicit Transfer(rojoRHI::Device &device) :
	    m_device(device)
	{}
	Transfer(const Transfer &)            = delete;
	Transfer &operator=(const Transfer &) = delete;
	~Transfer()
	{
		for (rojoRHI::Buffer buffer : m_buffers)
		{
			m_device.destroy(buffer);
		}
	}

	// Records a copy of `data` to the start of `dst`.
	template <class T>
	void Upload(rojoRHI::CommandList &list, std::span<const T> data, rojoRHI::Buffer dst)
	{
		if (data.empty())
		{
			return;
		}
		rojoRHI::Buffer staging = Create(data.size_bytes(), rojoRHI::Memory::Upload);
		std::memcpy(m_device.cpuPointer(staging), data.data(), data.size_bytes());
		list.copyBuffer(staging, 0, dst, 0, data.size_bytes());
	}

	// Records a copy of the first `size` bytes of `src`; read the result after the list completes.
	rojoRHI::Buffer Readback(rojoRHI::CommandList &list, rojoRHI::Buffer src, uint64_t size)
	{
		rojoRHI::Buffer readback = Create(size, rojoRHI::Memory::Readback);
		list.copyBuffer(src, 0, readback, 0, size);
		return readback;
	}

	template <class T>
	std::vector<T> Read(rojoRHI::Buffer readback, size_t count)
	{
		std::vector<T> result(count);
		std::memcpy(result.data(), m_device.cpuPointer(readback), count * sizeof(T));
		return result;
	}

  private:
	rojoRHI::Buffer Create(uint64_t size, rojoRHI::Memory memory)
	{
		m_buffers.push_back(m_device.createBuffer({.size = size, .memory = memory, .label = "transfer"}).value());
		return m_buffers.back();
	}

	rojoRHI::Device             &m_device;
	std::vector<rojoRHI::Buffer> m_buffers;
};

// Releases the ranges and runs frames until their slots, and those of destroyed views, are free again. Call
// with no frame open, which beginFrame checks.
inline void GiveBackViews(rojoRHI::Device &device, std::span<const rojoRHI::IndexRange> taken = {})
{
	for (rojoRHI::IndexRange range : taken)
	{
		device.release(range);
	}
	for (int frame = 0; frame < 4; ++frame)
	{
		device.beginFrame();
		device.endFrame();
	}
}

// Reserves every free slot of the view heap, so that the next Device::createView fails: an allocation failure
// that uses up no memory.
inline std::vector<rojoRHI::IndexRange> TakeViews(rojoRHI::Device &device)
{
	GiveBackViews(device);
	std::vector<rojoRHI::IndexRange> taken;
	for (uint32_t count = device.capabilities().maxViews; count > 0; count /= 2)
	{
		for (auto range = device.reserveViews(count); range; range = device.reserveViews(count))
		{
			taken.push_back(*range);
		}
	}
	return taken;
}

// Fills the buffer table, so that the next Device::createBuffer fails. For the null backend, whose buffers on the
// GPU hold no memory. The table holds 4 million, too many for the validation tracker to follow quickly, so the
// device should be without it.
class BufferTable
{
  public:
	explicit BufferTable(rojoRHI::Device &device) :
	    m_device(device)
	{}

	// Returns how many it made.
	size_t Fill()
	{
		size_t made = 0;
		while (auto buffer = m_device.createBuffer({.size = 4, .usage = rojoRHI::BufferUsage::ShaderWrite, .label = "filler"}))
		{
			m_fillers.push_back(*buffer);
			++made;
		}
		return made;
	}

	void GiveBack(size_t count)
	{
		for (size_t i = 0; i < count; ++i)
		{
			m_device.destroy(m_fillers.back());
			m_fillers.pop_back();
		}
		GiveBackViews(m_device);        // Runs the frames that free the slots
	}

	size_t Size() const
	{
		return m_fillers.size();
	}

  private:
	rojoRHI::Device             &m_device;
	std::vector<rojoRHI::Buffer> m_fillers;
};

inline constexpr rojoRHI::GlobalBarrier kCopyToCompute{
    .srcStage = rojoRHI::Stage::Copy, .srcAccess = rojoRHI::Access::CopyWrite, .dstStage = rojoRHI::Stage::ComputeShader, .dstAccess = rojoRHI::Access::ShaderRead | rojoRHI::Access::ShaderWrite};
inline constexpr rojoRHI::GlobalBarrier kComputeToCopy{
    .srcStage = rojoRHI::Stage::ComputeShader, .srcAccess = rojoRHI::Access::ShaderWrite, .dstStage = rojoRHI::Stage::Copy, .dstAccess = rojoRHI::Access::CopyRead};

}        // namespace msplat::rojo::test
