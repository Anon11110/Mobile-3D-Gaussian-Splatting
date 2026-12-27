#include "cpu_sort.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <format>
#include <limits>
#include <msplat/engine/splat/splat_math.h>
#include <thread>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// A new order is written into the next slot of the upload ring, and only the frame that writes a slot copies
// from it. A slot comes round again after kRingSize writes, so at least kRingSize frames later, one write per
// frame at most. beginFrame has by then waited for every frame framesInFlight or more back (RojoRHI's
// 02-device.md, "Frames and deferred work"; 10-queues-and-frames.md, "Frame pacing"), and framesInFlight is at
// most 3 (VU-rojo-device-0001).
constexpr uint32_t kRingSize = 3;

// Whether the depths under `view` never go down along `order`, so that it is farthest first. The sorter computes
// them with the same function. The tolerance covers a compiler that rounds the two differently: such an error
// grows with the terms that add up to the depth, which can be much larger than the depth itself.
// Terms of one sign can add up past float's range. Such an infinite depth counts as the largest float, so that the
// tolerance holds there too, and the terms' magnitudes are added in double, so that it stays finite.
bool IsFarthestFirst(std::span<const uint32_t> order, const SplatPositions &positions, const math::mat4 &view)
{
	constexpr double kTolerance = 1e-6;
	constexpr float  kLargest   = std::numeric_limits<float>::max();

	double previous          = -kLargest;
	double previousMagnitude = 0.0;
	for (uint32_t index : order)
	{
		const math::vec3 &position  = positions[index];
		const float       depth     = std::clamp(engine::ComputeViewSpaceDepth(position, view), -kLargest, kLargest);
		const double      magnitude = std::abs(double(view[0][2]) * position.x) + std::abs(double(view[1][2]) * position.y) + std::abs(double(view[2][2]) * position.z);
		if (depth < previous - kTolerance * (magnitude + previousMagnitude))
		{
			return false;
		}
		previous          = depth;
		previousMagnitude = magnitude;
	}
	return true;
}

double MillisecondsSince(std::chrono::steady_clock::time_point start)
{
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}        // namespace

Result<CpuSort> CpuSort::Create(Device &device, const SplatPositions &positions)
{
	CpuSort sort;
	sort.m_positions     = &positions;
	const uint64_t bytes = std::max<uint64_t>(positions.size(), 1) * sizeof(uint32_t);
	const auto     fail  = [&](const Error &error) {
		sort.Destroy(device);
		return std::unexpected(error);
	};

	Result<Buffer> upload = device.createBuffer({.size = kRingSize * bytes, .memory = Memory::Upload, .label = "CPU sort upload"});
	if (!upload)
	{
		return fail(upload.error());
	}
	sort.m_upload        = *upload;
	Result<Buffer> order = device.createBuffer({.size = bytes, .label = "CPU sort order"});
	if (!order)
	{
		return fail(order.error());
	}
	sort.m_order    = *order;
	sort.m_gpuBytes = (uint64_t(kRingSize) + 1u) * bytes;

	// The sorter never finishes a sort of nothing
	if (!positions.empty())
	{
		try
		{
			sort.m_sorter = std::make_unique<engine::CpuSplatSorter>(static_cast<uint32_t>(positions.size()));
		}
		catch (const std::exception &exception)
		{
			return fail(Error{ErrorCategory::OutOfMemory, std::format("CPU sort: {}", exception.what())});
		}
	}
	return sort;
}

void CpuSort::Destroy(Device &device)
{
	m_sorter.reset();        // Waits for a sort that is running
	for (Buffer buffer : {m_upload, m_order})
	{
		if (buffer.bits != 0)
		{
			device.destroy(buffer);
		}
	}
	*this = {};
}

// The sorter cannot say which request a result answers: it publishes one before it takes the next request, and
// drops a request while one is pending. So a result counts only if it is in order for `view` and the positions
// as they are now, and the request is repeated until one is. Once no other sort is pending the request is taken,
// with a copy of those positions, and its result passes, so this ends. A repeated request that is taken after all
// only sorts the same view again.
std::span<const uint32_t> CpuSort::WaitForOrder(const math::mat4 &view)
{
	for (;;)
	{
		// Empty without a new result. Stays valid until the next request.
		const std::span<const uint32_t> order = TakeOrder();
		if (!order.empty() && IsFarthestFirst(order, *m_positions, view))
		{
			return order;
		}
		Request(view);
		std::this_thread::sleep_for(std::chrono::microseconds(200));
	}
}

void CpuSort::Request(const math::mat4 &view)
{
	// The sorter drops a request while one is pending, so the time is that of the first
	if (!m_asked)
	{
		m_asked = std::chrono::steady_clock::now();
	}
	m_sorter->RequestSort(*m_positions, view);
}

std::span<const uint32_t> CpuSort::TakeOrder()
{
	const auto order = m_sorter->GetSortedIndices();
	if (!order.empty() && m_asked)
	{
		m_times.sortMs = MillisecondsSince(*m_asked);
		m_asked.reset();
	}
	return {order.data(), order.size()};
}

void CpuSort::Record(Device &device, CommandList &list, const math::mat4 &view, bool wait)
{
	assert(Created());
	if (!m_sorter)
	{
		return;
	}

	std::span<const uint32_t> order;
	if (wait || !m_current)
	{
		order = WaitForOrder(view);
	}
	else
	{
		order = TakeOrder();
	}

	if (!order.empty())
	{
		m_slot                = (m_slot + 1) % kRingSize;
		const uint64_t offset = m_slot * order.size_bytes();
		const auto     start  = std::chrono::steady_clock::now();
		std::memcpy(static_cast<std::byte *>(device.cpuPointer(m_upload)) + offset, order.data(), order.size_bytes());
		m_times.copyMs = MillisecondsSince(start);
		list.copyBuffer(m_upload, offset, m_order, 0, order.size_bytes());
		list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::VertexShader | Stage::Copy, .dstAccess = Access::ShaderRead | Access::CopyRead}});
		m_current = true;
	}
	// After the copy above: the sorter may overwrite the result from here on
	if (!wait)
	{
		Request(view);
	}
}

}        // namespace msplat::rojo
