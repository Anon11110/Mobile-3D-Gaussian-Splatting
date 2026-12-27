#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <msplat/core/containers/vector.h>
#include <msplat/core/math/math.h>
#include <msplat/engine/sorting/cpu_splat_sorter.h>
#include <optional>
#include <rojoRHI/RHI.h>
#include <span>

namespace msplat::rojo
{

// World-space splat centres, one per splat, all finite.
using SplatPositions = container::vector<math::vec3>;

// The latest times of a CpuSort, on the CPU.
struct CpuSortTimes
{
	double sortMs = 0.0;        // From asking the worker thread for an order to getting one
	double copyMs = 0.0;        // Writing that order into the upload buffer
};

// Sorts splats on a worker thread and keeps the latest order in a GPU buffer of uint splat indices, farthest
// first. The sort is asynchronous: a frame may draw the order of an earlier camera.
class CpuSort
{
  public:
	// `positions` is kept until Destroy. Only Record reads it, on the thread that calls it, and the sort thread
	// works on a copy that Record hands over. So its values may change between calls, but not its size.
	static rojoRHI::Result<CpuSort> Create(rojoRHI::Device &device, const SplatPositions &positions);
	void                            Destroy(rojoRHI::Device &device);

	bool Created() const
	{
		return m_positions != nullptr;
	}

	// Records the copy of a new order into Order() if there is one, and asks for the order of `view`. With
	// `wait`, or while there is no current order, blocks until it has the order of `view`.
	// At most once per device frame. The caller orders the copy after earlier reads of Order() and earlier
	// copies into it; Record makes it visible to vertex shader and copy reads.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, const math::mat4 &view, bool wait);

	// The order in Order() is out of date, so the next Record waits for a new one.
	void Invalidate()
	{
		m_current = false;
		m_asked.reset();
	}

	rojoRHI::Buffer Order() const
	{
		return m_order;
	}

	// Zero until a first order has come.
	CpuSortTimes Times() const
	{
		return m_times;
	}
	// Total GPU buffer bytes currently allocated (upload ring + device order buffer).
	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}

  private:
	std::span<const uint32_t> WaitForOrder(const math::mat4 &view);
	void                      Request(const math::mat4 &view);
	// The sorter's new order, or nothing
	std::span<const uint32_t> TakeOrder();

	const SplatPositions                   *m_positions = nullptr;
	std::unique_ptr<engine::CpuSplatSorter> m_sorter;        // Null without splats
	rojoRHI::Buffer                         m_upload;        // A ring of orders, written by the CPU
	rojoRHI::Buffer                         m_order;
	uint64_t                                m_gpuBytes = 0;
	CpuSortTimes                            m_times;
	// When the order that is awaited was first asked for
	std::optional<std::chrono::steady_clock::time_point> m_asked;
	uint32_t                                             m_slot    = 0;
	bool                                                 m_current = false;
};

}        // namespace msplat::rojo
