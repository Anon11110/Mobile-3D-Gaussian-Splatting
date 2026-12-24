#include "test_framework.h"

#include <chrono>
#include <msplat/app/camera.h>
#include <msplat/core/log.h>
#include <msplat/core/math/math.h>
#include <msplat/engine/scene/scene.h>
#include <msplat/engine/sorting/cpu_splat_sorter.h>
#include <msplat/engine/sorting/splat_sort_backend.h>
#include <random>
#include <rhi/rhi.h>
#include <thread>
#include <vector>

namespace
{

constexpr uint32_t kSplatCount  = 5000;
constexpr auto     kSortTimeout = std::chrono::seconds(10);

// Splats in front of a camera at the origin looking down -Z, in no particular order.
msplat::container::vector<msplat::math::vec3> MakeSplatPositions()
{
	std::mt19937                          rng(1234);
	std::uniform_real_distribution<float> lateral(-10.0f, 10.0f);
	std::uniform_real_distribution<float> depth(-100.0f, -1.0f);

	msplat::container::vector<msplat::math::vec3> positions;
	for (uint32_t i = 0; i < kSplatCount; ++i)
	{
		positions.push_back(msplat::math::vec3(lateral(rng), lateral(rng), depth(rng)));
	}
	return positions;
}

// For a camera looking down -Z, a larger z is nearer.
bool IsInOrder(msplat::container::span<const uint32_t>              indices,
               const msplat::container::vector<msplat::math::vec3> &positions,
               bool                                                 near_to_far)
{
	if (indices.size() != positions.size())
		return false;

	std::vector<bool> seen(positions.size(), false);
	for (size_t i = 0; i < indices.size(); ++i)
	{
		if (indices[i] >= positions.size() || seen[indices[i]])
			return false;
		seen[indices[i]] = true;

		if (i == 0)
			continue;

		const float prev = positions[indices[i - 1]].z;
		const float curr = positions[indices[i]].z;
		if (near_to_far ? curr > prev : curr < prev)
			return false;
	}
	return true;
}

msplat::container::span<const uint32_t> WaitForIndices(msplat::engine::CpuSplatSorter &sorter)
{
	const auto deadline = std::chrono::steady_clock::now() + kSortTimeout;
	while (!sorter.IsSortComplete() && std::chrono::steady_clock::now() < deadline)
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	return sorter.GetSortedIndices();
}

// Requests until a result in the wanted direction arrives. The sorter drops a request made
// before the worker has finished the previous one, so a single request is not enough.
bool SortAndCheck(msplat::engine::CpuSplatSorter                      &sorter,
                  const msplat::container::vector<msplat::math::vec3> &positions,
                  bool                                                 near_to_far)
{
	const auto deadline = std::chrono::steady_clock::now() + kSortTimeout;
	while (std::chrono::steady_clock::now() < deadline)
	{
		sorter.RequestSort(positions, msplat::math::Identity(), near_to_far);
		const auto indices = sorter.GetSortedIndices();
		if (!indices.empty())
		{
			// Every result, including a late one, must match the direction it reports
			if (!IsInOrder(indices, positions, sorter.IsSortedNearToFar()))
			{
				LOG_WARNING("Indices are not in the reported order (near_to_far={})", sorter.IsSortedNearToFar());
				return false;
			}
			if (sorter.IsSortedNearToFar() == near_to_far)
				return true;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}

	LOG_WARNING("Timed out waiting for a sort with near_to_far={}", near_to_far);
	return false;
}

// Updates until the indices the backend uploaded are in the wanted order.
bool UpdateUntilInOrder(msplat::engine::CpuSplatSortBackend                 &backend,
                        const msplat::app::Camera                           &camera,
                        rhi::IRHIBuffer                                     *sortedIndices,
                        const msplat::container::vector<msplat::math::vec3> &positions,
                        bool                                                 near_to_far)
{
	const auto deadline = std::chrono::steady_clock::now() + kSortTimeout;
	while (std::chrono::steady_clock::now() < deadline)
	{
		backend.Update(camera);

		const auto *mapped  = static_cast<const uint32_t *>(sortedIndices->Map());
		const bool  inOrder = mapped && IsInOrder({mapped, positions.size()}, positions, near_to_far);
		sortedIndices->Unmap();
		if (inOrder)
			return true;

		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}

	LOG_WARNING("Backend did not upload indices with near_to_far={}", near_to_far);
	return false;
}

}        // namespace

TEST(cpu_splat_sorter_default_far_to_near)
{
	const auto                     positions = MakeSplatPositions();
	msplat::engine::CpuSplatSorter sorter(kSplatCount);

	sorter.RequestSort(positions, msplat::math::Identity());
	const auto indices = WaitForIndices(sorter);

	if (!IsInOrder(indices, positions, false))
	{
		LOG_WARNING("Default sort did not produce far-to-near order");
		return false;
	}
	return !sorter.IsSortedNearToFar();
}

TEST(cpu_splat_sorter_near_to_far)
{
	const auto                     positions = MakeSplatPositions();
	msplat::engine::CpuSplatSorter sorter(kSplatCount);

	sorter.RequestSort(positions, msplat::math::Identity(), true);
	const auto indices = WaitForIndices(sorter);

	if (!IsInOrder(indices, positions, true))
	{
		LOG_WARNING("Near-to-far order not produced");
		return false;
	}
	return sorter.IsSortedNearToFar();
}

TEST(cpu_splat_sorter_direction_change)
{
	const auto                     positions = MakeSplatPositions();
	msplat::engine::CpuSplatSorter sorter(kSplatCount);

	// Each sort after the first is seeded with the previous result
	return SortAndCheck(sorter, positions, false) &&
	       SortAndCheck(sorter, positions, true) &&
	       SortAndCheck(sorter, positions, false) &&
	       SortAndCheck(sorter, positions, true);
}

TEST(cpu_splat_sort_backend_direction)
{
	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	const auto positions = MakeSplatPositions();
	auto       splatData = msplat::container::make_shared<msplat::engine::SplatSoA>();
	splatData->Resize(kSplatCount, 0);
	for (uint32_t i = 0; i < kSplatCount; ++i)
	{
		splatData->posX[i] = positions[i].x;
		splatData->posY[i] = positions[i].y;
		splatData->posZ[i] = positions[i].z;
	}

	msplat::engine::Scene scene(device.Get());
	scene.AddMesh(splatData);
	scene.AllocateGpuBuffers();

	rhi::BufferDesc desc{};
	desc.size                = kSplatCount * sizeof(uint32_t);
	desc.usage               = rhi::BufferUsage::TRANSFER_DST;
	desc.resourceUsage       = rhi::ResourceUsage::Readback;
	rhi::BufferHandle buffer = device->CreateBuffer(desc);

	msplat::engine::CpuSplatSortBackend backend;
	if (!backend.Initialize(device.Get(), &scene, buffer, kSplatCount))
		return false;

	// The default camera is on +Z looking down -Z
	const msplat::app::Camera camera;

	if (!UpdateUntilInOrder(backend, camera, buffer.Get(), positions, false))
		return false;

	backend.SetSortAscending(true);
	if (!UpdateUntilInOrder(backend, camera, buffer.Get(), positions, true))
		return false;

	backend.SetSortAscending(false);
	return UpdateUntilInOrder(backend, camera, buffer.Get(), positions, false);
}
