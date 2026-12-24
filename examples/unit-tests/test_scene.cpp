#include "test_framework.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <msplat/core/log.h>
#include <msplat/core/math/matrix.h>
#include <msplat/core/timer.h>
#include <msplat/engine/scene/scene.h>
#include <msplat/engine/splat/splat_loader.h>
#include <rhi/rhi.h>
#include <thread>
#include <vector>

TEST(scene_loading)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping scene_loading: no PLY file found");
		return true;
	}

	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	msplat::engine::Scene       scene(device.Get());
	msplat::engine::SplatLoader loader;

	auto future    = loader.Load(plyPath);
	auto splatData = future.get();

	if (!splatData || splatData->empty())
	{
		LOG_ERROR("Failed to load splat data from {}", plyPath.string());
		return false;
	}

	LOG_INFO("Loaded {} splats", splatData->numSplats);

	auto meshId = scene.AddMesh(splatData, msplat::math::Identity());
	if (scene.GetTotalSplatCount() != splatData->numSplats)
	{
		LOG_ERROR("Splat count mismatch: scene={}, expected={}", scene.GetTotalSplatCount(), splatData->numSplats);
		return false;
	}

	LOG_INFO("Added mesh ID {} with {} splats", meshId, scene.GetTotalSplatCount());
	return true;
}

TEST(scene_multiple_meshes)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping scene_multiple_meshes: no PLY file found");
		return true;
	}

	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	msplat::engine::Scene       scene(device.Get());
	msplat::engine::SplatLoader loader;

	auto future        = loader.Load(plyPath);
	auto baseSplatData = future.get();

	if (!baseSplatData || baseSplatData->empty())
		return false;

	const int numCopies = 3;
	for (int i = 0; i < numCopies; ++i)
	{
		float offset    = static_cast<float>(i) * 2.0f;
		auto  transform = msplat::math::Translate(msplat::math::vec3(offset, 0, 0));
		scene.AddMesh(baseSplatData, transform);
	}

	uint32_t expectedTotal = baseSplatData->numSplats * numCopies;
	if (scene.GetTotalSplatCount() != expectedTotal)
	{
		LOG_ERROR("Splat count mismatch: scene={}, expected={}", scene.GetTotalSplatCount(), expectedTotal);
		return false;
	}

	LOG_INFO("{} meshes, {} total splats", numCopies, scene.GetTotalSplatCount());
	return true;
}

TEST(scene_gpu_upload)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping scene_gpu_upload: no PLY file found");
		return true;
	}

	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	msplat::engine::Scene       scene(device.Get());
	msplat::engine::SplatLoader loader;

	auto future    = loader.Load(plyPath);
	auto splatData = future.get();

	if (!splatData || splatData->empty())
		return false;

	scene.AddMesh(splatData, msplat::math::Identity());
	scene.AllocateGpuBuffers();

	msplat::timer::Timer uploadTimer;
	uploadTimer.start();

	auto uploadFence = scene.UploadAttributeData();
	if (!uploadFence)
	{
		LOG_ERROR("Failed to create upload fence");
		return false;
	}

	uploadFence->Wait();
	uploadTimer.stop();

	LOG_INFO("GPU upload completed in {:.2f} ms", uploadTimer.elapsedMilliseconds());

	const auto &gpuData = scene.GetGpuData();
	if (!gpuData.positions || gpuData.positions->GetSize() == 0)
	{
		LOG_ERROR("GPU position buffer is empty");
		return false;
	}

	device->RetireCompletedFrame();
	return true;
}

TEST(scene_memory_release)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping scene_memory_release: no PLY file found");
		return true;
	}

	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	msplat::engine::Scene       scene(device.Get());
	msplat::engine::SplatLoader loader;

	auto future    = loader.Load(plyPath);
	auto splatData = future.get();

	if (!splatData || splatData->empty())
		return false;

	scene.AddMesh(splatData, msplat::math::Identity());
	scene.AllocateGpuBuffers();

	auto uploadFence = scene.UploadAttributeData();
	if (!uploadFence)
		return false;

	uploadFence->Wait();
	device->RetireCompletedFrame();

	// Release CPU memory after upload
	scene.ForEachMesh([](msplat::engine::SplatMesh &mesh) {
		if (mesh.HasCpuData())
			mesh.ReleaseCpuData();
	});

	// Verify CPU data is released
	bool allReleased = true;
	scene.ForEachMesh([&allReleased](const msplat::engine::SplatMesh &mesh) {
		if (mesh.HasCpuData())
			allReleased = false;
	});

	if (!allReleased)
		LOG_ERROR("Some meshes still have CPU data after release");

	return allReleased;
}

namespace
{
struct ShTestMesh
{
	uint32_t numSplats;
	uint32_t coeffsPerSplat;        // Total over the three channels
	uint32_t seed;
};

// Integers are exact in float16; each one encodes mesh, splat, channel and coefficient
float ShTestValue(uint32_t seed, uint32_t splat, uint32_t channel, uint32_t coeff)
{
	return static_cast<float>(seed + splat * 100 + channel * 20 + coeff + 1);
}

// Decodes zero and normal float16 values, the only ones the test data produces
float HalfToFloat(uint16_t half)
{
	if (half == 0)
		return 0.0f;

	float value = std::ldexp(static_cast<float>(1024 + (half & 0x3FF)), ((half >> 10) & 0x1F) - 25);
	return (half & 0x8000) ? -value : value;
}

msplat::container::shared_ptr<msplat::engine::SplatSoA> MakeShTestData(const ShTestMesh &mesh)
{
	const uint32_t coeffsPerChannel = mesh.coeffsPerSplat / 3;

	auto soa = msplat::container::make_shared<msplat::engine::SplatSoA>();
	soa->Resize(mesh.numSplats, mesh.coeffsPerSplat);
	for (uint32_t splat = 0; splat < mesh.numSplats; ++splat)
	{
		soa->rotX[splat] = 1.0f;        // Quaternion w, so Scene can normalize it
		for (uint32_t c = 0; c < 3; ++c)
		{
			for (uint32_t i = 0; i < coeffsPerChannel; ++i)
			{
				soa->fRest[splat * mesh.coeffsPerSplat + c * coeffsPerChannel + i] = ShTestValue(mesh.seed, splat, c, i);
			}
		}
	}
	return soa;
}

// Checks all 48 halfs of each of the mesh's 24-uint slots, starting at firstSplat
bool CheckShSlots(const uint32_t *packed, const ShTestMesh &mesh, uint32_t firstSplat)
{
	for (uint32_t splat = 0; splat < mesh.numSplats; ++splat)
	{
		const uint32_t globalIndex = firstSplat + splat;
		for (uint32_t h = 0; h < 48; ++h)
		{
			// Halfs are interleaved RGB triplets; missing coefficients and padding are zero
			const uint32_t i        = h / 3;
			const float    expected = (i < mesh.coeffsPerSplat / 3) ? ShTestValue(mesh.seed, splat, h % 3, i) : 0.0f;
			const float    actual   = HalfToFloat(static_cast<uint16_t>(packed[globalIndex * 24 + h / 2] >> ((h % 2) * 16)));

			if (actual != expected)
			{
				LOG_WARNING("SH mismatch at splat {} half {}: {}, expected={}", globalIndex, h, actual, expected);
				return false;
			}
		}
	}
	return true;
}

// Packs the meshes in order and checks every slot
bool CheckShPacking(const std::vector<ShTestMesh> &meshes)
{
	msplat::container::vector<uint32_t> packed;
	uint32_t                            totalSplats = 0;

	for (const auto &mesh : meshes)
	{
		msplat::engine::AppendPackedSH(*MakeShTestData(mesh), packed);
		totalSplats += mesh.numSplats;
	}

	if (packed.size() != totalSplats * 24)
	{
		LOG_WARNING("Packed SH size mismatch: {}, expected={}", packed.size(), totalSplats * 24);
		return false;
	}

	uint32_t firstSplat = 0;
	for (const auto &mesh : meshes)
	{
		if (!CheckShSlots(packed.data(), mesh, firstSplat))
			return false;
		firstSplat += mesh.numSplats;
	}

	return true;
}
}        // namespace

TEST(scene_sh_packing_no_sh_first)
{
	return CheckShPacking({{2, 0, 0}, {3, 45, 1000}});
}

TEST(scene_sh_packing_no_sh_last)
{
	return CheckShPacking({{3, 45, 1000}, {2, 0, 0}});
}

TEST(scene_sh_packing_mixed_degrees)
{
	// 9, 45 and 24 coefficients are SH degrees 1, 3 and 2
	return CheckShPacking({{2, 9, 0}, {3, 45, 500}, {2, 24, 1000}});
}

TEST(scene_sh_upload_mixed_meshes)
{
	rhi::DeviceHandle device = rhi::CreateRHIDevice();
	if (!device)
		return false;

	// With SH, without, with
	const ShTestMesh meshes[] = {{2, 45, 0}, {3, 0, 0}, {3, 45, 1000}};

	msplat::engine::Scene scene(device.Get());
	for (const auto &mesh : meshes)
	{
		scene.AddMesh(MakeShTestData(mesh));
	}
	scene.AllocateGpuBuffers();

	auto uploadFence = scene.UploadAttributeData();
	if (!uploadFence)
	{
		LOG_WARNING("Failed to create upload fence");
		return false;
	}
	uploadFence->Wait();
	device->RetireCompletedFrame();

	const auto  &shRest = scene.GetGpuData().shRest;
	const size_t size   = scene.GetTotalSplatCount() * 24 * sizeof(uint32_t);
	if (!shRest || shRest->GetSize() != size)
	{
		LOG_WARNING("GPU SH buffer is missing or has the wrong size");
		return false;
	}

	rhi::BufferDesc desc{};
	desc.size                  = size;
	desc.usage                 = rhi::BufferUsage::TRANSFER_DST;
	desc.resourceUsage         = rhi::ResourceUsage::Readback;
	rhi::BufferHandle readback = device->CreateBuffer(desc);

	// Copy on the queue that did the upload
	auto cmdList = device->CreateCommandList(rhi::QueueType::TRANSFER);
	cmdList->Begin();
	const rhi::BufferCopy region{0, 0, size};
	cmdList->CopyBuffer(shRest.Get(), readback.Get(), {&region, 1});
	cmdList->End();

	rhi::IRHICommandList *cmdLists[] = {cmdList.Get()};
	device->SubmitCommandLists(cmdLists, rhi::QueueType::TRANSFER);
	device->WaitIdle();

	const auto *packed = static_cast<const uint32_t *>(readback->Map());
	bool        ok     = packed != nullptr;
	uint32_t    first  = 0;
	for (const auto &mesh : meshes)
	{
		ok = ok && CheckShSlots(packed, mesh, first);
		first += mesh.numSplats;
	}
	readback->Unmap();
	return ok;
}
