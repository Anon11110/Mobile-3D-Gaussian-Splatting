#include "test_framework.h"
#include "test_utils.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <msplat/core/log.h>
#include <msplat/core/timer.h>
#include <msplat/engine/splat/splat_loader.h>
#include <string>
#include <thread>
#include <vector>

namespace
{
constexpr uint32_t SH_TEST_SPLATS = 3;

// Distinct for every splat and f_rest property
float ShRestValue(uint32_t splat, uint32_t property)
{
	return static_cast<float>(splat * 100 + property + 1);
}

// Removes the file when leaving the scope, also when loading throws
struct TempFile
{
	std::filesystem::path path;

	~TempFile()
	{
		std::error_code error;
		std::filesystem::remove(path, error);
	}
};

// Writes a binary PLY with restCount f_rest properties; all other properties are zero. The header can claim
// more vertices than the SH_TEST_SPLATS in the file.
bool WriteShTestPly(const std::filesystem::path &path, uint32_t restCount, uint32_t vertexCount = SH_TEST_SPLATS)
{
	std::vector<std::string> properties = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"};
	const size_t             restBegin  = properties.size();

	for (uint32_t i = 0; i < restCount; ++i)
	{
		properties.push_back("f_rest_" + std::to_string(i));
	}
	for (const char *name : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
	{
		properties.push_back(name);
	}

	std::ofstream file(path, std::ios::binary);
	file << "ply\nformat binary_little_endian 1.0\nelement vertex " << vertexCount << "\n";
	for (const auto &name : properties)
	{
		file << "property float " << name << "\n";
	}
	file << "end_header\n";

	for (uint32_t splat = 0; splat < SH_TEST_SPLATS; ++splat)
	{
		std::vector<float> record(properties.size(), 0.0f);
		for (uint32_t i = 0; i < restCount; ++i)
		{
			record[restBegin + i] = ShRestValue(splat, i);
		}
		file.write(reinterpret_cast<const char *>(record.data()), record.size() * sizeof(float));
	}

	return file.good();
}

// Loads a synthetic PLY with fileCount f_rest properties and checks every value of the expected degree
bool CheckShLoad(uint32_t fileCount, uint32_t degree)
{
	// Total over the three channels
	const uint32_t restCount = ((degree + 1) * (degree + 1) - 1) * 3;
	const auto     stamp     = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto     plyPath   = std::filesystem::temp_directory_path() /
	                           ("msplat_sh_rest_" + std::to_string(fileCount) + "_" + std::to_string(stamp) + ".ply");
	const TempFile tempFile{plyPath};

	if (!WriteShTestPly(plyPath, fileCount))
	{
		LOG_WARNING("Failed to write {}", plyPath.string());
		return false;
	}

	msplat::engine::SplatLoader loader;
	auto                        splatData = loader.Load(plyPath).get();

	if (!splatData || splatData->numSplats != SH_TEST_SPLATS)
	{
		LOG_WARNING("Splat count mismatch: expected {}", SH_TEST_SPLATS);
		return false;
	}

	if (splatData->shDegree != degree || splatData->shCoeffsPerSplat != restCount ||
	    splatData->fRest.size() != SH_TEST_SPLATS * restCount)
	{
		LOG_WARNING("SH layout mismatch: degree {} with {} coefficients ({} values), expected degree {} with {}",
		            splatData->shDegree, splatData->shCoeffsPerSplat, splatData->fRest.size(), degree, restCount);
		return false;
	}

	for (uint32_t splat = 0; splat < SH_TEST_SPLATS; ++splat)
	{
		for (uint32_t i = 0; i < restCount; ++i)
		{
			// The file may hold more coefficients per channel than are loaded
			const uint32_t property = i / (restCount / 3) * (fileCount / 3) + i % (restCount / 3);
			const float    actual   = splatData->fRest[splat * restCount + i];
			if (actual != ShRestValue(splat, property))
			{
				LOG_WARNING("SH mismatch at splat {} slot {}: {}, expected f_rest_{}={}", splat, i, actual, property, ShRestValue(splat, property));
				return false;
			}
		}
	}

	return true;
}
}        // namespace

TEST(splat_loader_basic)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping splat_loader_basic: no PLY file found");
		return true;
	}

	msplat::engine::SplatLoader loader;
	msplat::timer::Timer        timer;
	timer.start();

	auto future    = loader.Load(plyPath);
	auto splatData = future.get();
	timer.stop();

	if (!splatData || splatData->empty())
	{
		LOG_ERROR("Failed to load splat data from {}", plyPath.string());
		return false;
	}

	LOG_INFO("Loaded {} splats (SH degree {}) in {:.0f} ms",
	         splatData->numSplats, splatData->shDegree, timer.elapsedMilliseconds());

	// Verify basic data integrity
	if (splatData->posX.size() != splatData->numSplats ||
	    splatData->scaleX.size() != splatData->numSplats ||
	    splatData->rotW.size() != splatData->numSplats ||
	    splatData->opacity.size() != splatData->numSplats)
	{
		LOG_ERROR("Array size mismatch: expected {} elements", splatData->numSplats);
		return false;
	}

	return true;
}

TEST(splat_loader_data_ranges)
{
	auto plyPath = FindTestPly();
	if (plyPath.empty())
	{
		LOG_WARNING("Skipping splat_loader_data_ranges: no PLY file found");
		return true;
	}

	msplat::engine::SplatLoader loader;
	auto                        splatData = loader.Load(plyPath).get();

	if (!splatData || splatData->empty())
		return false;

	// Verify positions are finite
	for (uint32_t i = 0; i < splatData->numSplats; ++i)
	{
		if (!std::isfinite(splatData->posX[i]) ||
		    !std::isfinite(splatData->posY[i]) ||
		    !std::isfinite(splatData->posZ[i]))
		{
			LOG_ERROR("Non-finite position at splat {}", i);
			return false;
		}
	}

	// Verify opacity logits are finite
	for (uint32_t i = 0; i < splatData->numSplats; ++i)
	{
		if (!std::isfinite(splatData->opacity[i]))
		{
			LOG_ERROR("Non-finite opacity logit at splat {}: {}", i, splatData->opacity[i]);
			return false;
		}
	}

	LOG_INFO("All {} splats have valid positions and opacity logits", splatData->numSplats);
	return true;
}

TEST(splat_loader_error_handling)
{
	msplat::engine::SplatLoader loader;

	try
	{
		auto future = loader.Load("non_existent_file.ply");
		auto result = future.get();
		LOG_ERROR("Expected exception for non-existent file but got result");
		return false;
	}
	catch (const std::exception &)
	{
		return true;
	}
}

TEST(splat_loader_sh_degree_0)
{
	return CheckShLoad(0, 0);
}

TEST(splat_loader_sh_degree_1)
{
	return CheckShLoad(9, 1);
}

TEST(splat_loader_sh_degree_2)
{
	return CheckShLoad(24, 2);
}

TEST(splat_loader_sh_degree_3)
{
	return CheckShLoad(45, 3);
}

// Degree 4 has 24 coefficients per channel, of which the first 15 are loaded
TEST(splat_loader_sh_72_values)
{
	return CheckShLoad(72, 3);
}

TEST(splat_soa_stores_no_coefficients_without_an_sh_degree)
{
	msplat::engine::SplatSoA splats;
	splats.Resize(2, 3);
	return splats.numSplats == 2 && splats.shDegree == 0 && splats.shCoeffsPerSplat == 0 && splats.fRest.empty();
}

// 45 coefficients for each of 100 million splats do not fit in 32 bits
TEST(splat_loader_rejects_more_sh_than_fits)
{
	const auto     stamp   = std::chrono::steady_clock::now().time_since_epoch().count();
	const auto     plyPath = std::filesystem::temp_directory_path() / ("msplat_sh_overflow_" + std::to_string(stamp) + ".ply");
	const TempFile tempFile{plyPath};
	if (!WriteShTestPly(plyPath, 45, 100'000'000))
	{
		LOG_WARNING("Failed to write {}", plyPath.string());
		return false;
	}

	msplat::engine::SplatLoader loader;
	try
	{
		(void) loader.Load(plyPath).get();
	}
	catch (const std::exception &e)
	{
		// Before anything is allocated, so not the error about the missing data
		return std::string(e.what()).find("too many splats") != std::string::npos;
	}
	return false;
}

// Destroys loaders at varying moments while their worker goes back to sleep after a load,
// where a shutdown wakeup that is not synchronized with the wait gets lost
TEST(splat_loader_destroy_after_load)
{
	using namespace std::chrono_literals;

	std::promise<void> done;
	std::future<void>  finished = done.get_future();

	// Nothing in the thread refers to this frame, so it can be abandoned if a destructor never returns
	std::thread runner([done = std::move(done)]() mutable {
		const auto stop = std::chrono::steady_clock::now() + 2s;

		auto destroyLoaders = [stop] {
			for (uint32_t i = 0; std::chrono::steady_clock::now() < stop; ++i)
			{
				msplat::engine::SplatLoader loader;

				// Fails on the extension alone: no file access and no logging
				auto future = loader.Load("shutdown.unsupported");
				while (future.wait_for(0s) != std::future_status::ready)
				{
				}

				// Sweep the destruction over the first 10 microseconds after the load
				const auto destroyAt = std::chrono::steady_clock::now() + std::chrono::nanoseconds(i % 100 * 100);
				while (std::chrono::steady_clock::now() < destroyAt)
				{
				}
			}
		};

		// A single thread can run for the whole time without hitting the window, so use several
		std::vector<std::thread> threads;
		for (uint32_t i = 0; i < 4; ++i)
		{
			threads.emplace_back(destroyLoaders);
		}
		for (auto &thread : threads)
		{
			thread.join();
		}
		done.set_value();
	});

	if (finished.wait_for(10s) != std::future_status::ready)
	{
		LOG_WARNING("SplatLoader destructor did not return");
		runner.detach();
		return false;
	}

	runner.join();
	return true;
}
