#pragma once

#include "cpu_sort.h"
#include "splat_precompute.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <msplat/core/math/math.h>
#include <msplat/engine/splat/splat_soa.h>
#include <rojoRHI/RHI.h>
#include <vector>

namespace msplat::rojo
{

// The data behind SplatInputs for one mesh, as Scene::UploadAttributeData lays it out.
struct PackedSplats
{
	std::vector<float>    positions;            // 4 per splat
	std::vector<float>    covariances;          // 8 per splat
	std::vector<uint32_t> colors;               // 2 per splat
	std::vector<uint32_t> shRest;               // 24 per splat; empty without SH coefficients
	std::vector<uint32_t> meshIndices;          // 1 per splat, all 0
	std::array<float, 16> modelMatrix{};        // Column-major
};

PackedSplats PackSplats(const engine::SplatSoA &splats, const math::mat4 &model);

// Turns the axes of a splat file into the renderer's, as GaussianSplatRendererApp::LoadSplatFile does.
void ConvertAxes(engine::SplatSoA &splats);

// Loads a .ply or .splat file and converts its axes.
rojoRHI::Result<std::shared_ptr<engine::SplatSoA>> LoadSplats(const std::filesystem::path &path);

// The GPU buffers of one mesh of splats.
class SplatScene
{
  public:
	// Fails when there are no splats, or more than SplatPrecompute::MaxSplats for their SH degree.
	// The buffers are filled for all work submitted after the call returns.
	static rojoRHI::Result<SplatScene> Create(rojoRHI::Device &device, const engine::SplatSoA &splats, const math::mat4 &model = math::Identity());
	void                               Destroy(rojoRHI::Device &device);

	SplatInputs Inputs() const
	{
		return m_inputs;
	}
	uint32_t Count() const
	{
		return m_inputs.count;
	}
	uint32_t ShDegree() const
	{
		return m_inputs.shDegree;
	}
	// The world-space centres, for CpuSort. A splat whose centre is not finite, which is never visible, has
	// the origin instead.
	const SplatPositions &Positions() const
	{
		return m_positions;
	}

  private:
	std::array<rojoRHI::Buffer, 6> m_buffers;
	SplatInputs                    m_inputs{};
	SplatPositions                 m_positions;
};

}        // namespace msplat::rojo
