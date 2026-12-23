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
#include <span>
#include <vector>

namespace msplat::rojo
{

// One model of a scene. The scene keeps neither.
struct SplatModel
{
	const engine::SplatSoA *splats = nullptr;
	math::mat4              matrix = math::Identity();
};

// The data behind SplatInputs, the models one after the other, as Scene::UploadAttributeData lays it out.
struct PackedSplats
{
	std::vector<float>    positions;            // 4 per splat
	std::vector<float>    covariances;          // 8 per splat
	std::vector<uint32_t> colors;               // 2 per splat
	std::vector<uint32_t> shRest;               // 24 per splat; empty when no model has SH coefficients
	std::vector<uint32_t> meshIndices;          // 1 per splat: its model
	std::vector<float>    modelMatrices;        // 16 per model, column-major
};

// A model without SH coefficients among models with them gets zeros.
PackedSplats PackSplats(std::span<const SplatModel> models);
PackedSplats PackSplats(const engine::SplatSoA &splats, const math::mat4 &model);

// Turns the axes of a splat file into the renderer's, as GaussianSplatRendererApp::LoadSplatFile does.
void ConvertAxes(engine::SplatSoA &splats);

// Loads a .ply or .splat file and converts its axes.
rojoRHI::Result<std::shared_ptr<engine::SplatSoA>> LoadSplats(const std::filesystem::path &path);

// The GPU buffers of a scene's splats.
class SplatScene
{
  public:
	// A scene of no models is empty. Fails when a model has no splats, or when all of them together have more
	// than SplatPrecompute::MaxSplats for the highest SH degree among them.
	// The buffers are filled for all work submitted after the call returns.
	static rojoRHI::Result<SplatScene> Create(rojoRHI::Device &device, std::span<const SplatModel> models);
	static rojoRHI::Result<SplatScene> Create(rojoRHI::Device &device, const engine::SplatSoA &splats, const math::mat4 &model = math::Identity());
	void                               Destroy(rojoRHI::Device &device);

	// For the work of `list` only, which belongs to the open frame: each call gives the frame its own copy of
	// the model matrices, so SetMatrix does not change what earlier frames read.
	SplatInputs Inputs(rojoRHI::CommandList &list) const;

	// Moves a model. `splats` are those it was made from. SH colours are taken along the view direction in the
	// world, so they do not turn with the model, as in the current renderer.
	void SetMatrix(uint32_t model, const engine::SplatSoA &splats, const math::mat4 &matrix);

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
	std::array<rojoRHI::Buffer, 5> m_buffers;
	SplatInputs                    m_inputs{};        // Without the model matrices
	std::vector<float>             m_modelMatrices;
	std::vector<uint32_t>          m_firstSplat;        // Of each model
	SplatPositions                 m_positions;
};

}        // namespace msplat::rojo
