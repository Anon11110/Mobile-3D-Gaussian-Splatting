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

// MXINT8 AoSoA-32 block-scaled SH-rest layout constants.
constexpr uint32_t kShBlockSplats   = 32;
constexpr uint32_t kShRowWords      = kShBlockSplats / 4;        // 8 uint32 words (32 signed int8 lanes) per row
constexpr uint32_t kMortonMinSplats = 64;                        // Reorder models with at least two full SH blocks
constexpr uint32_t kMaxModels       = 65536;                     // Mesh index packed into high 16 bits of PackedPosition::opacityMesh

// Mirrors uint4 position records read by SplatPrecompute.slang and ComputeRaster.slang.
struct PackedPosition
{
	float    x;
	float    y;
	float    z;
	uint32_t opacityMesh;        // Low 16 bits: half(baseOpacity), high 16 bits: uint16(meshIndex)
};
static_assert(sizeof(PackedPosition) == 16);

// Mirrors uint4 quatScale records read by SplatProjection.slang.
struct PackedQuatScale
{
	float    scaleX;
	float    scaleY;
	float    scaleZ;
	uint32_t quat;        // Smallest-three unit quaternion: [31:30]=largestIdx, [29:20]=u2, [19:10]=u1, [9:0]=u0
};
static_assert(sizeof(PackedQuatScale) == 16);

// Converts float32 to IEEE-754 binary16 (round towards zero, preserving quiet NaN as 0x7E00).
uint16_t FloatToHalf(float value);

// Packs base opacity (half in low 16 bits) and mesh index (uint16 in high 16 bits) into PackedPosition::opacityMesh.
uint32_t PackOpacityMesh(float opacity, uint32_t meshIndex);

// Encodes/decodes a unit quaternion (x, y, z, w) in smallest-three 2+3x10-bit format (~0.06 deg RMS, identity exact).
uint32_t   PackQuatSmallestThree(const math::vec4 &rotation);
math::vec4 UnpackQuatSmallestThree(uint32_t packed);

// Packs linear scale and (unnormalized) quaternion (x, y, z, w) into 16 B. Non-finite or zero-length rotations
// mark scaleX as NaN so the GPU preprocess culls the splat cleanly.
PackedQuatScale PackQuatScale(const math::vec3 &scale, const math::vec4 &rotation);

// Scalar SH-rest rows (3 channels per coefficient) for SH degrees 0..3: 0, 9, 24, 45.
constexpr uint32_t ShRestRowCount(uint32_t shDegree)
{
	switch (shDegree)
	{
		case 0:
			return 0;
		case 1:
			return 9;
		case 2:
			return 24;
		default:
			return 45;
	}
}

// 32-byte exponent rows (1 signed int8 base-2 exponent per scalar row) for SH degrees 0..3: 0, 1, 1, 2.
constexpr uint32_t ShRestExponentRowCount(uint32_t shDegree)
{
	return (ShRestRowCount(shDegree) + kShBlockSplats - 1) / kShBlockSplats;
}

// uint32 words per 32-splat AoSoA block for SH degrees 0..3: 0, 80 (320 B), 200 (800 B), 376 (1,504 B).
constexpr uint32_t ShRestBlockWords(uint32_t shDegree)
{
	return (ShRestRowCount(shDegree) + ShRestExponentRowCount(shDegree)) * kShRowWords;
}

// Packs one 32-splat block of row-major SH-rest floats (row * 32 + lane, row = coeff * 3 + channel) into
// MXINT8 AoSoA-32 format at `dst` (size ShRestBlockWords(shDegree)).
// Each row stores a dedicated signed int8 base-2 exponent e in [-126, 120]; dequant = float(q) * ldexp(1.0f, e).
void PackShRestMxInt8Block(std::span<const float> rowMajorValues, uint32_t shDegree, std::span<uint32_t> dst);

// Packs splat-major SH-rest floats (per splat: R.., G.., B.., matching engine::SplatSoA::fRest) into
// MXINT8 AoSoA-32 blocks for `splatCount` splats at `shDegree`. Empty when shDegree == 0 or splatCount == 0.
std::vector<uint32_t> PackShRestMxInt8(std::span<const float> fRest, uint32_t splatCount, uint32_t coeffsPerSplat, uint32_t shDegree);

// Decodes one scalar SH-rest value (coeff * 3 + channel) for `splatIndex` from an MXINT8 AoSoA-32 buffer.
float UnpackShRestMxInt8(std::span<const uint32_t> shRest, uint32_t shDegree, uint32_t splatIndex, uint32_t coeff, uint32_t channel);

// The data behind SplatInputs, the models one after the other (each model with >= kMortonMinSplats splats
// reordered independently by 63-bit Morton code).
struct PackedSplats
{
	std::vector<PackedPosition>  positions;            // 16 B per splat: xyz + (half opacity | uint16 meshIndex)
	std::vector<PackedQuatScale> quatScale;            // 16 B per splat: float3 scale + uint32 smallest-three quat
	std::vector<uint32_t>        colors;               // 2 per splat: half RGBA
	std::vector<uint32_t>        shRest;               // MXINT8 AoSoA-32 blocks; empty when no model has SH coefficients
	std::vector<uint32_t>        sourceIndices;        // 1 per splat: source index inside its model
	std::vector<float>           modelMatrices;        // 16 per model, column-major
	uint32_t                     shDegree = 0;         // Highest SH degree across models (0..3)
};

// A model without SH coefficients among models with them gets zeros.
PackedSplats PackSplats(std::span<const SplatModel> models);
PackedSplats PackSplats(const engine::SplatSoA &splats, const math::mat4 &model);

// Turns the axes of a splat file into the renderer's.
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
	// world, so they do not turn with the model.
	void SetMatrix(uint32_t model, const engine::SplatSoA &splats, const math::mat4 &matrix);

	uint32_t Count() const
	{
		return m_inputs.count;
	}
	uint32_t ShDegree() const
	{
		return m_inputs.shDegree;
	}
	// Total persistent GPU buffer bytes owned by this scene (0 when empty or destroyed).
	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}
	// The world-space centres, for CpuSort. A splat whose centre is not finite, which is never visible, has
	// the origin instead.
	const SplatPositions &Positions() const
	{
		return m_positions;
	}

  private:
	std::array<rojoRHI::Buffer, 4> m_buffers;
	uint64_t                       m_gpuBytes = 0;
	SplatInputs                    m_inputs{};        // Without the model matrices
	std::vector<float>             m_modelMatrices;
	std::vector<uint32_t>          m_firstSplat;           // Of each model
	std::vector<uint32_t>          m_sourceIndices;        // Per packed splat: original index in its model
	SplatPositions                 m_positions;
};

}        // namespace msplat::rojo
