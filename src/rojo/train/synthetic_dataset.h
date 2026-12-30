#pragma once

#include "train_types.h"
#include <array>
#include <cstdint>
#include <msplat/engine/dataset/colmap_loader.h>
#include <msplat/engine/splat/splat_soa.h>
#include <rojoRHI/RHI.h>
#include <vector>

namespace msplat::rojo::train
{

struct SyntheticDatasetConfig
{
	uint32_t width          = 640;
	uint32_t height         = 360;
	uint32_t numViews       = 48;
	uint32_t evalEvery      = 8;        // 1 holdout eval view every evalEvery views (7:1 split)
	uint32_t initPointCount = 10000;
	float    initJitter     = 0.02f;        // Fraction of scene radius
	float    fovYDegrees    = 50.0f;
	float    bgColor[3]     = {0.0f, 0.0f, 0.0f};
	uint32_t seed           = 42;
	bool     hasOrbitTarget = false;        // Explicit look-at target (overrides auto hero-core framing)
	float    orbitTarget[3] = {0.0f, 0.0f, 0.0f};
	float    orbitRadius    = 0.0f;        // Explicit camera distance from orbitTarget (0 = auto)
	bool     flipOrbitUp    = true;        // Flip camera up vector to -Y (standard COLMAP/3DGS Y-down scenes)
};

// Converts between engine::SplatSoA (rot=(w,x,y,z), channel-major fRest) and TrainInitData
// (quat=(x,y,z,w), coeff-major 48-float-stride shRest). Both store logit opacity and log-scale.
TrainInitData    SplatSoAToTrainInitData(const engine::SplatSoA &splats);
engine::SplatSoA TrainInitDataToSplatSoA(const TrainInitData &init, uint32_t shDegree = 3);

// Track A zero-dependency GPU synthetic multi-view dataset generator:
// Renders `numViews` orbit views from any loaded SplatSoA directly on GPU via ComputeRaster into contiguous
// packed RGBA8 buffers (1x, 1/2x, 1/4x mips) and builds a deterministic jittered 3-NN sparse initialization.
// Also supports uploading real Track B COLMAP datasets with GPU 2x2 box-filter mips via FromColmap().
// Owned by Track 3 (train-data-cli-author).
class SyntheticDataset
{
  public:
	static rojoRHI::Result<SyntheticDataset> Create(rojoRHI::Device &device, const engine::SplatSoA &sceneSplats,
	                                                const SyntheticDatasetConfig &config = {});
	static rojoRHI::Result<SyntheticDataset> FromColmap(rojoRHI::Device &device, const engine::ColmapDataset &colmap,
	                                                    uint32_t evalEvery = 8, const float bgColor[3] = nullptr);
	void                                     Destroy(rojoRHI::Device &device);

	// Reads back one packed RGBA8 GT image (`imageIndex`) at `mipLevel` (0 = full res, 1 = 1/2x, 2 = 1/4x).
	rojoRHI::Result<std::vector<uint32_t>> ReadbackGtView(rojoRHI::Device &device, uint32_t imageIndex,
	                                                      uint32_t mipLevel = 0) const;

	TrainDatasetView AsDatasetView() const;

	const std::vector<TrainView> &TrainViews() const
	{
		return m_trainViews;
	}
	const std::vector<TrainView> &EvalViews() const
	{
		return m_evalViews;
	}
	const TrainInitData &InitData() const
	{
		return m_initData;
	}
	float SceneExtent() const
	{
		return m_sceneExtent;
	}
	rojoRHI::Buffer GtBuffer(uint32_t mipLevel = 0) const
	{
		return m_gtMipBuffers[mipLevel];
	}
	uint32_t MipWidth(uint32_t mipLevel) const
	{
		return m_mipWidths[mipLevel];
	}
	uint32_t MipHeight(uint32_t mipLevel) const
	{
		return m_mipHeights[mipLevel];
	}
	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}

  private:
	std::vector<TrainView>         m_trainViews;
	std::vector<TrainView>         m_evalViews;
	TrainInitData                  m_initData;
	float                          m_sceneExtent = 1.0f;
	float                          m_bgColor[3]  = {0.0f, 0.0f, 0.0f};
	std::array<rojoRHI::Buffer, 3> m_gtMipBuffers{};
	std::array<uint32_t, 3>        m_mipWidths{};
	std::array<uint32_t, 3>        m_mipHeights{};
	uint64_t                       m_gpuBytes = 0;
};

}        // namespace msplat::rojo::train
