#pragma once

#include "radix_sorter.h"
#include "train_types.h"
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

struct TrainBufferConfig
{
	uint32_t maxSplats         = 400000;
	uint32_t width             = 640;
	uint32_t height            = 360;
	uint32_t tilesPerSplat     = 6;
	uint32_t maxTileInstances  = UINT32_MAX;
	bool     enableDebugGrads  = false;        // Allocates TrainParamGrad[maxSplats] for finite-diff tests
	bool     forcePortableSort = false;        // Forces Prescan + Portable RadixSorter even when waveOps == true
};

// Fixed-capacity GPU buffer pool for 3DGS training (SoA master FP32 params, FP16 Adam moments,
// 48 B/splat grad2D fixed-point buffer, forward/backward tile cache, RadixSorter, and densifyStats).
// Owned by Track 1 (train-kernels-author).
class TrainBuffers
{
  public:
	static rojoRHI::Result<TrainBuffers> Create(rojoRHI::Device &device, const TrainBufferConfig &config);
	void                                 Destroy(rojoRHI::Device &device);

	// Resizes per-pixel & tile buffers if the requested resolution exceeds current capacity; zero-alloc for smaller mips.
	rojoRHI::Result<void> ResizeTarget(rojoRHI::Device &device, uint32_t width, uint32_t height);

	// Uploads initial unconstrained FP32 parameters, zeroes Adam moments + densifyStats, and sets ActiveSplats().
	rojoRHI::Result<void> UploadInitialSplats(rojoRHI::Device &device, const TrainInitData &init);

	// Synchronously reads back the first ActiveSplats() FP32 parameters to CPU (for PLY export or tests).
	rojoRHI::Result<void> ReadbackSplats(rojoRHI::Device &device, TrainInitData &out) const;

	void ZeroAdamMoments(rojoRHI::CommandList &list);
	void ZeroDensifyStats(rojoRHI::CommandList &list);

	// Master FP32 SoA parameter buffers
	rojoRHI::Buffer PosOpacity() const
	{
		return m_posOpacity;
	}
	rojoRHI::Buffer LogScale() const
	{
		return m_logScale;
	}
	rojoRHI::Buffer Quat() const
	{
		return m_quat;
	}
	rojoRHI::Buffer ShDC() const
	{
		return m_shDC;
	}
	rojoRHI::Buffer ShRest() const
	{
		return m_shRest;
	}

	// Compressed FP16 (m, sqrt(v)) Adam moment buffers
	rojoRHI::Buffer AdamGeom() const
	{
		return m_adamGeom;
	}
	rojoRHI::Buffer AdamShDC() const
	{
		return m_adamShDC;
	}
	rojoRHI::Buffer AdamShRest() const
	{
		return m_adamShRest;
	}

	// Forward/backward cache & fixed-point 2D gradients
	rojoRHI::Buffer Gaussians() const
	{
		return m_gaussians;
	}
	rojoRHI::Buffer Grad2D() const
	{
		return m_grad2D;
	}
	rojoRHI::Buffer DensifyStats() const
	{
		return m_densifyStats;
	}
	rojoRHI::Buffer ActiveCount() const
	{
		return m_activeCount;
	}
	rojoRHI::Buffer DebugGrads() const
	{
		return m_debugGrads;
	}

	// Tile sorting & scheduling buffers
	RadixSorter &Sorter()
	{
		return m_sorter;
	}
	const RadixSorter &Sorter() const
	{
		return m_sorter;
	}
	rojoRHI::Buffer InstanceCounter() const
	{
		return m_instanceCounter;
	}
	rojoRHI::Buffer InstanceArgs() const
	{
		return m_instanceArgs;
	}
	rojoRHI::Buffer TileRanges() const
	{
		return m_tileRanges;
	}
	rojoRHI::Buffer ScheduleHist() const
	{
		return m_scheduleHist;
	}
	rojoRHI::Buffer TileOrder() const
	{
		return m_tileOrder;
	}
	rojoRHI::Buffer TileArgs() const
	{
		return m_tileArgs;
	}

	// Per-pixel forward & loss gradient buffers (sized for maxWidth * maxHeight)
	rojoRHI::Buffer OutColor() const
	{
		return m_outColor;
	}
	rojoRHI::Buffer DL_DPixels() const
	{
		return m_dL_dPixels;
	}
	rojoRHI::Buffer PixelLastContrib() const
	{
		return m_pixelLastContrib;
	}

	uint32_t MaxSplats() const
	{
		return m_maxSplats;
	}
	uint32_t ActiveSplats() const
	{
		return m_activeSplats;
	}
	void SetActiveSplats(uint32_t count)
	{
		m_activeSplats = count;
	}
	uint32_t Width() const
	{
		return m_width;
	}
	uint32_t Height() const
	{
		return m_height;
	}
	uint32_t MaxPixels() const
	{
		return m_maxPixels;
	}
	uint32_t MaxTiles() const
	{
		return m_maxTiles;
	}
	uint32_t TileInstanceCapacity() const
	{
		return m_tileInstanceCapacity;
	}
	bool UsesWaveSort() const
	{
		return m_useWaveSort;
	}
	uint64_t GpuMemoryBytes() const
	{
		return m_splatBytes + m_targetBytes + m_sorter.GpuMemoryBytes();
	}

  private:
	void DestroyTargetBuffers(rojoRHI::Device &device);

	uint32_t m_maxSplats            = 0;
	uint32_t m_activeSplats         = 0;
	uint32_t m_width                = 0;
	uint32_t m_height               = 0;
	uint32_t m_maxPixels            = 0;
	uint32_t m_maxTiles             = 0;
	uint32_t m_tileInstanceCapacity = 0;
	bool     m_useWaveSort          = false;
	uint64_t m_splatBytes           = 0;
	uint64_t m_targetBytes          = 0;

	rojoRHI::Buffer m_posOpacity;
	rojoRHI::Buffer m_logScale;
	rojoRHI::Buffer m_quat;
	rojoRHI::Buffer m_shDC;
	rojoRHI::Buffer m_shRest;

	rojoRHI::Buffer m_adamGeom;
	rojoRHI::Buffer m_adamShDC;
	rojoRHI::Buffer m_adamShRest;

	rojoRHI::Buffer m_gaussians;
	rojoRHI::Buffer m_grad2D;
	rojoRHI::Buffer m_densifyStats;
	rojoRHI::Buffer m_activeCount;
	rojoRHI::Buffer m_debugGrads;

	RadixSorter     m_sorter;
	rojoRHI::Buffer m_instanceCounter;
	rojoRHI::Buffer m_instanceArgs;
	rojoRHI::Buffer m_tileRanges;
	rojoRHI::Buffer m_scheduleHist;
	rojoRHI::Buffer m_tileOrder;
	rojoRHI::Buffer m_tileArgs;

	rojoRHI::Buffer m_outColor;
	rojoRHI::Buffer m_dL_dPixels;
	rojoRHI::Buffer m_pixelLastContrib;
};

}        // namespace msplat::rojo::train
