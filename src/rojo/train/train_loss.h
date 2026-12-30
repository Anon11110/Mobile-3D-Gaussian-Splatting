#pragma once

#include "train_buffers.h"
#include "train_types.h"
#include <array>
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

// Fused photometric loss (L1 + L2 + 3x3 separable Gaussian SSIM with TGSM halo), scalar reduction,
// and 3-slot asynchronous GPU->CPU readback ring for zero-stall training metrics.
// Owned by Track 2 (train-optim-author).
class TrainLoss
{
  public:
	static constexpr uint32_t kReadbackSlots = 3;

	static rojoRHI::Result<TrainLoss> Create(rojoRHI::Device &device, uint32_t maxWidth, uint32_t maxHeight);
	void                              Destroy(rojoRHI::Device &device);

	// Computes dL_dPixels into buffers.DL_DPixels() and reduces mean (totalLoss, l1, 1-ssim, mse) into m_totalLoss.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainBuffers &buffers,
	            rojoRHI::Buffer gtBuffer, uint64_t gtByteOffset, uint32_t width, uint32_t height,
	            const TrainLossParams &params);

	// Direct-buffer overload usable independently of TrainBuffers (e.g. unit tests and standalone evaluation).
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Buffer predColor,
	            rojoRHI::Buffer gtBuffer, uint64_t gtByteOffset, rojoRHI::Buffer dL_dPixels,
	            uint32_t width, uint32_t height, const TrainLossParams &params);

	// Copies the reduced float4 loss metrics into readback ring slot (`slot % kReadbackSlots`).
	void RecordReadback(rojoRHI::CommandList &list, uint32_t slot);

	// Reads completed metrics from readback slot (`slot % kReadbackSlots`) after fence completion.
	TrainLossMetrics ReadMetrics(rojoRHI::Device &device, uint32_t slot) const;

	rojoRHI::Buffer TotalLossBuffer() const
	{
		return m_totalLoss;
	}
	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}

  private:
	uint32_t                                    m_maxTiles = 0;
	uint64_t                                    m_gpuBytes = 0;
	rojoRHI::Pipeline                           m_lossTile;
	rojoRHI::Pipeline                           m_lossReduce;
	rojoRHI::Buffer                             m_tileLoss;
	rojoRHI::Buffer                             m_totalLoss;
	std::array<rojoRHI::Buffer, kReadbackSlots> m_readbacks;
};

}        // namespace msplat::rojo::train
