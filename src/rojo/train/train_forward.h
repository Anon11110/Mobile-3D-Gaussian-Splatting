#pragma once

#include "train_buffers.h"
#include "train_types.h"
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

// Differentiable 3DGS forward pass: TrainPreprocess -> RadixSorter -> TrainIdentifyRanges -> TileSchedule ->
// TrainClearOutput -> TrainForwardTile (16x8, writing exact FP32 outColor + pixelLastContrib).
// Owned by Track 1 (train-kernels-author).
class TrainForward
{
  public:
	static rojoRHI::Result<TrainForward> Create(rojoRHI::Device &device);
	void                                 Destroy(rojoRHI::Device &device);

	// Records the complete differentiable forward pass on `list` (outside a render pass).
	// Leaves OutColor() and PixelLastContrib() last written by compute shaders.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	            const TrainCamera &camera, const TrainForwardParams &params);

  private:
	rojoRHI::Pipeline m_preprocess;
	rojoRHI::Pipeline m_writeInstanceArgs;
	rojoRHI::Pipeline m_identifyRanges;
	rojoRHI::Pipeline m_tileHistogram;
	rojoRHI::Pipeline m_tileScanReverse;
	rojoRHI::Pipeline m_tileScatter;
	rojoRHI::Pipeline m_clearOutput;
	rojoRHI::Pipeline m_forwardTile;
};

}        // namespace msplat::rojo::train
