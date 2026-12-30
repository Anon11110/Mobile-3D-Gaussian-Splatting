#pragma once

#include "train_buffers.h"
#include "train_types.h"
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

struct TrainBackwardOptions
{
	bool forceNoWaveOps = false;        // Forces portable TGSM tree reduction even when Capabilities::waveOps == true
};

// Differentiable 3DGS backward pass:
//   1. Zero grad2D -> TrainBackwardTile (WaveActiveSum or portable TGSM reduce + int32 fixed-point scatter)
//   2. TrainBackwardStep (atomic-free 1-thread/splat: Cholesky -> EWA -> factored K -> SH -> fused FP16 Adam)
// Owned by Track 1 (train-kernels-author).
class TrainBackward
{
  public:
	static rojoRHI::Result<TrainBackward> Create(rojoRHI::Device &device, const TrainBackwardOptions &options = {});
	void                                  Destroy(rojoRHI::Device &device);

	bool UsesWaveOps() const
	{
		return m_useWaveOps;
	}

	// Records the complete backward + fused Adam (or debugGrads dump) pass on `list`.
	// Expects OutColor(), PixelLastContrib(), and DL_DPixels() to be ready for compute reads.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	            const TrainCamera &camera, const TrainStepParams &params);

  private:
	bool              m_useWaveOps = false;
	rojoRHI::Pipeline m_backwardTile;
	rojoRHI::Pipeline m_backwardStep;
};

}        // namespace msplat::rojo::train
