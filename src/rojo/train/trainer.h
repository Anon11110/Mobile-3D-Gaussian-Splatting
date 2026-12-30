#pragma once

#include "train_backward.h"
#include "train_buffers.h"
#include "train_densify.h"
#include "train_forward.h"
#include "train_loss.h"
#include "train_types.h"
#include <cstdint>
#include <rojoRHI/RHI.h>
#include <vector>

namespace msplat::rojo::train
{

// High-level batched GPU 3DGS trainer orchestrating TrainForward, TrainLoss, TrainBackward, TrainOptimizer,
// and TrainDensify across 10-32 steps per CommandList submission with async readback metrics.
// Owned by Track 3 (train-data-cli-author).
class Trainer
{
  public:
	static rojoRHI::Result<Trainer> Create(rojoRHI::Device &device, const TrainConfig &config,
	                                       const TrainInitData &initData, const TrainDatasetView &dataset);
	void                            Destroy(rojoRHI::Device &device);

	// Executes `numSteps` training iterations (batched by config.stepsPerBatch) and returns latest metrics.
	rojoRHI::Result<TrainMetrics> RunSteps(rojoRHI::Device &device, uint32_t numSteps);

	// Evaluates all holdout evalViews at `mipLevel` (0 = full res) without modifying parameters.
	rojoRHI::Result<TrainEvalMetrics> Evaluate(rojoRHI::Device &device, uint32_t mipLevel = 0);

	// Profiles a single training step pass-by-pass without mutating persistent training progress.
	rojoRHI::Result<TrainPerPassTimings> ProfileOneStep(rojoRHI::Device &device, uint32_t viewIndex = 0);

	// Renders one camera at its native resolution via TrainForward and reads back packed RGBA8 pixels.
	rojoRHI::Result<std::vector<uint32_t>> RenderViewRgba8(rojoRHI::Device &device, const TrainCamera &camera,
	                                                       uint32_t activeShDegree);

	// Downloads current live FP32 parameters to CPU for PLY export or inspection.
	rojoRHI::Result<TrainInitData> ExtractSplats(rojoRHI::Device &device) const;

	uint32_t CurrentStep() const
	{
		return m_step;
	}
	uint32_t ActiveSplats() const
	{
		return m_buffers.ActiveSplats();
	}
	uint64_t      GpuMemoryBytes() const;
	TrainBuffers &Buffers()
	{
		return m_buffers;
	}

  private:
	uint32_t NextTrainViewIndex();

	TrainConfig            m_config;
	TrainDatasetView       m_dataset;
	std::vector<TrainView> m_trainViewsCopy;
	std::vector<TrainView> m_evalViewsCopy;
	std::vector<uint32_t>  m_viewOrder;
	size_t                 m_viewCursor   = 0;
	uint32_t               m_readbackSlot = 0;
	TrainBuffers           m_buffers;
	TrainForward           m_forward;
	TrainLoss              m_loss;
	TrainBackward          m_backward;
	TrainDensify           m_densify;
	rojoRHI::Fence         m_fence;
	uint64_t               m_fenceValue = 0;
	uint32_t               m_step       = 0;
	uint32_t               m_rngState   = 42;
};

}        // namespace msplat::rojo::train
