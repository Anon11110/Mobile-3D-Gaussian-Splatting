#pragma once

#include "train_types.h"
#include <cstdint>

namespace msplat::rojo::train
{

// Deterministic per-step LR, SH degree, progressive resolution, and regularization schedule builder.
// Pure CPU logic shared by Trainer (Track 3) and tested by Track 2 (train-optim-author).
class TrainOptimizer
{
  public:
	// Builds all per-step hyperparameters for 1-based iteration `step` given `config`, `sceneExtent`, and `bgColor`.
	static TrainStepParams BuildStepParams(const TrainConfig &config, uint32_t step, float sceneExtent,
	                                       const float bgColor[3]);

	// Builds per-step TrainForwardParams aligned with `stepParams`.
	static TrainForwardParams BuildForwardParams(const TrainStepParams &stepParams);

	// Builds per-step TrainLossParams from `config`.
	static TrainLossParams BuildLossParams(const TrainConfig &config);

	// Builds TrainDensifyParams scaled to `sceneExtent` for a densification trigger at `step`.
	static TrainDensifyParams BuildDensifyParams(const TrainConfig &config, uint32_t step, float sceneExtent);

	// Returns true when densify & prune should run right after `step`.
	static bool ShouldDensify(const TrainConfig &config, uint32_t step);

	// Returns true when multiplicative opacity decay should run right after `step`.
	static bool ShouldDecayOpacity(const TrainConfig &config, uint32_t step);

	// Exponential log-linear position learning rate decay (standard 3DGS schedule).
	static float ExponentialLr(float lrInit, float lrFinal, uint32_t step, uint32_t maxSteps);
};

}        // namespace msplat::rojo::train
