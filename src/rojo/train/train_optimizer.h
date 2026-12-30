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

	// Returns true when optimizer-guided quantile pruning should activate on a densify step.
	static bool ShouldQuantilePrune(const TrainConfig &config, uint32_t step);

	// Returns true when multiplicative opacity decay should run right after `step`.
	static bool ShouldDecayOpacity(const TrainConfig &config, uint32_t step);

	// Scale converting user-facing lateOpacityRegWeight (frozen default 0.002f) to pixel-normalized
	// Adam gradient units (effective 5e-7f). Raw 0.002f inside Adam dwarfs ~1e-5 photometric grads.
	static constexpr float kLateOpacityRegScale = 2.5e-4f;

	// Returns true when windowed late-stage binary-entropy opacity regularization is active at `step`.
	static bool IsLateOpacityRegActive(const TrainConfig &config, uint32_t step);

	// Exponential log-linear position learning rate decay (standard 3DGS schedule).
	static float ExponentialLr(float lrInit, float lrFinal, uint32_t step, uint32_t maxSteps);

	// Adam first-moment bias correction 1 / (1 - beta1^t) for 1-based step t.
	static float InvBiasCorr1(float beta1, uint32_t step);

	// Adam second-moment sqrt bias correction 1 / sqrt(1 - beta2^t) for 1-based step t.
	static float InvSqrtBiasCorr2(float beta2, uint32_t step);
};

}        // namespace msplat::rojo::train
