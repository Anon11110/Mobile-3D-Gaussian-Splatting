#include "train_optimizer.h"

#include <algorithm>
#include <cmath>

namespace msplat::rojo::train
{

namespace
{

struct ResolvedSchedule
{
	uint32_t resStep1     = 0;
	uint32_t resStep2     = 0;
	uint32_t densifyStart = 0;
	uint32_t densifyStop  = 0;
	uint32_t densifyInt   = 0;
	uint32_t pruneStep1   = 0;
	uint32_t pruneStep2   = 0;
	uint32_t decayStep1   = 0;
	uint32_t decayStep2   = 0;
	bool     explicitAuto = false;
};

uint32_t SnapToDensifyStep(uint32_t target, uint32_t start, uint32_t stop, uint32_t interval)
{
	if (interval == 0 || stop < start)
	{
		return 0;
	}
	const uint32_t clamped = std::clamp(target, start, stop);
	const uint32_t offset  = (clamped - start + interval / 2u) / interval;
	uint32_t       snapped = start + offset * interval;
	if (snapped > stop)
	{
		snapped = start + ((stop - start) / interval) * interval;
	}
	return snapped;
}

ResolvedSchedule ResolveSchedule(const TrainConfig &config)
{
	const TrainHyperParams &h     = config.hyper;
	const uint32_t          total = std::max(config.totalSteps, 1u);
	ResolvedSchedule        s{};

	// Progressive resolution: honor explicit step overrides; when both are 0 and enabled, scale proportionally.
	if (h.progressiveResStep1 > 0 || h.progressiveResStep2 > 0)
	{
		s.resStep1 = h.progressiveResStep1;
		s.resStep2 = h.progressiveResStep2;
	}
	else if (h.enableProgressiveRes && total >= 200u)
	{
		s.resStep1 = std::max(1u, (total * 15u) / 100u);
		s.resStep2 = std::max(s.resStep1 + 1u, (total * 35u) / 100u);
	}

	// Densification window & interval: 0 means proportional auto-schedule (~14 balanced events across [6%..75%]).
	s.densifyInt = (h.densifyInterval > 0) ? h.densifyInterval : std::max(20u, total / 20u);
	s.densifyStart =
	    (h.densifyStartStep > 0) ? h.densifyStartStep : std::max(std::min(40u, total / 4u), (total * 6u) / 100u);
	s.densifyStop = (h.densifyStopStep > 0) ? h.densifyStopStep : (total * 75u) / 100u;
	if (s.densifyStart == 0u)
	{
		s.densifyStart = std::min(s.densifyInt, total);
	}

	// Align auto start to a clean multiple when both start & interval were auto.
	if (h.densifyStartStep == 0 && h.densifyInterval == 0 && s.densifyInt > 0)
	{
		s.explicitAuto = true;
	}

	// Quantile pruning runs only at 2 scheduled milestones (~50% and ~75% of totalSteps) snapped onto densify steps,
	// avoiding the early splat collapse caused by pruning on every single densification interval.
	if (h.enableDensify && s.densifyStop >= s.densifyStart && s.densifyInt > 0)
	{
		if (total >= 200u)
		{
			s.pruneStep1 = SnapToDensifyStep((total * 50u) / 100u, s.densifyStart, s.densifyStop, s.densifyInt);
			s.pruneStep2 = SnapToDensifyStep(s.densifyStop, s.densifyStart, s.densifyStop, s.densifyInt);
		}
		else
		{
			// Short runs (< 200 steps): single gentle quantile prune near the end of the densify window.
			s.pruneStep2 = SnapToDensifyStep(s.densifyStop, s.densifyStart, s.densifyStop, s.densifyInt);
		}

		// Auto opacity decay: gentle 0.9x decay at ~30% and ~60% of totalSteps (never at the final densify step).
		if (h.opacityDecayStep == 0 && total >= 300u)
		{
			s.decayStep1 = (total * 30u) / 100u;
			s.decayStep2 = (total * 60u) / 100u;
		}
	}

	return s;
}

uint32_t ResolveShDegree(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	if (h.shDegreeMax == 0u)
	{
		return 0u;
	}
	if (h.shWarmupInterval > 0u)
	{
		return std::min(h.shDegreeMax, step / h.shWarmupInterval);
	}
	// Proportional InstantGS-style SH warmup: 0->1 at 15%, 1->2 at 35%, 2->3 at 55% of totalSteps.
	const uint32_t total = std::max(config.totalSteps, 1u);
	uint32_t       deg   = 0u;
	if (step >= (total * 15u) / 100u)
	{
		deg = 1u;
	}
	if (step >= (total * 35u) / 100u)
	{
		deg = 2u;
	}
	if (step >= (total * 55u) / 100u)
	{
		deg = 3u;
	}
	return std::min(h.shDegreeMax, deg);
}

}        // namespace

float TrainOptimizer::ExponentialLr(float lrInit, float lrFinal, uint32_t step, uint32_t maxSteps)
{
	if (maxSteps == 0 || lrInit <= 0.0f || lrFinal <= 0.0f)
	{
		return lrInit;
	}
	const float t = std::clamp(static_cast<float>(step) / static_cast<float>(maxSteps), 0.0f, 1.0f);
	return std::exp(std::log(lrInit) * (1.0f - t) + std::log(lrFinal) * t);
}

float TrainOptimizer::InvBiasCorr1(float beta1, uint32_t step)
{
	const uint32_t t     = std::max(step, 1u);
	const double   denom = std::max(1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(t)), 1e-12);
	return static_cast<float>(1.0 / denom);
}

float TrainOptimizer::InvSqrtBiasCorr2(float beta2, uint32_t step)
{
	const uint32_t t     = std::max(step, 1u);
	const double   denom = std::max(1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(t)), 1e-12);
	return static_cast<float>(1.0 / std::sqrt(denom));
}

TrainStepParams TrainOptimizer::BuildStepParams(const TrainConfig &config, uint32_t step, float sceneExtent,
                                                const float bgColor[3])
{
	const TrainHyperParams &h         = config.hyper;
	const ResolvedSchedule  sched     = ResolveSchedule(config);
	const float             extent    = std::max(sceneExtent, 1e-3f);
	const bool              inDensify = h.enableDensify && step >= sched.densifyStart && step <= sched.densifyStop;

	TrainStepParams p{};
	p.globalStep        = std::max(step, 1u);
	p.activeShDegree    = ResolveShDegree(config, step);
	p.enableSplatFilter = h.enableSplatFilter ? 1u : 0u;
	p.bgColor[0]        = bgColor[0];
	p.bgColor[1]        = bgColor[1];
	p.bgColor[2]        = bgColor[2];
	p.lrPos             = ExponentialLr(h.lrPosInit * extent, h.lrPosFinal * extent, step, config.totalSteps);
	p.lrOpacity         = h.lrOpacity;
	p.lrScale           = ExponentialLr(h.lrScale, h.lrScaleFinal > 0.0f ? h.lrScaleFinal : h.lrScale, step, config.totalSteps);
	p.lrQuat            = ExponentialLr(h.lrQuat, h.lrQuatFinal > 0.0f ? h.lrQuatFinal : h.lrQuat, step, config.totalSteps);
	p.lrShDC            = h.lrShDC;
	p.lrShRest          = h.lrShRest;
	p.beta1             = h.beta1;
	p.beta2             = h.beta2;
	p.eps               = h.eps;
	// Windowed late-stage binary-entropy opacity reg sharpens floaters toward 0/1 without hurting early p=0.2 splats.
	// Scaled by kLateOpacityRegScale so frozen default 0.002f maps to calibrated 5e-7f in pixel-normalized Adam units
	// (A/B on flowers_1 1K + db/playroom 2K: raw 0.002f drops -2.84..-3.65 dB; 5e-7f gives +0.01 dB & lower render ms).
	const float lateOpacityReg =
	    IsLateOpacityRegActive(config, step) ? (h.lateOpacityRegWeight * kLateOpacityRegScale) : 0.0f;
	p.opacityRegWeight = h.opacityRegWeight + lateOpacityReg;
	// Only apply scale regularization during the active densification phase (off during final polish, matching InstantGS).
	p.scaleRegWeight = (step <= sched.densifyStop) ? h.scaleRegWeight : 0.0f;
	// 2DGS flat-surfel shortest-axis L1 regularizer: active only in the final (1 - flatScaleStartFraction) of steps
	// (default final 50%) with scale floor 5e-4 * sceneExtent to avoid degenerate collapse.
	const double   flatFrac      = std::clamp(static_cast<double>(h.flatScaleStartFraction), 0.0, 1.0);
	const uint32_t flatStartStep = static_cast<uint32_t>(std::lround(static_cast<double>(std::max(config.totalSteps, 1u)) * flatFrac));
	const bool     flatActive    = (h.flatScaleRegWeight > 0.0f) && (step >= flatStartStep);
	p.flatScaleRegWeight         = flatActive ? h.flatScaleRegWeight : 0.0f;
	p.flatScaleMin               = flatActive ? (5e-4f * extent) : 0.0f;
	p.compactBoxMult             = (h.compactBoxMult > 0.0f) ? h.compactBoxMult : 1.0f;
	p.minLogScale                = -12.0f;
	p.maxLogScale                = std::log(std::max(extent * 2.0f, 0.25f));
	p.skipAdam                   = false;
	p.accumDensify               = inDensify;
	p.enableReg                  = (p.opacityRegWeight > 0.0f) || (p.scaleRegWeight > 0.0f) || (p.flatScaleRegWeight > 0.0f);

	if (sched.resStep1 > 0 && step < sched.resStep1)
	{
		p.mipLevel = 2;
	}
	else if (sched.resStep2 > 0 && step < sched.resStep2)
	{
		p.mipLevel = 1;
	}
	else
	{
		p.mipLevel = 0;
	}
	return p;
}

TrainForwardParams TrainOptimizer::BuildForwardParams(const TrainStepParams &stepParams)
{
	TrainForwardParams f{};
	f.activeShDegree    = stepParams.activeShDegree;
	f.enableSplatFilter = stepParams.enableSplatFilter;
	f.minLogScale       = stepParams.minLogScale;
	f.maxLogScale       = stepParams.maxLogScale;
	f.bgColor[0]        = stepParams.bgColor[0];
	f.bgColor[1]        = stepParams.bgColor[1];
	f.bgColor[2]        = stepParams.bgColor[2];
	f.compactBoxMult    = (stepParams.compactBoxMult > 0.0f) ? stepParams.compactBoxMult : 1.0f;
	f.uncappedEllipseT  = (f.compactBoxMult >= 1.0f);
	f.emitScopes        = stepParams.emitScopes;
	return f;
}

TrainLossParams TrainOptimizer::BuildLossParams(const TrainConfig &config)
{
	TrainLossParams l{};
	l.lambdaL1   = config.hyper.lambdaL1;
	l.lambdaSsim = config.hyper.enableSsim ? config.hyper.lambdaSsim : 0.0f;
	l.lambdaL2   = config.hyper.lambdaL2;
	l.enableSsim = config.hyper.enableSsim && config.hyper.lambdaSsim > 0.0f;
	l.enableL2   = config.hyper.lambdaL2 > 0.0f;
	return l;
}

TrainDensifyParams TrainOptimizer::BuildDensifyParams(const TrainConfig &config, uint32_t step, float sceneExtent)
{
	const float        extent = std::max(sceneExtent, 1e-3f);
	TrainDensifyParams d{};
	d.gradThreshold       = config.hyper.densifyGradThresh;
	d.splitScaleThreshold = config.hyper.splitScaleFraction * extent;
	d.maxLogScale         = std::log(std::max(extent * 2.0f, 0.25f));
	d.opacityDecay        = config.hyper.opacityDecay;
	d.pruneFraction       = ShouldQuantilePrune(config, step) ? config.hyper.pruneFraction : 0.0f;
	d.prngSeed            = config.seed ^ (step * 2654435761u);
	return d;
}

bool TrainOptimizer::ShouldDensify(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	if (!h.enableDensify || step == 0u)
	{
		return false;
	}
	const ResolvedSchedule sched = ResolveSchedule(config);
	if (sched.densifyInt == 0u || step < sched.densifyStart || step > sched.densifyStop)
	{
		return false;
	}
	// Preserve exact legacy modulo behavior when caller provided an explicit densifyInterval & densifyStartStep.
	if (h.densifyInterval > 0u && h.densifyStartStep > 0u)
	{
		return (step % sched.densifyInt) == 0u;
	}
	return ((step - sched.densifyStart) % sched.densifyInt) == 0u;
}

bool TrainOptimizer::ShouldQuantilePrune(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	if (!h.enableDensify || h.pruneFraction <= 0.0f || step == 0u)
	{
		return false;
	}
	const ResolvedSchedule sched = ResolveSchedule(config);
	return (sched.pruneStep1 > 0u && step == sched.pruneStep1) || (sched.pruneStep2 > 0u && step == sched.pruneStep2);
}

bool TrainOptimizer::ShouldDecayOpacity(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	if (!h.enableDensify || step == 0u)
	{
		return false;
	}
	const ResolvedSchedule sched = ResolveSchedule(config);
	if (h.opacityDecayStep > 0u)
	{
		return step >= sched.densifyStart && step <= sched.densifyStop && (step % h.opacityDecayStep == 0u);
	}
	return (sched.decayStep1 > 0u && step == sched.decayStep1) || (sched.decayStep2 > 0u && step == sched.decayStep2);
}

bool TrainOptimizer::IsLateOpacityRegActive(const TrainConfig &config, uint32_t step)
{
	const uint32_t total = config.totalSteps;
	if (config.hyper.lateOpacityRegWeight <= 0.0f || total < 400u || step == 0u)
	{
		return false;
	}
	const uint32_t w1Start = (total * 52u) / 100u;
	const uint32_t w1End   = (total * 62u) / 100u;
	const uint32_t w2Start = (total * 76u) / 100u;
	const uint32_t w2End   = (total * 88u) / 100u;
	return (step >= w1Start && step <= w1End) || (step >= w2Start && step <= w2End);
}

}        // namespace msplat::rojo::train
