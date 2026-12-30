#include "train_optimizer.h"

#include <algorithm>
#include <cmath>

namespace msplat::rojo::train
{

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
	const TrainHyperParams &h      = config.hyper;
	const float             extent = std::max(sceneExtent, 1e-3f);
	TrainStepParams         p{};
	p.globalStep        = std::max(step, 1u);
	p.activeShDegree    = h.shWarmupInterval > 0 ? std::min(h.shDegreeMax, step / h.shWarmupInterval) : h.shDegreeMax;
	p.enableSplatFilter = h.enableSplatFilter ? 1u : 0u;
	p.bgColor[0]        = bgColor[0];
	p.bgColor[1]        = bgColor[1];
	p.bgColor[2]        = bgColor[2];
	p.lrPos             = ExponentialLr(h.lrPosInit * extent, h.lrPosFinal * extent, step, config.totalSteps);
	p.lrOpacity         = h.lrOpacity;
	p.lrScale           = h.lrScale;
	p.lrQuat            = h.lrQuat;
	p.lrShDC            = h.lrShDC;
	p.lrShRest          = h.lrShRest;
	p.beta1             = h.beta1;
	p.beta2             = h.beta2;
	p.eps               = h.eps;
	p.opacityRegWeight  = h.opacityRegWeight;
	p.scaleRegWeight    = h.scaleRegWeight;
	p.minLogScale       = -12.0f;
	p.maxLogScale       = std::log(std::max(extent * 0.25f, 1e-3f));
	p.skipAdam          = false;
	p.accumDensify      = h.enableDensify && step >= h.densifyStartStep && step <= h.densifyStopStep;
	p.enableReg         = (h.opacityRegWeight > 0.0f) || (h.scaleRegWeight > 0.0f);

	if (h.progressiveResStep1 > 0 && step < h.progressiveResStep1)
	{
		p.mipLevel = 2;
	}
	else if (h.progressiveResStep2 > 0 && step < h.progressiveResStep2)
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
	d.maxLogScale         = std::log(std::max(extent * 0.25f, 1e-3f));
	d.opacityDecay        = config.hyper.opacityDecay;
	d.pruneFraction       = config.hyper.pruneFraction;
	d.prngSeed            = config.seed ^ (step * 2654435761u);
	return d;
}

bool TrainOptimizer::ShouldDensify(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	return h.enableDensify && h.densifyInterval > 0 && step >= h.densifyStartStep && step <= h.densifyStopStep &&
	       (step % h.densifyInterval == 0);
}

bool TrainOptimizer::ShouldDecayOpacity(const TrainConfig &config, uint32_t step)
{
	const TrainHyperParams &h = config.hyper;
	return h.enableDensify && h.opacityDecayStep > 0 && step >= h.densifyStartStep && step <= h.densifyStopStep &&
	       (step % h.opacityDecayStep == 0);
}

}        // namespace msplat::rojo::train
