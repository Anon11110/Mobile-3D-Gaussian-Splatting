#include "mobile_ppw.h"

namespace msplat::rojo
{

const char *MobilePpwPresetName(MobilePpwPreset preset)
{
	switch (preset)
	{
		case MobilePpwPreset::Custom:
			return "Custom";
		case MobilePpwPreset::Ultra:
			return "Ultra";
		case MobilePpwPreset::Balanced:
			return "Balanced";
		case MobilePpwPreset::Eco:
			return "Eco";
		case MobilePpwPreset::MaxPpw:
			return "Max-PPW";
		case MobilePpwPreset::AutoBudget:
			return "Auto-Budget";
		default:
			return "Unknown";
	}
}

MobilePpwTuning TuningForPreset(MobilePpwPreset preset)
{
	switch (preset)
	{
		case MobilePpwPreset::Balanced:
			return {.foveationEnabled   = true,
			        .foveaInnerRadius   = 0.55f,
			        .foveaOuterRadius   = 0.85f,
			        .shLodPixels        = 3.0f,
			        .ellipseTightness   = 0.85f,
			        .transmittanceStop  = 1.0f / 128.0f,
			        .alphaCullThreshold = 2.0f / 255.0f};
		case MobilePpwPreset::Eco:
			return {.foveationEnabled   = true,
			        .foveaInnerRadius   = 0.40f,
			        .foveaOuterRadius   = 0.72f,
			        .shLodPixels        = 6.0f,
			        .ellipseTightness   = 0.70f,
			        .transmittanceStop  = 1.0f / 64.0f,
			        .alphaCullThreshold = 3.0f / 255.0f};
		case MobilePpwPreset::MaxPpw:
			return {.foveationEnabled   = true,
			        .foveaInnerRadius   = 0.28f,
			        .foveaOuterRadius   = 0.55f,
			        .shLodPixels        = 10.0f,
			        .ellipseTightness   = 0.55f,
			        .transmittanceStop  = 1.0f / 32.0f,
			        .alphaCullThreshold = 4.0f / 255.0f};
		case MobilePpwPreset::Ultra:
		case MobilePpwPreset::AutoBudget:
		case MobilePpwPreset::Custom:
		default:
			return {};
	}
}

// Wave P0 stub — Track P3 implements exact DRAM MB/frame + LPDDR5X mJ/frame + mobile SoC FPS/W calculation.
MobilePpwMetrics EstimateMobilePpwMetrics(const ComputeRasterStats &stats, rojoRHI::Extent2D, uint32_t totalSceneSplats,
                                          double gpuMs, bool, bool, const profiling::GpuTelemetrySample &telemetry)
{
	MobilePpwMetrics m{};
	m.stats            = stats;
	m.totalSceneSplats = totalSceneSplats;
	m.gpuMs            = gpuMs;
	m.fps              = gpuMs > 0.0 ? 1000.0 / gpuMs : 0.0;
	m.telemetry        = telemetry;
	m.valid            = stats.valid;
	return m;
}

void MobilePpwGovernor::Reset(MobilePpwPreset preset, float targetMs)
{
	m_targetMs       = targetMs;
	m_smoothedMs     = 0.0f;
	m_cooldownFrames = 0;
	m_belowFrames    = 0;
	switch (preset)
	{
		case MobilePpwPreset::Balanced:
			m_level = 1;
			break;
		case MobilePpwPreset::Eco:
			m_level = 2;
			break;
		case MobilePpwPreset::MaxPpw:
			m_level = 3;
			break;
		default:
			m_level = 0;
			break;
	}
}

// Wave P0 stub — Track P3 implements full EMA + thermal + hysteresis state machine.
MobilePpwTuning MobilePpwGovernor::Update(MobilePpwPreset preset, float targetMs, double, profiling::ThermalState)
{
	m_targetMs = targetMs;
	if (preset != MobilePpwPreset::AutoBudget)
	{
		return TuningForPreset(preset);
	}
	return TuningForPreset(MobilePpwPreset::Balanced);
}

}        // namespace msplat::rojo
