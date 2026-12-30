#pragma once

#include "compute_raster.h"
#include <cstdint>
#include <msplat/core/profiling/gpu_telemetry.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// Mobile Performance-Per-Watt (PPW) operating presets for ComputeRaster.
enum class MobilePpwPreset : uint8_t
{
	Custom     = 0,
	Ultra      = 1,        // Reference quality (foveation off, SH3, tightness 1.0, stop 1/255)
	Balanced   = 2,        // Handheld default (fovea 0.55/0.85, shLod 3px, tightness 0.85, stop 1/128)
	Eco        = 3,        // Sustained thermal-safe (fovea 0.40/0.72, shLod 6px, tightness 0.70, stop 1/64)
	MaxPpw     = 4,        // Maximum battery/XR PPW (fovea 0.28/0.55, shLod 10px, tightness 0.55, stop 1/32)
	AutoBudget = 5,        // Closed-loop governor targeting targetFrameMs + thermal state with hysteresis
};

const char *MobilePpwPresetName(MobilePpwPreset preset);

// Concrete rendering parameters produced by a preset or MobilePpwGovernor.
struct MobilePpwTuning
{
	bool  foveationEnabled   = false;
	float foveaInnerRadius   = 0.0f;
	float foveaOuterRadius   = 0.0f;
	float shLodPixels        = 0.0f;
	float ellipseTightness   = 1.0f;
	float transmittanceStop  = 1.0f / 255.0f;
	float alphaCullThreshold = 1.0f / 255.0f;
};

MobilePpwTuning TuningForPreset(MobilePpwPreset preset);

// Published LPDDR5X / mobile SoC energy model anchors (clearly distinguished from hardware counters).
struct MobilePpwEnergyProfile
{
	const char *name              = "";
	float       dramPjPerBit      = 12.0f;        // 12 pJ/bit = 96 mJ/GB = 0.096 mJ/MB nominal LPDDR5X system R/W
	float       dynamicPowerWatts = 3.0f;         // Sustained GPU dynamic compute/fixed-function envelope
};

inline constexpr MobilePpwEnergyProfile kProfileAppleA18Pro{.name = "Apple A18 Pro (est. 3W GPU)", .dramPjPerBit = 12.0f, .dynamicPowerWatts = 3.0f};
inline constexpr MobilePpwEnergyProfile kProfileSnapdragon8Elite{.name = "Snapdragon 8 Elite (est. 5W SoC)", .dramPjPerBit = 12.0f, .dynamicPowerWatts = 5.0f};

// Combined measured GPU counter breakdown, exact LPDDR5X DRAM bandwidth/energy, and labelled mobile SoC projections.
struct MobilePpwMetrics
{
	// Hardware-measured GPU counters (exact from ComputeRasterStats)
	ComputeRasterStats stats{};
	uint32_t           totalSceneSplats = 0;

	// Exact per-pass DRAM bandwidth breakdown (MB/frame, decimal 1e6 B = 1 MB)
	double precomputeMb           = 0.0;
	double sortMb                 = 0.0;
	double rangesScheduleMb       = 0.0;
	double tileRasterMinMb        = 0.0;        // Best-case L2-resident Gaussian2D (24 * visibleSplats)
	double tileRasterMaxMb        = 0.0;        // Worst-case uncached Gaussian2D (24 * activePairs)
	double framebufferCompositeMb = 0.0;
	double hizDepthMb             = 0.0;
	double totalDramMinMb         = 0.0;
	double totalDramMaxMb         = 0.0;
	double totalDramNominalMb     = 0.0;        // Midpoint L2 hit model

	// Measured-counter LPDDR5X DRAM energy (@ 0.096 mJ/MB = 12 pJ/bit nominal)
	double dramEnergyMinMj     = 0.0;
	double dramEnergyMaxMj     = 0.0;
	double dramEnergyNominalMj = 0.0;

	// Frame timing & clearly-labelled modelled mobile SoC energy / PPW projections
	double gpuMs              = 0.0;
	double fps                = 0.0;
	double a18ProTotalMj      = 0.0;
	double a18ProFpsPerWatt   = 0.0;
	double sd8EliteTotalMj    = 0.0;
	double sd8EliteFpsPerWatt = 0.0;

	// Host non-root GPU/thermal telemetry snapshot
	profiling::GpuTelemetrySample telemetry{};
	bool                          valid = false;
};

MobilePpwMetrics EstimateMobilePpwMetrics(const ComputeRasterStats &stats, rojoRHI::Extent2D extent, uint32_t totalSceneSplats,
                                          double gpuMs, bool hasUiInPass, bool hasDepthOccluder,
                                          const profiling::GpuTelemetrySample &telemetry = {});

// Closed-loop Mobile PPW & thermal governor with asymmetric hysteresis (fast downshift, cooled-down upshift, 0 flicker).
class MobilePpwGovernor
{
  public:
	void Reset(MobilePpwPreset preset = MobilePpwPreset::Ultra, float targetMs = 8.33f);

	// Advances the governor by one frame and returns smoothly-adjusted MobilePpwTuning.
	MobilePpwTuning Update(MobilePpwPreset preset, float targetMs, double frameGpuMs,
	                       profiling::ThermalState thermal = profiling::ThermalState::Unknown);

	int Level() const
	{
		return m_level;
	}        // 0 = Ultra, 1 = Balanced, 2 = Eco, 3 = MaxPpw
	float SmoothedGpuMs() const
	{
		return m_smoothedMs;
	}
	float TargetMs() const
	{
		return m_targetMs;
	}

  private:
	int      m_level          = 0;
	float    m_targetMs       = 8.33f;
	float    m_smoothedMs     = 0.0f;
	uint32_t m_cooldownFrames = 0;
	uint32_t m_belowFrames    = 0;
};

}        // namespace msplat::rojo
