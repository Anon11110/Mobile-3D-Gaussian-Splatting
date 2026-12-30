#include "mobile_ppw.h"

#include <algorithm>
#include <cmath>

namespace msplat::rojo
{

namespace
{

// Published LPDDR5X system R/W energy anchor: 12 pJ/bit = 96 mJ/GB = 0.096 mJ/MB (decimal 1e6 B/MB).
constexpr double kBytesPerMb     = 1e6;
constexpr double kLpddr5xMjPerMb = static_cast<double>(kProfileAppleA18Pro.dramPjPerBit) * 8.0 * 1e-3;

// Closed-loop Auto-Budget governor hysteresis constants:
//   - Fast downshift on overshoot (> 1.05x target) after a 4-frame GPU pipeline settle window.
//   - Stable 30-frame cooldown + 30 consecutive below-threshold frames (< 0.85x target) before stepping up -> 0 flicker.
constexpr float    kOvershootRatio        = 1.05f;
constexpr float    kHeadroomRatio         = 0.85f;
constexpr float    kEmaAlphaRise          = 0.25f;
constexpr float    kEmaAlphaFall          = 0.12f;
constexpr uint32_t kUpshiftCooldownFrames = 30u;
constexpr uint32_t kDownshiftSettleFrames = 4u;
constexpr uint32_t kUpshiftStableFrames   = 30u;

float Lerp(float a, float b, float t)
{
	return a + (b - a) * t;
}

// Smoothly interpolates all 6 inference PPW knobs across quality q in [0.0 .. 1.0]:
//   q = 1.0   -> Ultra     (reference quality, foveation off)
//   q = 2/3   -> Balanced  (handheld default)
//   q = 1/3   -> Eco       (sustained thermal-safe)
//   q = 0.0   -> Max-PPW   (maximum battery / XR PPW)
MobilePpwTuning TuningForQuality(float quality)
{
	const float q = std::clamp(quality, 0.0f, 1.0f);
	if (q >= 0.999f)
	{
		return TuningForPreset(MobilePpwPreset::Ultra);
	}

	const MobilePpwTuning ultra    = TuningForPreset(MobilePpwPreset::Ultra);
	const MobilePpwTuning balanced = TuningForPreset(MobilePpwPreset::Balanced);
	const MobilePpwTuning eco      = TuningForPreset(MobilePpwPreset::Eco);
	const MobilePpwTuning maxPpw   = TuningForPreset(MobilePpwPreset::MaxPpw);

	auto lerpTuning = [](const MobilePpwTuning &lo, const MobilePpwTuning &hi, float t) -> MobilePpwTuning {
		return {
		    .foveationEnabled   = true,
		    .foveaInnerRadius   = Lerp(lo.foveaInnerRadius, hi.foveaInnerRadius, t),
		    .foveaOuterRadius   = Lerp(lo.foveaOuterRadius, hi.foveaOuterRadius, t),
		    .shLodPixels        = Lerp(lo.shLodPixels, hi.shLodPixels, t),
		    .ellipseTightness   = Lerp(lo.ellipseTightness, hi.ellipseTightness, t),
		    .transmittanceStop  = Lerp(lo.transmittanceStop, hi.transmittanceStop, t),
		    .alphaCullThreshold = Lerp(lo.alphaCullThreshold, hi.alphaCullThreshold, t),
		};
	};

	const float scaled = q * 3.0f;        // [0, 3)
	if (scaled <= 1.0f)
	{
		return lerpTuning(maxPpw, eco, scaled);
	}
	if (scaled <= 2.0f)
	{
		return lerpTuning(eco, balanced, scaled - 1.0f);
	}

	// Between Balanced (2/3) and Ultra (1.0): expand foveation rings smoothly past the screen corners before turning off.
	MobilePpwTuning ultraEdge  = ultra;
	ultraEdge.foveationEnabled = true;
	ultraEdge.foveaInnerRadius = 1.15f;
	ultraEdge.foveaOuterRadius = 1.50f;
	return lerpTuning(balanced, ultraEdge, scaled - 2.0f);
}

int LevelForPreset(MobilePpwPreset preset)
{
	switch (preset)
	{
		case MobilePpwPreset::Balanced:
			return 1;
		case MobilePpwPreset::Eco:
			return 2;
		case MobilePpwPreset::MaxPpw:
			return 3;
		case MobilePpwPreset::Ultra:
		case MobilePpwPreset::AutoBudget:
		case MobilePpwPreset::Custom:
		default:
			return 0;
	}
}

int ThermalFloorLevel(profiling::ThermalState thermal)
{
	switch (thermal)
	{
		case profiling::ThermalState::Fair:
			return 1;        // >= Balanced
		case profiling::ThermalState::Serious:
			return 2;        // >= Eco
		case profiling::ThermalState::Critical:
			return 3;        // Max-PPW
		case profiling::ThermalState::Nominal:
		case profiling::ThermalState::Unknown:
		default:
			return 0;
	}
}

bool IsThermallyConstrained(profiling::ThermalState thermal)
{
	return thermal == profiling::ThermalState::Fair ||
	       thermal == profiling::ThermalState::Serious ||
	       thermal == profiling::ThermalState::Critical;
}

}        // namespace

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

MobilePpwMetrics EstimateMobilePpwMetrics(const ComputeRasterStats &stats, rojoRHI::Extent2D extent, uint32_t totalSceneSplats,
                                          double gpuMs, bool hasUiInPass, bool hasDepthOccluder,
                                          const profiling::GpuTelemetrySample &telemetry)
{
	MobilePpwMetrics m{};
	m.stats            = stats;
	m.totalSceneSplats = totalSceneSplats;
	m.gpuMs            = (gpuMs > 0.0 && std::isfinite(gpuMs)) ? gpuMs : 0.0;
	m.fps              = m.gpuMs > 0.0 ? (1000.0 / m.gpuMs) : 0.0;
	m.telemetry        = telemetry;
	m.valid            = stats.valid;

	if (!stats.valid)
	{
		return m;
	}

	const double pixels = static_cast<double>(extent.width) * static_cast<double>(extent.height);
	const double nScene = static_cast<double>(totalSceneSplats);
	const double nVis   = static_cast<double>(stats.visibleSplats);
	const double nSh    = static_cast<double>(stats.shEvalSplats);
	const double nOcc   = static_cast<double>(stats.occludedSplats);
	const double pPairs = static_cast<double>(stats.activePairs);
	const double tAct   = static_cast<double>(stats.activeTiles);

	const uint32_t derivedTiles =
	    ((extent.width + ComputeRaster::kTileWidth - 1u) / ComputeRaster::kTileWidth) *
	    ((extent.height + ComputeRaster::kTileHeight - 1u) / ComputeRaster::kTileHeight);
	const double tTot      = static_cast<double>(stats.totalTiles > 0u ? stats.totalTiles : derivedTiles);
	const double kPasses   = static_cast<double>(stats.sortPasses > 0u ? stats.sortPasses : 4u);
	const double outputBpp = static_cast<double>(stats.outputBpp > 0u ? stats.outputBpp : 4u);

	// 1. Preprocess: pos+opacity (16 B/splat) + cov/scale/rot (16 B/frustum-visible) + SH rest (55 B/SH-eval) +
	//    Gaussian2D write (24 B/visible) + tile pairs write (8 B/pair).
	const double nPos = nScene > 0.0 ? std::min(nScene, nVis + nOcc) : (nVis + nOcc);
	const double bPre = 16.0 * nScene + 16.0 * nPos + 55.0 * nSh + 24.0 * nVis + 8.0 * pPairs;

	// 2. Radix sort: 24 B/pair/pass (8 B hist read + 8 B scatter read + 8 B scatter write) * K passes.
	const double bSort = 24.0 * kPasses * pPairs;

	// 3. IdentifyRanges (8*P + 4*P + 8*T_tot) + TileSchedule (8*T_tot + 4*T_act).
	const double bRanges = 12.0 * pPairs + 16.0 * tTot + 4.0 * tAct;

	// 4. Tile rasterizer: sortedSplats (4*P) + Gaussian2D [L2-hit 24*min(N_vis, P) .. L2-miss 24*P].
	const double bTileMin = 4.0 * pPairs + 24.0 * std::min(nVis, pPairs);
	const double bTileMax = 4.0 * pPairs + 24.0 * pPairs;

	// 5. Output + Composite framebuffer: ComputeRaster write (outputBpp) + Composite sample (outputBpp) +
	//    Swapchain store (4 B/px); if UI is not merged into the single pass, add separate swapchain load+store (+8 B/px).
	const double bFb = (2.0 * outputBpp + 4.0 + (hasUiInPass ? 0.0 : 8.0)) * pixels;

	// 6. Optional Hi-Z depth occluder: D32Float (4 B/px) + tileMaxDepth (4 B/tile).
	const double bHiz = hasDepthOccluder ? (4.0 * pixels + 4.0 * tTot) : 0.0;

	m.precomputeMb           = bPre / kBytesPerMb;
	m.sortMb                 = bSort / kBytesPerMb;
	m.rangesScheduleMb       = bRanges / kBytesPerMb;
	m.tileRasterMinMb        = bTileMin / kBytesPerMb;
	m.tileRasterMaxMb        = bTileMax / kBytesPerMb;
	m.framebufferCompositeMb = bFb / kBytesPerMb;
	m.hizDepthMb             = bHiz / kBytesPerMb;

	m.totalDramMinMb     = m.precomputeMb + m.sortMb + m.rangesScheduleMb + m.tileRasterMinMb + m.framebufferCompositeMb + m.hizDepthMb;
	m.totalDramMaxMb     = m.precomputeMb + m.sortMb + m.rangesScheduleMb + m.tileRasterMaxMb + m.framebufferCompositeMb + m.hizDepthMb;
	m.totalDramNominalMb = 0.5 * (m.totalDramMinMb + m.totalDramMaxMb);

	// Measured-counter LPDDR5X DRAM energy (@ 0.096 mJ/MB = 12 pJ/bit nominal).
	m.dramEnergyMinMj     = m.totalDramMinMb * kLpddr5xMjPerMb;
	m.dramEnergyMaxMj     = m.totalDramMaxMb * kLpddr5xMjPerMb;
	m.dramEnergyNominalMj = m.totalDramNominalMb * kLpddr5xMjPerMb;

	// Clearly-labelled modelled mobile SoC energy (E_total = E_dram + P_dyn_W * t_frame_ms) and PPW (FPS/W = 1000 / E_total_mJ).
	if (m.gpuMs > 0.0)
	{
		m.a18ProTotalMj      = m.dramEnergyNominalMj + static_cast<double>(kProfileAppleA18Pro.dynamicPowerWatts) * m.gpuMs;
		m.a18ProFpsPerWatt   = m.a18ProTotalMj > 0.0 ? (1000.0 / m.a18ProTotalMj) : 0.0;
		m.sd8EliteTotalMj    = m.dramEnergyNominalMj + static_cast<double>(kProfileSnapdragon8Elite.dynamicPowerWatts) * m.gpuMs;
		m.sd8EliteFpsPerWatt = m.sd8EliteTotalMj > 0.0 ? (1000.0 / m.sd8EliteTotalMj) : 0.0;
	}

	return m;
}

void MobilePpwGovernor::Reset(MobilePpwPreset preset, float targetMs)
{
	m_targetMs       = (targetMs > 0.0f && std::isfinite(targetMs)) ? targetMs : 8.33f;
	m_smoothedMs     = 0.0f;
	m_cooldownFrames = 0;
	m_belowFrames    = 0;
	m_level          = LevelForPreset(preset);
}

MobilePpwTuning MobilePpwGovernor::Update(MobilePpwPreset preset, float targetMs, double frameGpuMs,
                                          profiling::ThermalState thermal)
{
	if (targetMs > 0.0f && std::isfinite(targetMs))
	{
		m_targetMs = targetMs;
	}

	// Keep EMA warm across preset transitions using asymmetric response (fast rise, smooth decay).
	if (frameGpuMs > 0.0 && std::isfinite(frameGpuMs))
	{
		const float sampleMs = static_cast<float>(frameGpuMs);
		if (m_smoothedMs <= 0.0f)
		{
			m_smoothedMs = sampleMs;
		}
		else
		{
			const float alpha = (sampleMs > m_smoothedMs) ? kEmaAlphaRise : kEmaAlphaFall;
			m_smoothedMs += alpha * (sampleMs - m_smoothedMs);
		}
	}

	if (preset != MobilePpwPreset::AutoBudget)
	{
		m_level          = LevelForPreset(preset);
		m_cooldownFrames = 0;
		m_belowFrames    = 0;
		return TuningForPreset(preset);
	}

	if (m_cooldownFrames > 0u)
	{
		--m_cooldownFrames;
	}

	const int  thermalFloor = ThermalFloorLevel(thermal);
	const bool thermalHot   = IsThermallyConstrained(thermal);

	// 1. Immediate thermal cap when macOS/mobile thermalState >= Fair (Serious/Critical forces steeper cap).
	// While thermally constrained, keep the upshift cooldown armed so recovery waits a full cooldown after cooling.
	if (m_level < thermalFloor)
	{
		m_level          = thermalFloor;
		m_cooldownFrames = kUpshiftCooldownFrames;
		m_belowFrames    = 0;
	}
	else if (thermalHot)
	{
		m_cooldownFrames = kUpshiftCooldownFrames;
		m_belowFrames    = 0;
		if (m_targetMs > 0.0f && m_smoothedMs > m_targetMs * kOvershootRatio && m_level < 3)
		{
			++m_level;
		}
	}
	// 2. Fast downshift on frame-time budget overshoot (> 1.05x target) once previous step's GPU latency settles.
	else if (m_targetMs > 0.0f && m_smoothedMs > m_targetMs * kOvershootRatio)
	{
		m_belowFrames = 0;
		if (m_level < 3 && m_cooldownFrames <= (kUpshiftCooldownFrames - kDownshiftSettleFrames))
		{
			++m_level;
			m_cooldownFrames = kUpshiftCooldownFrames;
		}
	}
	// 3. Slow step-up only after full 30-frame cooldown AND 30 consecutive stable frames below 0.85x target at Nominal thermal.
	else if (!thermalHot && m_level > thermalFloor && m_targetMs > 0.0f &&
	         m_smoothedMs > 0.0f && m_smoothedMs < m_targetMs * kHeadroomRatio)
	{
		if (m_cooldownFrames == 0u)
		{
			++m_belowFrames;
			if (m_belowFrames >= kUpshiftStableFrames)
			{
				--m_level;
				m_cooldownFrames = kUpshiftCooldownFrames;
				m_belowFrames    = 0;
			}
		}
	}
	else
	{
		m_belowFrames = 0;
	}

	const float quality = 1.0f - static_cast<float>(m_level) / 3.0f;
	return TuningForQuality(quality);
}

}        // namespace msplat::rojo
