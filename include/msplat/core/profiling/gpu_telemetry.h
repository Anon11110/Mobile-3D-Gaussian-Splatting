#pragma once

#include <cstdint>
#include <string>

namespace msplat::profiling
{

// Matches Apple NSProcessInfoThermalState (offset by +1 so 0 means unknown/unavailable).
enum class ThermalState : uint8_t
{
	Unknown  = 0,
	Nominal  = 1,
	Fair     = 2,
	Serious  = 3,
	Critical = 4,
};

// Non-root runtime GPU utilization, TBDR memory/spill counters, and thermal state snapshot.
struct GpuTelemetrySample
{
	std::string  gpuModel;
	uint32_t     gpuCoreCount           = 0;
	float        deviceUtilizationPct   = -1.0f;        // < 0 when unavailable
	float        rendererUtilizationPct = -1.0f;
	float        tilerUtilizationPct    = -1.0f;
	uint64_t     inUseSystemMemoryBytes = 0;
	uint64_t     allocSystemMemoryBytes = 0;
	uint64_t     allocatedPbBytes       = 0;        // TBDR parameter buffer size
	uint64_t     tiledSceneBytes        = 0;        // TBDR tiled scene size
	uint64_t     splitSceneCount        = 0;        // TBDR partial-render spill counter
	ThermalState thermalState           = ThermalState::Unknown;
	bool         available              = false;
};

const char *ThermalStateName(ThermalState state);

// Queries non-root platform GPU & thermal telemetry (IOKit IOAccelerator + NSProcessInfo on macOS).
GpuTelemetrySample SampleGpuTelemetry();

}        // namespace msplat::profiling
