#include <msplat/core/profiling/gpu_telemetry.h>

namespace msplat::profiling
{

const char *ThermalStateName(ThermalState state)
{
	switch (state)
	{
		case ThermalState::Nominal:
			return "Nominal";
		case ThermalState::Fair:
			return "Fair";
		case ThermalState::Serious:
			return "Serious";
		case ThermalState::Critical:
			return "Critical";
		case ThermalState::Unknown:
		default:
			return "Unknown";
	}
}

#if !defined(__APPLE__)
GpuTelemetrySample SampleGpuTelemetry()
{
	return {};
}
#endif

}        // namespace msplat::profiling
