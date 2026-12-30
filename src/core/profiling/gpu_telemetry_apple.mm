#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <msplat/core/profiling/gpu_telemetry.h>

namespace msplat::profiling
{

// Wave P0 stub — Track P3 populates full IOKit IOAccelerator PerformanceStatistics & NSProcessInfo.thermalState.
GpuTelemetrySample SampleGpuTelemetry()
{
	GpuTelemetrySample sample{};
	@autoreleasepool
	{
		switch ([[NSProcessInfo processInfo] thermalState])
		{
			case NSProcessInfoThermalStateNominal:
				sample.thermalState = ThermalState::Nominal;
				break;
			case NSProcessInfoThermalStateFair:
				sample.thermalState = ThermalState::Fair;
				break;
			case NSProcessInfoThermalStateSerious:
				sample.thermalState = ThermalState::Serious;
				break;
			case NSProcessInfoThermalStateCritical:
				sample.thermalState = ThermalState::Critical;
				break;
			default:
				sample.thermalState = ThermalState::Unknown;
				break;
		}
	}
	return sample;
}

}        // namespace msplat::profiling
