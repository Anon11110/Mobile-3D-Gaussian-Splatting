#pragma once

#include <cstdint>

namespace msplat::profiling
{

// Process memory statistics
struct ProcessMemoryStats
{
	// Physical RAM currently in use
	// Windows: WorkingSetSize, Linux/Android: VmRSS, macOS: phys_footprint
	uint64_t workingSetBytes = 0;

	// Private allocated memory, including swapped memory
	// Windows: PrivateUsage, Linux/Android: VmData + VmStk, macOS: internal
	uint64_t privateBytes = 0;

	// Peak physical RAM usage
	// Windows: PeakWorkingSetSize, Linux/Android: VmHWM, macOS: ru_maxrss
	uint64_t peakWorkingSetBytes = 0;
};

ProcessMemoryStats GetProcessMemoryStats();

}        // namespace msplat::profiling
