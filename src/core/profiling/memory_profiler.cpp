#include <msplat/core/profiling/memory_profiler.h>

#if defined(_WIN32)

#	include <msplat/core/windows_sanitized.h>
#	include <psapi.h>

namespace msplat::profiling
{

ProcessMemoryStats GetProcessMemoryStats()
{
	ProcessMemoryStats         stats{};
	PROCESS_MEMORY_COUNTERS_EX pmc{};
	pmc.cb = sizeof(pmc);

	if (GetProcessMemoryInfo(GetCurrentProcess(),
	                         reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
	                         sizeof(pmc)))
	{
		stats.workingSetBytes     = pmc.WorkingSetSize;
		stats.privateBytes        = pmc.PrivateUsage;
		stats.peakWorkingSetBytes = pmc.PeakWorkingSetSize;
	}
	return stats;
}

}        // namespace msplat::profiling

#elif defined(__ANDROID__) || defined(__linux__)

#	include <cstdio>
#	include <fstream>
#	include <string>

namespace msplat::profiling
{

ProcessMemoryStats GetProcessMemoryStats()
{
	ProcessMemoryStats stats{};
	std::ifstream      status("/proc/self/status");
	std::string        line;

	uint64_t vmData = 0;
	uint64_t vmStk  = 0;

	while (std::getline(status, line))
	{
		unsigned long long value = 0;
		if (std::sscanf(line.c_str(), "VmRSS: %llu kB", &value) == 1)
		{
			stats.workingSetBytes = value * 1024;
		}
		else if (std::sscanf(line.c_str(), "VmHWM: %llu kB", &value) == 1)
		{
			stats.peakWorkingSetBytes = value * 1024;
		}
		else if (std::sscanf(line.c_str(), "VmData: %llu kB", &value) == 1)
		{
			vmData = value * 1024;
		}
		else if (std::sscanf(line.c_str(), "VmStk: %llu kB", &value) == 1)
		{
			vmStk = value * 1024;
		}
	}

	// VmData + VmStk = private allocated memory (heap + stack)
	// This includes swapped memory, matching Windows PrivateUsage semantics
	stats.privateBytes = vmData + vmStk;

	return stats;
}

}        // namespace msplat::profiling

#elif defined(__APPLE__)

#	include <mach/mach.h>
#	include <sys/resource.h>

namespace msplat::profiling
{

ProcessMemoryStats GetProcessMemoryStats()
{
	ProcessMemoryStats     stats{};
	task_vm_info_data_t    info{};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;

	if (task_info(mach_task_self(),
	              TASK_VM_INFO,
	              reinterpret_cast<task_info_t>(&info),
	              &count) == KERN_SUCCESS)
	{
		stats.workingSetBytes = info.phys_footprint;
		stats.privateBytes    = info.internal;
	}

	struct rusage usage{};
	if (getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0)
	{
		// On macOS/BSD, ru_maxrss is reported in bytes (unlike KiB on Linux).
		stats.peakWorkingSetBytes = static_cast<uint64_t>(usage.ru_maxrss);
	}

	return stats;
}

}        // namespace msplat::profiling

#else

// Fallback for unsupported platforms
namespace msplat::profiling
{

ProcessMemoryStats GetProcessMemoryStats()
{
	return {};
}

}        // namespace msplat::profiling

#endif
