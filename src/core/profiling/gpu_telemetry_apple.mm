#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <msplat/core/profiling/gpu_telemetry.h>
#include <mutex>
#include <string>
#include <vector>

namespace msplat::profiling
{

namespace
{

// Throttle IOKit IOAccelerator registry reads so calling SampleGpuTelemetry() per frame has negligible overhead.
constexpr auto kSampleInterval = std::chrono::milliseconds(250);

struct ScopedIOObject
{
	io_object_t handle = IO_OBJECT_NULL;

	ScopedIOObject() = default;
	explicit ScopedIOObject(io_object_t h) :
	    handle(h)
	{}
	~ScopedIOObject()
	{
		if (handle != IO_OBJECT_NULL)
		{
			IOObjectRelease(handle);
		}
	}
	ScopedIOObject(const ScopedIOObject &)            = delete;
	ScopedIOObject &operator=(const ScopedIOObject &) = delete;
};

template <typename T>
struct ScopedCFRef
{
	T ref = nullptr;

	ScopedCFRef() = default;
	explicit ScopedCFRef(T r) :
	    ref(r)
	{}
	~ScopedCFRef()
	{
		if (ref != nullptr)
		{
			CFRelease(ref);
		}
	}
	ScopedCFRef(const ScopedCFRef &)            = delete;
	ScopedCFRef &operator=(const ScopedCFRef &) = delete;
};

ThermalState QueryThermalState()
{
	@autoreleasepool
	{
		switch ([[NSProcessInfo processInfo] thermalState])
		{
			case NSProcessInfoThermalStateNominal:
				return ThermalState::Nominal;
			case NSProcessInfoThermalStateFair:
				return ThermalState::Fair;
			case NSProcessInfoThermalStateSerious:
				return ThermalState::Serious;
			case NSProcessInfoThermalStateCritical:
				return ThermalState::Critical;
			default:
				return ThermalState::Unknown;
		}
	}
}

bool ReadCFStringOrData(CFDictionaryRef dict, CFStringRef key, std::string &out)
{
	if (dict == nullptr || key == nullptr)
	{
		return false;
	}
	const CFTypeRef value = CFDictionaryGetValue(dict, key);
	if (value == nullptr)
	{
		return false;
	}
	const CFTypeID typeId = CFGetTypeID(value);
	if (typeId == CFStringGetTypeID())
	{
		const auto str = static_cast<CFStringRef>(value);
		if (const char *cstr = CFStringGetCStringPtr(str, kCFStringEncodingUTF8))
		{
			out.assign(cstr);
			return true;
		}
		const CFIndex maxSize = CFStringGetMaximumSizeForEncoding(CFStringGetLength(str), kCFStringEncodingUTF8) + 1;
		if (maxSize <= 1)
		{
			out.clear();
			return false;
		}
		std::vector<char> buffer(static_cast<size_t>(maxSize), '\0');
		if (CFStringGetCString(str, buffer.data(), maxSize, kCFStringEncodingUTF8))
		{
			out.assign(buffer.data());
			return true;
		}
		return false;
	}
	if (typeId == CFDataGetTypeID())
	{
		const auto     data = static_cast<CFDataRef>(value);
		const CFIndex  len  = CFDataGetLength(data);
		const UInt8   *ptr  = CFDataGetBytePtr(data);
		if (ptr == nullptr || len <= 0)
		{
			return false;
		}
		size_t strLen = static_cast<size_t>(len);
		while (strLen > 0 && ptr[strLen - 1] == '\0')
		{
			--strLen;
		}
		out.assign(reinterpret_cast<const char *>(ptr), strLen);
		return !out.empty();
	}
	return false;
}

bool ReadCFNumberU64(CFDictionaryRef dict, CFStringRef key, uint64_t &out)
{
	if (dict == nullptr || key == nullptr)
	{
		return false;
	}
	const CFTypeRef value = CFDictionaryGetValue(dict, key);
	if (value == nullptr)
	{
		return false;
	}
	const CFTypeID typeId = CFGetTypeID(value);
	if (typeId == CFNumberGetTypeID())
	{
		const auto num = static_cast<CFNumberRef>(value);
		int64_t    i64 = 0;
		if (CFNumberGetValue(num, kCFNumberSInt64Type, &i64))
		{
			out = i64 >= 0 ? static_cast<uint64_t>(i64) : 0ull;
			return true;
		}
		double d = 0.0;
		if (CFNumberGetValue(num, kCFNumberFloat64Type, &d) && d >= 0.0)
		{
			out = static_cast<uint64_t>(d);
			return true;
		}
		return false;
	}
	if (typeId == CFDataGetTypeID())
	{
		const auto    data = static_cast<CFDataRef>(value);
		const CFIndex len  = CFDataGetLength(data);
		const UInt8  *ptr  = CFDataGetBytePtr(data);
		if (ptr != nullptr && len == 4)
		{
			uint32_t v = 0;
			std::memcpy(&v, ptr, sizeof(v));
			out = v;
			return true;
		}
		if (ptr != nullptr && len == 8)
		{
			uint64_t v = 0;
			std::memcpy(&v, ptr, sizeof(v));
			out = v;
			return true;
		}
	}
	return false;
}

bool ReadCFNumberFloat(CFDictionaryRef dict, CFStringRef key, float &out)
{
	if (dict == nullptr || key == nullptr)
	{
		return false;
	}
	const CFTypeRef value = CFDictionaryGetValue(dict, key);
	if (value == nullptr || CFGetTypeID(value) != CFNumberGetTypeID())
	{
		return false;
	}
	double d = 0.0;
	if (CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberFloat64Type, &d))
	{
		out = static_cast<float>(d);
		return true;
	}
	return false;
}

GpuTelemetrySample QueryIOAcceleratorSnapshot()
{
	GpuTelemetrySample sample{};
	sample.thermalState = QueryThermalState();

	CFMutableDictionaryRef matching = IOServiceMatching("IOAccelerator");
	if (matching == nullptr)
	{
		sample.available = (sample.thermalState != ThermalState::Unknown);
		return sample;
	}

	// IOServiceGetMatchingServices always consumes one reference to `matching`.
	io_iterator_t rawIterator = IO_OBJECT_NULL;
#if defined(kIOMainPortDefault)
	const mach_port_t mainPort = kIOMainPortDefault;
#else
	const mach_port_t mainPort = MACH_PORT_NULL;
#endif
	const kern_return_t kr = IOServiceGetMatchingServices(mainPort, matching, &rawIterator);
	if (kr != KERN_SUCCESS || rawIterator == IO_OBJECT_NULL)
	{
		sample.available = (sample.thermalState != ThermalState::Unknown);
		return sample;
	}

	ScopedIOObject iterator(rawIterator);
	bool           hasPerfStats = false;

	for (io_registry_entry_t rawService = IOIteratorNext(iterator.handle);
	     rawService != IO_OBJECT_NULL;
	     rawService = IOIteratorNext(iterator.handle))
	{
		ScopedIOObject         service(rawService);
		CFMutableDictionaryRef rawProps = nullptr;
		if (IORegistryEntryCreateCFProperties(service.handle, &rawProps, kCFAllocatorDefault, 0) != KERN_SUCCESS ||
		    rawProps == nullptr)
		{
			continue;
		}
		ScopedCFRef<CFMutableDictionaryRef> props(rawProps);

		std::string model;
		if (ReadCFStringOrData(props.ref, CFSTR("model"), model) && sample.gpuModel.empty())
		{
			sample.gpuModel = std::move(model);
		}
		uint64_t coreCount = 0;
		if (ReadCFNumberU64(props.ref, CFSTR("gpu-core-count"), coreCount) && sample.gpuCoreCount == 0)
		{
			sample.gpuCoreCount = static_cast<uint32_t>(std::min<uint64_t>(coreCount, UINT32_MAX));
		}

		const CFTypeRef perfValue = CFDictionaryGetValue(props.ref, CFSTR("PerformanceStatistics"));
		if (perfValue == nullptr || CFGetTypeID(perfValue) != CFDictionaryGetTypeID())
		{
			continue;
		}
		const auto perfDict = static_cast<CFDictionaryRef>(perfValue);

		bool anyStat = false;
		anyStat |= ReadCFNumberFloat(perfDict, CFSTR("Device Utilization %"), sample.deviceUtilizationPct);
		anyStat |= ReadCFNumberFloat(perfDict, CFSTR("Renderer Utilization %"), sample.rendererUtilizationPct);
		anyStat |= ReadCFNumberFloat(perfDict, CFSTR("Tiler Utilization %"), sample.tilerUtilizationPct);
		anyStat |= ReadCFNumberU64(perfDict, CFSTR("In use system memory"), sample.inUseSystemMemoryBytes);
		anyStat |= ReadCFNumberU64(perfDict, CFSTR("Alloc system memory"), sample.allocSystemMemoryBytes);
		anyStat |= ReadCFNumberU64(perfDict, CFSTR("Allocated PB Size"), sample.allocatedPbBytes);
		anyStat |= ReadCFNumberU64(perfDict, CFSTR("TiledSceneBytes"), sample.tiledSceneBytes);
		anyStat |= ReadCFNumberU64(perfDict, CFSTR("SplitSceneCount"), sample.splitSceneCount);

		if (anyStat)
		{
			hasPerfStats = true;
			break;
		}
	}

	sample.available = hasPerfStats || (sample.thermalState != ThermalState::Unknown);
	return sample;
}

}        // namespace

GpuTelemetrySample SampleGpuTelemetry()
{
	static std::mutex                            s_mutex;
	static GpuTelemetrySample                    s_cached{};
	static std::chrono::steady_clock::time_point s_lastSample{};
	static bool                                  s_hasSample = false;

	const auto                  now = std::chrono::steady_clock::now();
	std::lock_guard<std::mutex> lock(s_mutex);
	if (!s_hasSample || (now - s_lastSample) >= kSampleInterval)
	{
		s_cached     = QueryIOAcceleratorSnapshot();
		s_lastSample = now;
		s_hasSample  = true;
	}
	else
	{
		// NSProcessInfo.thermalState is a fast atomic read, so keep thermal transitions immediate between IOKit ticks.
		s_cached.thermalState = QueryThermalState();
		if (s_cached.thermalState != ThermalState::Unknown)
		{
			s_cached.available = true;
		}
	}
	return s_cached;
}

}        // namespace msplat::profiling
