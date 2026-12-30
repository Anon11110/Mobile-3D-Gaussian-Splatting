#pragma once

#include "cpu_sort.h"
#include "mobile_ppw.h"
#include "splat_renderer.h"
#include <array>
#include <msplat/core/profiling/memory_profiler.h>
#include <optional>
#include <rojoRHI/RHI.h>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace msplat::rojo::renderer
{

// One number of the panel or of the --timings report.
struct TimeLine
{
	std::string label;
	double      ms = 0.0;

	bool operator==(const TimeLine &) const = default;
};

// The latest end of an outermost scope so far, of each queue, in ScopeTiming::gpuBeginMilliseconds' time.
using QueueEnds = std::array<double, 3>;

// The times of a retired frame, from Device::scopeTimings(): a line for each outermost scope, in the order given,
// then a total for each queue, its span. A scope's time is its serial attribution (RojoRHI's 14-diagnostics.md,
// "ScopeTiming"): what it adds after the scopes before it, `latestEnds` carrying those of earlier frames. Scopes
// of one label are added up. Lines of another queue than graphics name it. Nothing for an empty span.
std::vector<TimeLine> AttributeScopes(std::span<const rojoRHI::ScopeTiming> scopes, QueueEnds &latestEnds);

std::string FormatLine(const TimeLine &line);

// One summary line with the process's current and peak memory footprint (additive, after MedianReport).
std::string FormatProcessMemory(const profiling::ProcessMemoryStats &stats);

// One summary line with exact allocated GPU buffer and texture memory across the scene and renderer passes.
std::string FormatGpuMemory(uint64_t sceneBytes, const GpuMemoryStats &renderer);

// Mobile PPW summary block: measured GPU counters, LPDDR5X DRAM MB/frame & mJ/frame, Apple telemetry, and modelled mobile FPS/W.
std::string FormatMobilePpw(const MobilePpwMetrics &metrics);

// A running average of the lines, which starts over when their labels change.
class TimingAverage
{
  public:
	// `seconds` is the time since the sample before.
	const std::vector<TimeLine> &Add(const std::vector<TimeLine> &sample, double seconds);

  private:
	std::vector<TimeLine> m_lines;
};

// The frames that --timings leaves out at the start of a longer run
inline constexpr size_t kWarmUpFrames = 10;

// The median of each line over the frames, those of the first kWarmUpFrames left out if there are more, under a
// heading that begins with `what`.
std::string MedianReport(std::span<const std::vector<TimeLine>> frames, std::string_view what = "GPU times");

// Follows the times of a run: those of the GPU, from the retired frames, and those of the CPU sort, from the
// frames as they are recorded.
class FrameTimings
{
  public:
	// With `keep`, every sample is kept for Finish.
	explicit FrameTimings(bool keep) :
	    m_keep(keep)
	{}

	// Call after every Device::beginFrame. `seconds` is the time since the call before.
	void Collect(rojoRHI::Device &device, double seconds);

	// Call after a frame is recorded, with the CPU sort's times if it used that sort.
	void Recorded(const std::optional<CpuSortTimes> &cpuSort);

	// The smoothed lines: the GPU's, none before a frame with scopes has retired, then the CPU sort's if the last
	// recorded frame used it.
	std::vector<TimeLine> Shown() const;

	// Runs empty frames to read the frames still in flight, and returns the MedianReport of all kept. Call with
	// no device frame open.
	std::string Finish(rojoRHI::Device &device);

	// Latest retired graphics total GPU frame time (ms), 0 before a frame retires.
	double LastGpuMs() const
	{
		return m_lastGpuMs;
	}

	// Median graphics total GPU frame time (ms) across kept frames (after warmup), 0 if none kept.
	double MedianTotalGpuMs() const;

  private:
	bool                               m_keep         = false;
	double                             m_seconds      = 0.0;        // Since the last frame with scopes
	double                             m_frameSeconds = 0.0;        // Since the last Recorded
	double                             m_lastGpuMs    = 0.0;
	QueueEnds                          m_latestEnds{};
	TimingAverage                      m_average;
	TimingAverage                      m_cpuAverage;
	std::vector<TimeLine>              m_shown;
	std::vector<TimeLine>              m_cpuShown;
	std::vector<std::vector<TimeLine>> m_frames;
	std::vector<std::vector<TimeLine>> m_cpuFrames;
};

}        // namespace msplat::rojo::renderer
