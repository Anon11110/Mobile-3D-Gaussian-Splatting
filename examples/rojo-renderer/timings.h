#pragma once

#include "cpu_sort.h"
#include <array>
#include <optional>
#include <rojoRHI/RHI.h>
#include <span>
#include <string>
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

// The median of each line over the frames, those of the first kWarmUpFrames left out if there are more.
std::string MedianReport(std::span<const std::vector<TimeLine>> frames);

// Follows the retired frames of a run.
class FrameTimings
{
  public:
	// With `keep`, every frame is kept for Report.
	explicit FrameTimings(bool keep) :
	    m_keep(keep)
	{}

	// Call after every Device::beginFrame. `cpuSort` is that of the last frame recorded with the CPU sort, and
	// `seconds` the time since the call before.
	void Collect(rojoRHI::Device &device, const std::optional<CpuSortTimes> &cpuSort, double seconds);

	// The smoothed lines; none before a frame with scopes has retired.
	const std::vector<TimeLine> &Shown() const
	{
		return m_shown;
	}

	// Runs empty frames to read the frames still in flight, and returns the MedianReport of all kept. Call with
	// no device frame open.
	std::string Finish(rojoRHI::Device &device);

  private:
	bool                               m_keep    = false;
	double                             m_seconds = 0.0;        // Since the last frame with scopes
	std::optional<CpuSortTimes>        m_cpuSort;
	QueueEnds                          m_latestEnds{};
	TimingAverage                      m_average;
	std::vector<TimeLine>              m_shown;
	std::vector<std::vector<TimeLine>> m_frames;
};

}        // namespace msplat::rojo::renderer
