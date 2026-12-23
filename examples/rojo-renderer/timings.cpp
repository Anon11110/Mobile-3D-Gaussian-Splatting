#include "timings.h"

#include <algorithm>
#include <format>
#include <utility>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The line of `label`, added at the end if there is none
double &TimeOf(std::vector<TimeLine> &lines, const std::string &label)
{
	const auto line = std::ranges::find(lines, label, &TimeLine::label);
	return line != lines.end() ? line->ms : lines.emplace_back(label).ms;
}

std::string_view QueueSuffix(size_t queue)
{
	constexpr std::array<std::string_view, 3> kSuffixes{"", " (compute)", " (copy)"};
	return kSuffixes[queue];
}

double Median(std::vector<double> &values)
{
	std::ranges::sort(values);
	const size_t middle = values.size() / 2;
	return values.size() % 2 != 0 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

// Passes first, then totals, then what the CPU measured
int Rank(const std::string &label)
{
	return label.starts_with("total") ? 1 : label.starts_with("CPU ") ? 2 :
	                                                                    0;
}

}        // namespace

std::vector<TimeLine> AttributeScopes(std::span<const ScopeTiming> scopes, QueueEnds &latestEnds)
{
	struct QueueSpan
	{
		bool   seen  = false;
		bool   timed = false;
		double begin = 0.0;
		double end   = 0.0;
	};
	std::array<QueueSpan, 3> spans;
	std::vector<TimeLine>    lines;

	for (const ScopeTiming &scope : scopes)
	{
		const auto   queue = static_cast<size_t>(scope.queue);
		const double begin = scope.gpuBeginMilliseconds;
		const double end   = begin + scope.gpuMilliseconds;
		QueueSpan   &span  = spans[queue];
		span.seen          = true;
		// A scope that reports no time has zero in both
		const bool timed = begin > 0.0;
		if (timed)
		{
			span.begin = span.timed ? std::min(span.begin, begin) : begin;
			span.end   = span.timed ? std::max(span.end, end) : end;
			span.timed = true;
		}
		// Nested scopes lie inside an outermost one, which keeps their time
		if (scope.depth != 0)
		{
			continue;
		}
		double &ms = TimeOf(lines, std::string(scope.label) + std::string(QueueSuffix(queue)));
		if (timed)
		{
			ms += std::max(end - std::max(begin, latestEnds[queue]), 0.0);
			latestEnds[queue] = std::max(latestEnds[queue], end);
		}
	}

	for (size_t queue = 0; queue < spans.size(); ++queue)
	{
		if (spans[queue].seen)
		{
			lines.push_back({"total" + std::string(QueueSuffix(queue)), spans[queue].end - spans[queue].begin});
		}
	}
	return lines;
}

std::string FormatLine(const TimeLine &line)
{
	return std::format("{:<24}{:8.3f} ms", line.label, line.ms);
}

const std::vector<TimeLine> &TimingAverage::Add(const std::vector<TimeLine> &sample, double seconds)
{
	constexpr double kWindow = 0.5;
	if (!std::ranges::equal(m_lines, sample, {}, &TimeLine::label, &TimeLine::label))
	{
		m_lines = sample;
		return m_lines;
	}
	const double weight = std::clamp(seconds / kWindow, 0.0, 1.0);
	for (size_t i = 0; i < sample.size(); ++i)
	{
		m_lines[i].ms += weight * (sample[i].ms - m_lines[i].ms);
	}
	return m_lines;
}

std::string MedianReport(std::span<const std::vector<TimeLine>> frames)
{
	if (frames.empty())
	{
		return "GPU times: no frame reported any\n";
	}
	const size_t skipped = frames.size() > kWarmUpFrames ? kWarmUpFrames : 0;
	const auto   used    = frames.subspan(skipped);

	std::vector<TimeLine> labels;
	for (const std::vector<TimeLine> &frame : used)
	{
		for (const TimeLine &line : frame)
		{
			TimeOf(labels, line.label);
		}
	}
	std::ranges::stable_sort(labels, {}, [](const TimeLine &line) { return Rank(line.label); });

	std::string report = std::format("GPU times, median ms of {} frames after {} left out\n", used.size(), skipped);
	for (TimeLine &line : labels)
	{
		std::vector<double> values;
		for (const std::vector<TimeLine> &frame : used)
		{
			const auto found = std::ranges::find(frame, line.label, &TimeLine::label);
			if (found != frame.end())
			{
				values.push_back(found->ms);
			}
		}
		line.ms = Median(values);
		report += FormatLine(line);
		if (values.size() != used.size())
		{
			report += std::format("  (in {} frames)", values.size());
		}
		report += '\n';
	}
	return report;
}

void FrameTimings::Collect(Device &device, const std::optional<CpuSortTimes> &cpuSort, double seconds)
{
	m_cpuSort = cpuSort;
	m_seconds += seconds;
	std::vector<TimeLine> lines = AttributeScopes(device.scopeTimings(), m_latestEnds);
	if (lines.empty())
	{
		return;
	}
	if (cpuSort)
	{
		lines.push_back({"CPU sort, worker", cpuSort->sortMs});
		lines.push_back({"CPU sort, copy", cpuSort->copyMs});
	}
	m_shown = m_average.Add(lines, std::exchange(m_seconds, 0.0));
	if (m_keep)
	{
		m_frames.push_back(std::move(lines));
	}
}

std::string FrameTimings::Finish(Device &device)
{
	// The most frames that can be in flight; beginFrame waits for each in turn
	constexpr int kMaxFramesInFlight = 3;
	for (int i = 0; i < kMaxFramesInFlight; ++i)
	{
		device.beginFrame();
		Collect(device, m_cpuSort, 0.0);
		device.endFrame();
	}
	return MedianReport(m_frames);
}

}        // namespace msplat::rojo::renderer
