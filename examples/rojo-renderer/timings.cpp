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

std::string FormatProcessMemory(const profiling::ProcessMemoryStats &stats)
{
	constexpr double kBytesPerMiB = 1024.0 * 1024.0;
#if defined(__APPLE__)
	constexpr std::string_view kWorkingLabel = "phys_footprint";
#else
	constexpr std::string_view kWorkingLabel = "working_set";
#endif
	return std::format("Process memory: {} {:.1f} MB, private {:.1f} MB, peak {:.1f} MB\n",
	                   kWorkingLabel,
	                   static_cast<double>(stats.workingSetBytes) / kBytesPerMiB,
	                   static_cast<double>(stats.privateBytes) / kBytesPerMiB,
	                   static_cast<double>(stats.peakWorkingSetBytes) / kBytesPerMiB);
}

std::string FormatGpuMemory(uint64_t sceneBytes, const GpuMemoryStats &renderer)
{
	constexpr double kBytesPerMiB = 1024.0 * 1024.0;
	const uint64_t   totalBytes   = sceneBytes + renderer.Total();
	if (renderer.cpuSortBytes > 0)
	{
		return std::format("GPU memory: total {:.1f} MB (scene {:.1f} MB, precompute {:.1f} MB, sort {:.1f} MB, raster {:.1f} MB, compute {:.1f} MB, cpu-sort {:.1f} MB)\n",
		                   static_cast<double>(totalBytes) / kBytesPerMiB,
		                   static_cast<double>(sceneBytes) / kBytesPerMiB,
		                   static_cast<double>(renderer.precomputeBytes) / kBytesPerMiB,
		                   static_cast<double>(renderer.sortBytes) / kBytesPerMiB,
		                   static_cast<double>(renderer.rasterBytes) / kBytesPerMiB,
		                   static_cast<double>(renderer.computeRasterBytes) / kBytesPerMiB,
		                   static_cast<double>(renderer.cpuSortBytes) / kBytesPerMiB);
	}
	return std::format("GPU memory: total {:.1f} MB (scene {:.1f} MB, precompute {:.1f} MB, sort {:.1f} MB, raster {:.1f} MB, compute {:.1f} MB)\n",
	                   static_cast<double>(totalBytes) / kBytesPerMiB,
	                   static_cast<double>(sceneBytes) / kBytesPerMiB,
	                   static_cast<double>(renderer.precomputeBytes) / kBytesPerMiB,
	                   static_cast<double>(renderer.sortBytes) / kBytesPerMiB,
	                   static_cast<double>(renderer.rasterBytes) / kBytesPerMiB,
	                   static_cast<double>(renderer.computeRasterBytes) / kBytesPerMiB);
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

std::string MedianReport(std::span<const std::vector<TimeLine>> frames, std::string_view what)
{
	if (frames.empty())
	{
		return std::format("{}: no frame reported any\n", what);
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
	// Passes first, then totals
	std::ranges::stable_sort(labels, {}, [](const TimeLine &line) { return line.label.starts_with("total"); });

	std::string report = std::format("{}, median ms of {} frames after {} left out\n", what, used.size(), skipped);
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

void FrameTimings::Collect(Device &device, double seconds)
{
	m_frameSeconds += seconds;
	m_seconds += seconds;
	std::vector<TimeLine> lines = AttributeScopes(device.scopeTimings(), m_latestEnds);
	if (lines.empty())
	{
		return;
	}
	for (const TimeLine &line : lines)
	{
		if (line.label == "total")
		{
			m_lastGpuMs = line.ms;
			break;
		}
	}
	m_shown = m_average.Add(lines, std::exchange(m_seconds, 0.0));
	if (m_keep)
	{
		m_frames.push_back(std::move(lines));
	}
}

void FrameTimings::Recorded(const std::optional<CpuSortTimes> &cpuSort)
{
	std::vector<TimeLine> lines;
	if (cpuSort)
	{
		lines = {{"CPU sort, worker", cpuSort->sortMs}, {"CPU sort, copy", cpuSort->copyMs}};
	}
	// No lines start the average over
	m_cpuShown = m_cpuAverage.Add(lines, std::exchange(m_frameSeconds, 0.0));
	if (m_keep && cpuSort)
	{
		m_cpuFrames.push_back(std::move(lines));
	}
}

std::vector<TimeLine> FrameTimings::Shown() const
{
	std::vector<TimeLine> shown = m_shown;
	shown.insert(shown.end(), m_cpuShown.begin(), m_cpuShown.end());
	return shown;
}

std::string FrameTimings::Finish(Device &device)
{
	// The most frames that can be in flight; beginFrame waits for each in turn
	constexpr int kMaxFramesInFlight = 3;
	for (int i = 0; i < kMaxFramesInFlight; ++i)
	{
		device.beginFrame();
		Collect(device, 0.0);
		device.endFrame();
	}
	std::string report = MedianReport(m_frames);
	if (!m_cpuFrames.empty())
	{
		report += MedianReport(m_cpuFrames, "CPU sort times");
	}
	return report;
}

double FrameTimings::MedianTotalGpuMs() const
{
	if (m_frames.empty())
	{
		return m_lastGpuMs;
	}
	const size_t        skipped = m_frames.size() > kWarmUpFrames ? kWarmUpFrames : 0;
	std::vector<double> totals;
	totals.reserve(m_frames.size() - skipped);
	for (size_t i = skipped; i < m_frames.size(); ++i)
	{
		for (const TimeLine &line : m_frames[i])
		{
			if (line.label == "total")
			{
				totals.push_back(line.ms);
				break;
			}
		}
	}
	return totals.empty() ? m_lastGpuMs : Median(totals);
}

std::string FormatMobilePpw(const MobilePpwMetrics &m)
{
	if (!m.valid && !m.telemetry.available)
	{
		return {};
	}

	std::string out;
	if (m.valid)
	{
		const ComputeRasterStats &s          = m.stats;
		const char               *outputName = s.outputBpp == 4u ? "RGBA8" : "RGBA16F";
		out += "Mobile PPW (measured GPU counters + LPDDR5X DRAM @ 12 pJ/bit):\n";
		out += std::format("  {:<24}{}  (sort {}-pass, output {} {} B/px)\n",
		                   "ActivePairs", s.activePairs, s.sortPasses, outputName, s.outputBpp);
		out += std::format("  {:<24}{} / {} / {}  (of {} scene splats)\n",
		                   "Visible / SH / Occluded", s.visibleSplats, s.shEvalSplats, s.occludedSplats, m.totalSceneSplats);
		out += std::format("  {:<24}{} / {} / {}  (active {} / total {})\n",
		                   "Tiles (1x1 / 2x1 / 2x2)",
		                   s.foveatedTiles[0], s.foveatedTiles[1], s.foveatedTiles[2],
		                   s.activeTiles, s.totalTiles);

		const std::string hizPart = m.hizDepthMb > 0.0 ? std::format(", hiz {:.1f}", m.hizDepthMb) : std::string{};
		out += std::format("  {:<24}{:.1f} .. {:.1f} MB  (nom {:.1f} MB: pre {:.1f}, sort {:.1f}, rng {:.1f}, tile {:.1f}..{:.1f}, fb {:.1f}{})\n",
		                   "DRAM MB/frame",
		                   m.totalDramMinMb, m.totalDramMaxMb, m.totalDramNominalMb,
		                   m.precomputeMb, m.sortMb, m.rangesScheduleMb,
		                   m.tileRasterMinMb, m.tileRasterMaxMb, m.framebufferCompositeMb, hizPart);
		out += std::format("  {:<24}{:.2f} .. {:.2f} mJ/f  (nom {:.2f} mJ/f)\n",
		                   "DRAM Energy",
		                   m.dramEnergyMinMj, m.dramEnergyMaxMj, m.dramEnergyNominalMj);

		if (m.gpuMs > 0.0)
		{
			out += std::format("  {:<24}{:.2f} mJ/f  |  {:.1f} FPS/W  (Modelled: {:.1f}W GPU + DRAM @ {:.2f} ms)\n",
			                   "Modelled A18 Pro PPW",
			                   m.a18ProTotalMj, m.a18ProFpsPerWatt,
			                   kProfileAppleA18Pro.dynamicPowerWatts, m.gpuMs);
			out += std::format("  {:<24}{:.2f} mJ/f  |  {:.1f} FPS/W  (Modelled: {:.1f}W SoC + DRAM @ {:.2f} ms)\n",
			                   "Modelled SD 8 Elite PPW",
			                   m.sd8EliteTotalMj, m.sd8EliteFpsPerWatt,
			                   kProfileSnapdragon8Elite.dynamicPowerWatts, m.gpuMs);
		}
	}

	if (m.telemetry.available)
	{
		const profiling::GpuTelemetrySample &t       = m.telemetry;
		constexpr double                     kMiB    = 1024.0 * 1024.0;
		const std::string                    gpuStr  = !t.gpuModel.empty() ?
		                                                   (t.gpuCoreCount > 0 ? std::format("{} ({}c)", t.gpuModel, t.gpuCoreCount) : t.gpuModel) :
		                                                   std::string("Host GPU");
		const std::string                    utilStr = t.deviceUtilizationPct >= 0.0f ?
		                                                   std::format("{:.0f}% (R {:.0f}% / T {:.0f}%)",
		                                                               t.deviceUtilizationPct,
		                                                               std::max(0.0f, t.rendererUtilizationPct),
		                                                               std::max(0.0f, t.tilerUtilizationPct)) :
		                                                   std::string("N/A");
		out += std::format("  {:<24}{} | Thermal: {} | GPU Util: {} | PB {:.1f} MB | Tiled {:.1f} MB | SplitSceneCount: {}\n",
		                   "Host Telemetry",
		                   gpuStr,
		                   profiling::ThermalStateName(t.thermalState),
		                   utilStr,
		                   static_cast<double>(t.allocatedPbBytes) / kMiB,
		                   static_cast<double>(t.tiledSceneBytes) / kMiB,
		                   t.splitSceneCount);
	}
	return out;
}

}        // namespace msplat::rojo::renderer
