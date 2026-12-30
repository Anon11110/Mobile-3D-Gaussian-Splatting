// GPU times per pass: from scope timings to lines, on a device, in the panel and in --timings.

#include "capture.h"
#include "frame.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "timings.h"
#include "ui.h"
#include "view.h"
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <imgui.h>
#include <imgui_internal.h>
#include <iostream>
#include <random>
#include <sstream>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using namespace msplat::rojo::renderer;

namespace
{

ScopeTiming Scope(std::string_view label, double begin, double duration, uint32_t depth = 0, QueueType queue = QueueType::Graphics)
{
	return {.label = label, .queue = queue, .depth = depth, .gpuMilliseconds = duration, .gpuBeginMilliseconds = begin};
}

bool Same(const std::vector<TimeLine> &expected, const std::vector<TimeLine> &actual)
{
	bool same = expected.size() == actual.size();
	for (size_t i = 0; same && i < expected.size(); ++i)
	{
		same = expected[i].label == actual[i].label && std::abs(expected[i].ms - actual[i].ms) < 1e-9;
	}
	if (!same)
	{
		for (const auto *lines : {&expected, &actual})
		{
			std::cerr << (lines == &expected ? "expected:" : "got:     ");
			for (const TimeLine &line : *lines)
			{
				std::cerr << " [" << line.label << " " << line.ms << "]";
			}
			std::cerr << std::endl;
		}
	}
	return same;
}

msplat::engine::SplatSoA Splats(uint32_t count)
{
	std::mt19937                          random(5);
	std::uniform_real_distribution<float> coordinate(-1.0f, 1.0f);
	msplat::engine::SplatSoA              splats;
	splats.Resize(count, 0);
	for (uint32_t i = 0; i < count; ++i)
	{
		splats.posX[i]   = coordinate(random);
		splats.posY[i]   = coordinate(random);
		splats.posZ[i]   = coordinate(random);
		splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = std::log(0.08f);
		splats.rotX[i]                                         = 1.0f;
		splats.opacity[i]                                      = 0.5f;
		splats.fDc0[i] = splats.fDc1[i] = splats.fDc2[i] = coordinate(random);
	}
	return splats;
}

constexpr Extent2D kExtent{320, 240};

// The labels of a frame's lines.
std::vector<std::string> Labels(const std::vector<TimeLine> &lines)
{
	std::vector<std::string> labels;
	for (const TimeLine &line : lines)
	{
		labels.push_back(line.label);
	}
	return labels;
}

std::vector<std::string> ExpectedLabels(const SplatSettings &settings, bool tbdrSinglePass = false)
{
	if (settings.technique == SplatTechnique::ComputeRaster)
	{
		return {"precompute", "sort", "ranges", "schedule", "tile raster", "splats", "total"};
	}
	std::vector<std::string> labels{"precompute"};
	if (settings.sort == SortDevice::Gpu)
	{
		labels.push_back("sort");
	}
	if (settings.technique == SplatTechnique::TransmittanceCulling && settings.tbdrSinglePass && tbdrSinglePass)
	{
		labels.push_back("transmittance tbdr");
		labels.push_back("total");
		return labels;
	}
	if (settings.technique == SplatTechnique::TransmittanceCulling)
	{
		labels.push_back("transmittance culling");
	}
	labels.push_back("splats");
	labels.push_back("total");
	return labels;
}

std::vector<SplatSettings> AllSettings()
{
	return {{.technique = SplatTechnique::Hardware},
	        {.technique = SplatTechnique::TransmittanceCulling},
	        {.technique = SplatTechnique::ComputeRaster},
	        {.technique = SplatTechnique::Hardware, .sort = SortDevice::Cpu, .waitForSort = true},
	        {.technique = SplatTechnique::TransmittanceCulling, .sort = SortDevice::Cpu, .waitForSort = true}};
}

// Renders one frame and returns the scopes it reports once retired, two frames later.
struct ScopeRun
{
	std::vector<TimeLine>      lines;
	std::vector<ScopeTiming>   scopes;
	std::vector<std::string>   labels;        // Of the scopes, whose own views do not last
	msplat::rojo::CpuSortTimes cpu{};
	bool                       hasCpu = false;
};

bool RenderOne(TestDevice &test, SplatRenderer &renderer, const SplatScene &scene, const SplatSettings &settings, ScopeRun &run)
{
	Device       &device = test.device;
	const Texture target = device.createTexture({.format = kColorFormat, .extent = {kExtent.width, kExtent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
	const Fence   fence  = device.createFence(0, "frame").value();
	Options       options;
	options.size = kExtent;
	if (!renderer.Resize(device, kExtent, settings, &scene.Positions()))
	{
		return false;
	}
	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
	RecordSplats(device, list, renderer, scene, MakeCamera(options), target, kExtent, settings);
	Submit(device, list, fence, 1);
	const std::optional<msplat::rojo::CpuSortTimes> cpu = renderer.CpuTimes();
	run.hasCpu                                          = cpu.has_value();
	run.cpu                                             = cpu.value_or(msplat::rojo::CpuSortTimes{});
	for (int i = 0; i < 2; ++i)
	{
		device.beginFrame();
		const auto span = device.scopeTimings();
		if (!span.empty())
		{
			QueueEnds ends{};
			run.lines = AttributeScopes(span, ends);
			for (const ScopeTiming &scope : span)
			{
				run.scopes.push_back(scope);
				run.labels.emplace_back(scope.label);
			}
		}
		device.endFrame();
	}
	device.wait({fence, 1}, UINT64_MAX);
	device.destroy(fence);
	device.destroy(target);
	return true;
}

}        // namespace

// Outermost scopes in the order given. A scope's share begins where those before it end.
ROJO_TEST(TimingsShareOverlapOnce)
{
	const std::array scopes{
	    Scope("a", 10, 4),                 // 10..14: 4
	    Scope("a child", 11, 2, 1),        // Inside a, no line
	    Scope("b", 12, 5),                 // 12..17, of which 14..17 is new: 3
	    Scope("c", 13, 3),                 // 13..16, all of it covered: 0
	    Scope("d", 18, 1)};                // 18..19: 1
	QueueEnds ends{};
	// The queue's span is 10..19
	ROJO_ASSERT(Same({{"a", 4}, {"b", 3}, {"c", 0}, {"d", 1}, {"total", 9}}, AttributeScopes(scopes, ends)));

	// The next frame has other scopes, and begins before d ended at 19
	const std::array next{Scope("x", 18, 3),         // 18..21, of which 19..21 is new: 2
	                      Scope("y", 25, 2)};        // 2
	// The span of this frame is 18..27
	ROJO_ASSERT(Same({{"x", 2}, {"y", 2}, {"total", 9}}, AttributeScopes(next, ends)));
	return true;
}

ROJO_TEST(TimingsNestedScopesStayInTheirParent)
{
	const std::array scopes{Scope("culling", 10, 10), Scope("chunk", 10, 3, 1), Scope("mark", 14, 2, 1), Scope("chunk", 17, 3, 1), Scope("splats", 20, 5)};
	QueueEnds        ends{};
	ROJO_ASSERT(Same({{"culling", 10}, {"splats", 5}, {"total", 15}}, AttributeScopes(scopes, ends)));
	return true;
}

// A scope that ends before one ahead of it moves neither the latest end nor the end of the span back.
ROJO_TEST(TimingsKeepTheLatestEnd)
{
	// c ends before b does, so d adds only 17..18
	const std::array scopes{Scope("b", 12, 5), Scope("c", 13, 3), Scope("d", 16, 2)};
	QueueEnds        ends{};
	ROJO_ASSERT(Same({{"b", 5}, {"c", 0}, {"d", 1}, {"total", 6}}, AttributeScopes(scopes, ends)));

	const std::array overlapped{Scope("a", 10, 10), Scope("b", 12, 3)};
	ends = {};
	ROJO_ASSERT(Same({{"a", 10}, {"b", 0}, {"total", 10}}, AttributeScopes(overlapped, ends)));

	const std::array nested{Scope("a", 10, 10), Scope("child", 12, 3, 1)};
	ends = {};
	ROJO_ASSERT(Same({{"a", 10}, {"total", 10}}, AttributeScopes(nested, ends)));
	return true;
}

ROJO_TEST(TimingsAddUpOneLabel)
{
	const std::array scopes{Scope("sort", 10, 1), Scope("other", 11, 1), Scope("sort", 12, 2)};
	QueueEnds        ends{};
	ROJO_ASSERT(Same({{"sort", 3}, {"other", 1}, {"total", 4}}, AttributeScopes(scopes, ends)));
	return true;
}

// A scope without a time reports zero in both fields, and counts for nothing. An empty pass has a begin.
ROJO_TEST(TimingsScopesThatReportZero)
{
	const std::array scopes{Scope("untimed", 0, 0), Scope("work", 10, 2), Scope("empty pass", 15, 0)};
	QueueEnds        ends{};
	ROJO_ASSERT(Same({{"untimed", 0}, {"work", 2}, {"empty pass", 0}, {"total", 5}}, AttributeScopes(scopes, ends)));

	const std::array none{Scope("precompute", 0, 0), Scope("sort", 0, 0)};
	ROJO_ASSERT(Same({{"precompute", 0}, {"sort", 0}, {"total", 0}}, AttributeScopes(none, ends)));
	return true;
}

ROJO_TEST(TimingsOfAnEmptySpan)
{
	QueueEnds ends{5.0, 0.0, 0.0};
	ROJO_ASSERT(AttributeScopes({}, ends).empty());
	ROJO_ASSERT_EQ(5.0, ends[0]);
	return true;
}

// Each queue has its own clock.
ROJO_TEST(TimingsKeepQueuesApart)
{
	const std::array scopes{Scope("a", 100, 4), Scope("b", 1, 10, 0, QueueType::Compute), Scope("c", 2, 12, 0, QueueType::Compute)};
	QueueEnds        ends{};
	ROJO_ASSERT(Same({{"a", 4}, {"b (compute)", 10}, {"c (compute)", 3}, {"total", 4}, {"total (compute)", 13}}, AttributeScopes(scopes, ends)));
	return true;
}

ROJO_TEST(TimingsAverageOverHalfASecond)
{
	TimingAverage average;
	ROJO_ASSERT(Same({{"a", 2}}, average.Add({{"a", 2}}, 0.125)));
	// A quarter of a second is half the way
	ROJO_ASSERT(Same({{"a", 4}}, average.Add({{"a", 6}}, 0.25)));
	// Half a second or more is all of it
	ROJO_ASSERT(Same({{"a", 1}}, average.Add({{"a", 1}}, 3.0)));
	// Other scopes start over
	ROJO_ASSERT(Same({{"a", 9}, {"b", 9}}, average.Add({{"a", 9}, {"b", 9}}, 0.01)));
	ROJO_ASSERT(Same({{"b", 5}, {"a", 5}}, average.Add({{"b", 5}, {"a", 5}}, 0.01)));
	return true;
}

ROJO_TEST(TimingsReportMediansAfterTheWarmUp)
{
	std::vector<std::vector<TimeLine>> frames(kWarmUpFrames, {{"a", 100}, {"total", 100}});
	frames.push_back({{"a", 1}, {"total", 2}});
	frames.push_back({{"a", 7}, {"total", 8}});
	frames.push_back({{"a", 3}, {"b", 5}, {"total", 9}});
	const std::string report = MedianReport(frames);
	// The medians of 1, 7, 3; of 5 alone; of 2, 8, 9. The totals come last.
	const std::string expected = "GPU times, median ms of 3 frames after 10 left out\n" + FormatLine({"a", 3}) + "\n" +
	                             FormatLine({"b", 5}) + "  (in 1 frames)\n" + FormatLine({"total", 8}) + "\n";
	if (report != expected)
	{
		std::cerr << "expected:\n"
		          << expected << "got:\n"
		          << report;
		return false;
	}
	// A run of no more than the warm-up keeps every frame; the median of two is their mean
	const std::vector<std::vector<TimeLine>> two{{{"a", 1}}, {{"a", 4}}};
	ROJO_ASSERT(MedianReport(two) == "GPU times, median ms of 2 frames after 0 left out\n" + FormatLine({"a", 2.5}) + "\n");
	ROJO_ASSERT(MedianReport({}) == "GPU times: no frame reported any\n");
	// As many frames as the warm-up are all kept
	const std::vector<std::vector<TimeLine>> warmUp(kWarmUpFrames, {{"a", 4}});
	ROJO_ASSERT(MedianReport(warmUp) == "GPU times, median ms of 10 frames after 0 left out\n" + FormatLine({"a", 4}) + "\n");
	ROJO_ASSERT(FormatLine({"sort", 1.5}) == "sort                       1.500 ms");
	return true;
}

ROJO_TEST(TimingsOptionIsRead)
{
	const std::array arguments{"--timings", "--frames", "3"};
	const auto       options = ParseOptions(arguments);
	ROJO_ASSERT(options.has_value() && options->timings && options->frames == 3);
	ROJO_ASSERT(!ParseOptions({})->timings);
	ROJO_ASSERT(kUsage.find("--timings") != std::string_view::npos);
	return true;
}

// Every technique and sort records its passes, once each.
ROJO_TEST(TimingsNameThePassesOfEveryTechnique)
{
	TestDevice test(2, true);
	ROJO_ASSERT(test.valid);
	const msplat::engine::SplatSoA splats   = Splats(3000);
	SplatScene                     scene    = SplatScene::Create(test.device, splats).value();
	SplatRenderer                  renderer = SplatRenderer::Create(test.device, splats.numSplats, kColorFormat).value();

	const bool timed = TimesScopes(test.device);
	bool       ok    = true;
	for (const SplatSettings &settings : AllSettings())
	{
		ScopeRun run;
		ok                                = ok && RenderOne(test, renderer, scene, settings, run);
		std::vector<std::string> expected = timed ? ExpectedLabels(settings, test.device.capabilities().colorAttachmentRead) : std::vector<std::string>{};
		if (ok && Labels(run.lines) != expected)
		{
			std::cerr << "technique " << int(settings.technique) << ", sort " << int(settings.sort) << ": got";
			for (const std::string &label : Labels(run.lines))
			{
				std::cerr << " [" << label << "]";
			}
			std::cerr << std::endl;
			ok = false;
		}
		const bool cpu = settings.sort == SortDevice::Cpu && settings.technique != SplatTechnique::ComputeRaster;
		ok             = ok && run.hasCpu == cpu && (!cpu || (run.cpu.sortMs > 0.0 && run.cpu.copyMs > 0.0));
		if (!ok)
		{
			break;
		}
		if (!timed)
		{
			continue;
		}
		double shares = 0.0;
		for (size_t i = 0; i + 1 < run.lines.size(); ++i)
		{
			shares += run.lines[i].ms;
		}
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < run.scopes.size(); ++i)
		{
			if (!(run.scopes[i].gpuMilliseconds > 0.0))
			{
				std::cerr << run.labels[i] << " took no time" << std::endl;
				ok = false;
			}
		}
		ok = ok && run.lines.back().ms > 0.0;
#else
		ok = ok && run.lines.back().ms == 0.0 && shares == 0.0;
#endif
		ok = ok && shares <= run.lines.back().ms + 1e-9;
	}
	renderer.Destroy(test.device);
	scene.Destroy(test.device);
	return ok;
}

ROJO_TEST(TimingsAreEmptyWithoutScopeTimings)
{
	TestDevice test(2, false);
	ROJO_ASSERT(test.valid);
	const msplat::engine::SplatSoA splats   = Splats(100);
	SplatScene                     scene    = SplatScene::Create(test.device, splats).value();
	SplatRenderer                  renderer = SplatRenderer::Create(test.device, splats.numSplats, kColorFormat).value();
	ScopeRun                       run;
	const bool                     rendered = RenderOne(test, renderer, scene, {}, run);
	renderer.Destroy(test.device);
	scene.Destroy(test.device);
	ROJO_ASSERT(rendered && run.scopes.empty() && run.lines.empty());
	return true;
}

namespace
{

struct Captured
{
	bool        drawn = false;
	std::string printed;
	std::string image;        // The file's bytes
};

// A capture of `splats` on `test`, into a file that is removed again.
Captured Capture(TestDevice &test, const msplat::engine::SplatSoA &splats, Options options)
{
	SplatScene                  scene    = SplatScene::Create(test.device, splats).value();
	SplatRenderer               renderer = SplatRenderer::Create(test.device, splats.numSplats, kColorFormat).value();
	const std::filesystem::path path     = std::filesystem::temp_directory_path() / std::format("msplat-timings-{}.ppm", std::random_device{}());
	options.size                         = kExtent;
	options.capture                      = path;

	Captured              captured;
	std::ostringstream    printed;
	std::streambuf *const before = std::cout.rdbuf(printed.rdbuf());
	captured.drawn               = RunCapture(test.device, renderer, scene, options, {}).has_value();
	std::cout.rdbuf(before);
	captured.printed = printed.str();
	std::ostringstream bytes;
	bytes << std::ifstream(path, std::ios::binary).rdbuf();
	captured.image = bytes.str();
	std::filesystem::remove(path);
	renderer.Destroy(test.device);
	scene.Destroy(test.device);
	return captured;
}

bool Has(const std::string &text, std::string_view part)
{
	if (text.find(part) != std::string::npos)
	{
		return true;
	}
	std::cerr << "no \"" << part << "\" in:\n"
	          << text;
	return false;
}

}        // namespace

// A capture reads every frame, the ones in flight at its end too, and prints every pass and the panel's.
ROJO_TEST(TimingsOfACaptureArePrinted)
{
	const msplat::engine::SplatSoA splats = Splats(3000);
	for (uint32_t framesInFlight : {2u, 3u})
	{
		TestDevice test(framesInFlight, true);
		ROJO_ASSERT(test.valid);
		Options options;
		options.timings          = true;
		options.ui               = true;
		options.frames           = 4;
		options.splats.technique = SplatTechnique::ComputeRaster;

		const Captured captured = Capture(test, splats, options);
		ROJO_ASSERT(captured.drawn);
		const std::string &text = captured.printed;
		ROJO_ASSERT(text.find("CPU") == std::string::npos);        // The CPU sorted nothing
		if (!TimesScopes(test.device))
		{
			ROJO_ASSERT(Has(text, "GPU times: no frame reported any"));
			continue;
		}
		ROJO_ASSERT(Has(text, "GPU times, median ms of 4 frames after 0 left out"));
		ROJO_ASSERT(Has(text, "\nGPU memory: total "));
		for (const char *label : {"precompute ", "sort ", "ranges ", "schedule ", "tile raster ", "splats+ui ", "total "})
		{
			ROJO_ASSERT(Has(text, std::string("\n") + label));
		}
		// Every frame had every pass
		ROJO_ASSERT(text.find("(in ") == std::string::npos);
	}
	return true;
}

// The CPU's times are those of the frames recorded, so one frame is enough for them.
ROJO_TEST(TimingsOfACaptureWithTheCpuSortArePrinted)
{
	TestDevice test(2, true);
	ROJO_ASSERT(test.valid);
	Options options;
	options.timings     = true;
	options.frames      = 1;
	options.splats.sort = SortDevice::Cpu;

	const Captured captured = Capture(test, Splats(3000), options);
	ROJO_ASSERT(captured.drawn);
	const std::string &text  = captured.printed;
	const bool         timed = TimesScopes(test.device);
	ROJO_ASSERT(Has(text, timed ? "GPU times, median ms of 1 frames after 0 left out" : "GPU times: no frame reported any"));
	ROJO_ASSERT(Has(text, "CPU sort times, median ms of 1 frames after 0 left out"));
	ROJO_ASSERT(Has(text, "\nCPU sort, worker "));
	ROJO_ASSERT(Has(text, "\nCPU sort, copy "));
	ROJO_ASSERT(!timed || text.find("\ntotal ") < text.find("\nCPU sort, worker "));
	return true;
}

// The image of a capture with --ui and --timings on a device that times its scopes has lines that the image
// from a device that does not has not.
ROJO_TEST(TimingsOfACaptureAreInItsPanel)
{
	const msplat::engine::SplatSoA splats = Splats(100);
	Options                        options;
	options.timings = true;
	options.ui      = true;
	options.frames  = 4;

	std::array<Captured, 2> captured;
	bool                    supported = false;
	for (bool timed : {false, true})
	{
		TestDevice test(2, timed);
		ROJO_ASSERT(test.valid);
		supported       = TimesScopes(test.device);
		captured[timed] = Capture(test, splats, options);
		ROJO_ASSERT(captured[timed].drawn);
	}
	ROJO_ASSERT_EQ(captured[0].image.size(), captured[1].image.size());
#ifndef MSPLAT_ROJO_NULL
	// Text is far from what is under it; the splats of two runs differ by a level at most
	size_t changed = 0;
	for (size_t i = 0; i < captured[0].image.size(); ++i)
	{
		changed += std::abs(int(uint8_t(captured[0].image[i])) - int(uint8_t(captured[1].image[i]))) > 32;
	}
	ROJO_ASSERT(supported ? changed > 200 : changed == 0);
#endif
	return true;
}

// The CPU's times are samples of their own: the panel has them while the last recorded frame used the CPU sort,
// and the report counts them by themselves.
ROJO_TEST(TimingsOfTheCpuSortAreSamplesOfTheirOwn)
{
	TestDevice test;        // Without scope timings, so there are no GPU lines
	ROJO_ASSERT(test.valid);
	const auto lines = [](double sort, double copy) { return std::vector<TimeLine>{{"CPU sort, worker", sort}, {"CPU sort, copy", copy}}; };

	FrameTimings timings(true);
	const auto   frame = [&](const std::optional<msplat::rojo::CpuSortTimes> &cpu) {
		test.device.beginFrame();
		timings.Collect(test.device, 0.25);
		timings.Recorded(cpu);
		test.device.endFrame();
	};
	frame(msplat::rojo::CpuSortTimes{.sortMs = 3, .copyMs = 1});
	ROJO_ASSERT(Same(lines(3, 1), timings.Shown()));
	// Half the way, as the GPU's
	frame(msplat::rojo::CpuSortTimes{.sortMs = 5, .copyMs = 2});
	ROJO_ASSERT(Same(lines(4, 1.5), timings.Shown()));
	// The time of a frame that recorded nothing counts for the next one, which makes it the whole way
	test.device.beginFrame();
	timings.Collect(test.device, 0.25);
	test.device.endFrame();
	frame(msplat::rojo::CpuSortTimes{.sortMs = 8, .copyMs = 4});
	ROJO_ASSERT(Same(lines(8, 4), timings.Shown()));
	frame(std::nullopt);
	ROJO_ASSERT(timings.Shown().empty());
	// Starts over
	frame(msplat::rojo::CpuSortTimes{.sortMs = 9, .copyMs = 7});
	ROJO_ASSERT(Same(lines(9, 7), timings.Shown()));
	for (size_t i = 4; i < kWarmUpFrames + 1; ++i)
	{
		frame(msplat::rojo::CpuSortTimes{.sortMs = 6, .copyMs = 2});
		frame(std::nullopt);
	}

	// 11 samples, so the first 10 are left out
	const std::string report   = timings.Finish(test.device);
	const std::string expected = "GPU times: no frame reported any\nCPU sort times, median ms of 1 frames after 10 left out\n" +
	                             FormatLine({"CPU sort, worker", 6}) + "\n" + FormatLine({"CPU sort, copy", 2}) + "\n";
	if (report != expected)
	{
		std::cerr << "expected:\n"
		          << expected << "got:\n"
		          << report;
		return false;
	}
	return true;
}

// The panel grows by a line for each, and scrolls once it is taller than its window.
ROJO_TEST(TimingsShowInThePanel)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	Ui            ui(test.device, nullptr, {}, true);
	const auto    frame = [&]() -> const ImGuiWindow    &{
		// Twice, since ImGui learns a window's content size a frame late
		ui.NewFrame(msplat::app::Camera{}, {640, 500}, true, settings);
		ui.NewFrame(msplat::app::Camera{}, {640, 500}, true, settings);
		return *ImGui::FindWindowByName("3DGS Renderer Controls");
	};

	const float without = frame().ContentSize.y;
	ui.SetTimings({{"precompute", 1}, {"sort", 2}, {"total", 3}});
	const float three = frame().ContentSize.y;
	const float line  = ImGui::GetTextLineHeightWithSpacing();
	ROJO_ASSERT(std::abs(three - without - 3 * line) < 0.5f);
	ui.SetTimings(std::vector<TimeLine>(30, {"pass", 1}));
	const ImGuiWindow &window = frame();
	ROJO_ASSERT(std::abs(window.ContentSize.y - without - 30 * line) < 0.5f);
	ROJO_ASSERT(window.ScrollbarY);
	ui.SetTimings({});
	ROJO_ASSERT(std::abs(frame().ContentSize.y - without) < 0.5f);
	return true;
}

ROJO_TEST(TimingsFormatGpuMemoryReportsBreakdown)
{
	constexpr uint64_t                 kMiB = 1024ull * 1024ull;
	const msplat::rojo::GpuMemoryStats stats{
	    .precomputeBytes    = 20 * kMiB,
	    .sortBytes          = 10 * kMiB,
	    .rasterBytes        = 5 * kMiB,
	    .computeRasterBytes = 15 * kMiB,
	    .cpuSortBytes       = 0,
	};
	ROJO_ASSERT_EQ(std::string("GPU memory: total 100.0 MB (scene 50.0 MB, precompute 20.0 MB, sort 10.0 MB, raster 5.0 MB, compute 15.0 MB)\n"),
	               msplat::rojo::renderer::FormatGpuMemory(50 * kMiB, stats));

	msplat::rojo::GpuMemoryStats withCpu = stats;
	withCpu.cpuSortBytes                 = 4 * kMiB;
	ROJO_ASSERT_EQ(std::string("GPU memory: total 104.0 MB (scene 50.0 MB, precompute 20.0 MB, sort 10.0 MB, raster 5.0 MB, compute 15.0 MB, cpu-sort 4.0 MB)\n"),
	               msplat::rojo::renderer::FormatGpuMemory(50 * kMiB, withCpu));
	return true;
}
