#include "ui.h"
#include "check.h"
#include "frame.h"
#include "models.h"

#include <algorithm>
#include <array>
#include <imgui.h>
#include <imgui_internal.h>
#include <msplat/core/profiling/gpu_telemetry.h>
#if !defined(__ANDROID__)
#	include <imgui_impl_glfw.h>
#endif
#include <rojoRHI/ImGuiAdapter.h>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// The shortest display side the panel is built for
constexpr float kMinDisplay = 64.0f;

// The panel's place and size at 1x, and the room it leaves around it on a touch screen
constexpr float kPanelMargin = 10.0f;
constexpr float kPanelWidth  = 400.0f;

// The frame time when the clock gives none, as one that was just restarted does. Dear ImGui asserts on 0.
constexpr float kDefaultFrameSeconds = 1.0f / 60.0f;

// Input from a GLFW window. Android has no GLFW backend: its Ui gets input from the caller, as a capture has none.
#if defined(__ANDROID__)
bool InitInput(GLFWwindow *)
{
	return false;
}
void ShutdownInput()
{
}
void NewInputFrame()
{
}
#else
bool InitInput(GLFWwindow *window)
{
	return ImGui_ImplGlfw_InitForOther(window, true);
}
void ShutdownInput()
{
	ImGui_ImplGlfw_Shutdown();
}
void NewInputFrame()
{
	ImGui_ImplGlfw_NewFrame();
}
#endif

void BuildSortChoice(SplatSettings &settings, bool waveOps)
{
	ImGui::TextUnformatted("Sort backend:");
	ImGui::SameLine();
	int sort = static_cast<int>(settings.sort);
	ImGui::RadioButton("GPU", &sort, static_cast<int>(SortDevice::Gpu));
	ImGui::SameLine();
	ImGui::RadioButton("CPU", &sort, static_cast<int>(SortDevice::Cpu));
	settings.sort = static_cast<SortDevice>(sort);
	if (settings.sort != SortDevice::Gpu)
	{
		return;
	}
	if (!waveOps)
	{
		settings.sortMethod  = RadixSorter::SortMethod::Prescan;
		settings.sortVariant = RadixSorter::ShaderVariant::Portable;
	}

	int method = static_cast<int>(settings.sortMethod);
	ImGui::RadioButton("Prescan Radix Sort", &method, static_cast<int>(RadixSorter::SortMethod::Prescan));
	ImGui::BeginDisabled(!waveOps);
	ImGui::RadioButton("Integrated Scan Radix Sort", &method, static_cast<int>(RadixSorter::SortMethod::IntegratedScan));
	ImGui::EndDisabled();
	settings.sortMethod = static_cast<RadixSorter::SortMethod>(method);

	int variant = static_cast<int>(settings.sortVariant);
	ImGui::RadioButton("Portable", &variant, static_cast<int>(RadixSorter::ShaderVariant::Portable));
	ImGui::SameLine();
	ImGui::BeginDisabled(!waveOps);
	ImGui::RadioButton("SubgroupOptimized", &variant, static_cast<int>(RadixSorter::ShaderVariant::SubgroupOptimized));
	ImGui::EndDisabled();
	settings.sortVariant = static_cast<RadixSorter::ShaderVariant>(variant);

	ImGui::Checkbox("Async Compute", &settings.asyncCompute);
}

void ApplyUiPresetTuning(SplatSettings &settings, MobilePpwPreset preset)
{
	const MobilePpwTuning tuning = TuningForPreset(preset);
	settings.foveationEnabled    = tuning.foveationEnabled;
	if (tuning.foveationEnabled)
	{
		settings.foveaInnerRadius = tuning.foveaInnerRadius;
		settings.foveaOuterRadius = tuning.foveaOuterRadius;
	}
	settings.shLodPixels        = tuning.shLodPixels;
	settings.ellipseTightness   = tuning.ellipseTightness;
	settings.transmittanceStop  = tuning.transmittanceStop;
	settings.alphaCullThreshold = tuning.alphaCullThreshold;
}

void BuildMobilePpwSection(SplatSettings &settings, const MobilePpwMetrics &ppwMetrics, float scale)
{
	if (!ImGui::CollapsingHeader("Mobile PPW"))
	{
		return;
	}

	constexpr std::array<MobilePpwPreset, 6> kPresets{
	    MobilePpwPreset::Custom,
	    MobilePpwPreset::Ultra,
	    MobilePpwPreset::Balanced,
	    MobilePpwPreset::Eco,
	    MobilePpwPreset::MaxPpw,
	    MobilePpwPreset::AutoBudget,
	};

	ImGui::SetNextItemWidth(180.0f * scale);
	if (ImGui::BeginCombo("PPW preset", MobilePpwPresetName(settings.ppwPreset)))
	{
		for (MobilePpwPreset candidate : kPresets)
		{
			const bool selected = (settings.ppwPreset == candidate);
			if (ImGui::Selectable(MobilePpwPresetName(candidate), selected))
			{
				settings.ppwPreset = candidate;
				if (candidate != MobilePpwPreset::Custom && candidate != MobilePpwPreset::AutoBudget)
				{
					ApplyUiPresetTuning(settings, candidate);
				}
			}
			if (selected)
			{
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}

	if (settings.ppwPreset == MobilePpwPreset::AutoBudget)
	{
		ImGui::SetNextItemWidth(180.0f * scale);
		ImGui::SliderFloat("Target ms", &settings.targetFrameMs, 2.0f, 33.33f, "%.2f ms", ImGuiSliderFlags_AlwaysClamp);
	}

	bool manualEdit = false;
	manualEdit |= ImGui::Checkbox("Foveated 32x16 shading", &settings.foveationEnabled);
	if (settings.foveationEnabled)
	{
		ImGui::Indent();
		ImGui::SetNextItemWidth(160.0f * scale);
		if (ImGui::SliderFloat("Fovea inner r", &settings.foveaInnerRadius, 0.05f, 1.25f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
		{
			settings.foveaOuterRadius = std::max(settings.foveaOuterRadius, settings.foveaInnerRadius + 0.05f);
			manualEdit                = true;
		}
		ImGui::SetNextItemWidth(160.0f * scale);
		if (ImGui::SliderFloat("Fovea outer r", &settings.foveaOuterRadius, 0.10f, 1.60f, "%.2f", ImGuiSliderFlags_AlwaysClamp))
		{
			settings.foveaInnerRadius = std::min(settings.foveaInnerRadius, settings.foveaOuterRadius - 0.05f);
			manualEdit                = true;
		}
		ImGui::Checkbox("Foveation ring overlay", &settings.foveationVis);
		ImGui::Unindent();
	}

	ImGui::SetNextItemWidth(180.0f * scale);
	manualEdit |= ImGui::SliderFloat("Ellipse tightness", &settings.ellipseTightness, 0.35f, 1.25f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SetNextItemWidth(180.0f * scale);
	manualEdit |= ImGui::SliderFloat("Stop transmittance", &settings.transmittanceStop, 1.0f / 255.0f, 0.10f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SetNextItemWidth(180.0f * scale);
	manualEdit |= ImGui::SliderFloat("Alpha cull", &settings.alphaCullThreshold, 1.0f / 255.0f, 0.05f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
	if (manualEdit)
	{
		settings.ppwPreset = MobilePpwPreset::Custom;
	}

	ImGui::Checkbox("HDR RGBA16F compute output", &settings.hdrComputeOutput);
	ImGui::Checkbox("Demo AR depth occluder", &settings.demoOccluder);
	ImGui::Checkbox("TBDR single-pass transmittance", &settings.tbdrSinglePass);

	if (ppwMetrics.valid)
	{
		const ComputeRasterStats &s = ppwMetrics.stats;
		ImGui::Separator();
		ImGui::Text("Active pairs: %u (%u-pass, %u B/px)", s.activePairs, s.sortPasses, s.outputBpp);
		ImGui::Text("Splats: %u vis / %u SH / %u occ", s.visibleSplats, s.shEvalSplats, s.occludedSplats);
		ImGui::Text("Tiles 1x1/2x1/2x2: %u / %u / %u", s.foveatedTiles[0], s.foveatedTiles[1], s.foveatedTiles[2]);
		ImGui::Text("DRAM: %.1f..%.1f MB/f (nom %.1f)", ppwMetrics.totalDramMinMb, ppwMetrics.totalDramMaxMb, ppwMetrics.totalDramNominalMb);
		ImGui::Text("DRAM energy: %.2f mJ/f (12 pJ/bit)", ppwMetrics.dramEnergyNominalMj);
		if (ppwMetrics.gpuMs > 0.0)
		{
			ImGui::Text("Modelled A18 Pro: %.2f mJ/f | %.1f FPS/W", ppwMetrics.a18ProTotalMj, ppwMetrics.a18ProFpsPerWatt);
			ImGui::Text("Modelled SD 8 Elite: %.2f mJ/f | %.1f FPS/W", ppwMetrics.sd8EliteTotalMj, ppwMetrics.sd8EliteFpsPerWatt);
		}
	}
	else
	{
		ImGui::TextDisabled("Select Compute for live DRAM & PPW counters");
	}

	const profiling::GpuTelemetrySample telemetry =
	    ppwMetrics.telemetry.available ? ppwMetrics.telemetry : profiling::SampleGpuTelemetry();
	if (telemetry.available)
	{
		constexpr double kMiB = 1024.0 * 1024.0;
		ImGui::Separator();
		ImGui::Text("Thermal: %s", profiling::ThermalStateName(telemetry.thermalState));
		if (telemetry.deviceUtilizationPct >= 0.0f)
		{
			ImGui::Text("GPU Util: %.0f%% (R %.0f%% / T %.0f%%)",
			            telemetry.deviceUtilizationPct,
			            std::max(0.0f, telemetry.rendererUtilizationPct),
			            std::max(0.0f, telemetry.tilerUtilizationPct));
		}
		if (!telemetry.gpuModel.empty())
		{
			ImGui::Text("Host GPU: %s (%uc)", telemetry.gpuModel.c_str(), telemetry.gpuCoreCount);
		}
		ImGui::Text("TBDR PB: %.1f MB | Tiled: %.1f MB | Splits: %llu",
		            static_cast<double>(telemetry.allocatedPbBytes) / kMiB,
		            static_cast<double>(telemetry.tiledSceneBytes) / kMiB,
		            static_cast<unsigned long long>(telemetry.splitSceneCount));
	}
}

// Returns true when "Reset camera" was pressed. `measured` is whether ImGui's frame times are real ones. With
// `touch`, the panel starts collapsed and cannot be closed, and its size is clamped to the display; `resized` places
// and sizes it again. A `scale` above 1 is that of the fonts and sizes, which ImGui's style has grown by.
bool BuildPanel(const UiInfo &info, const std::vector<TimeLine> &timings, const MobilePpwMetrics &ppwMetrics, const app::Camera &camera, Extent2D framebuffer, bool measured, bool touch, bool resized, float scale,
                bool canResetCamera, SplatSettings &settings, bool &visible, SceneModels *models)
{
	bool            reset   = false;
	const ImVec2    display = ImGui::GetIO().DisplaySize;
	const ImGuiCond placed  = resized ? ImGuiCond_Always : ImGuiCond_FirstUseEver;
	ImGui::SetNextWindowPos(ImVec2(kPanelMargin * scale, kPanelMargin * scale), placed);
	// A size on both axes, so that ImGui draws the window in its first frame
	// A window's is taller where there is room, for the GPU times
	const float height = measured ? std::clamp(display.y - 2 * kPanelMargin, 480.0f, 640.0f) : 480.0f;
	ImVec2      size(kPanelWidth * scale, height * scale);
	if (touch)
	{
		// Above 0, which Dear ImGui would take as a size to fit or to ignore
		size.x = std::max(std::min(size.x, display.x - 2 * kPanelMargin * scale), 1.0f);
		size.y = std::max(std::min(size.y, display.y - 2 * kPanelMargin * scale), 1.0f);
		// Nothing could bring a closed panel back, so it is collapsed instead, and the arrow of the title bar opens it
		ImGui::SetNextWindowCollapsed(true, ImGuiCond_FirstUseEver);
	}
	ImGui::SetNextWindowSize(size, placed);
	if (ImGui::Begin("3DGS Renderer Controls", touch ? nullptr : &visible))
	{
		ImGui::SeparatorText("Performance");
		if (measured)
		{
			const float fps = ImGui::GetIO().Framerate;        // The average of the last 60 frames
			ImGui::Text("FPS: %.1f", fps);
			ImGui::Text("Frame time: %.2f ms", 1000.0f / fps);
		}
		else
		{
			ImGui::TextUnformatted("FPS: not measured");
			ImGui::TextUnformatted("Frame time: not measured");
		}
		ImGui::Text("Framebuffer: %ux%u", framebuffer.width, framebuffer.height);
		for (const TimeLine &line : timings)
		{
			ImGui::TextUnformatted(FormatLine(line).c_str());
		}

		ImGui::SeparatorText("Scene");
		ImGui::Text("Backend: %s", info.backend.c_str());
		ImGui::Text("Device: %s", info.adapter.c_str());
		ImGui::Text("Splats: %u", models ? models->Scene().Count() : info.splatCount);
		ImGui::Text("SH degree: %u", models ? models->Scene().ShDegree() : info.shDegree);

		ImGui::SeparatorText("Camera");
		const math::vec3 position = camera.GetPosition();
		ImGui::Text("Position: %.3f, %.3f, %.3f", position.x, position.y, position.z);
		ImGui::BeginDisabled(!canResetCamera);
		reset = ImGui::Button("Reset camera");
		ImGui::EndDisabled();
		ImGui::PushTextWrapPos(0.0f);
		ImGui::TextDisabled(touch ? "One finger turns, two fingers pinch to move forward and back or slide to move sideways and up or down" : "WASD QE move, right drag turns, H hides");
		ImGui::PopTextWrapPos();

		ImGui::SeparatorText("Rendering");
		int technique = static_cast<int>(settings.technique);
		ImGui::RadioButton("Hardware", &technique, static_cast<int>(SplatTechnique::Hardware));
		ImGui::SameLine();
		ImGui::RadioButton("Transmittance", &technique, static_cast<int>(SplatTechnique::TransmittanceCulling));
		ImGui::SameLine();
		ImGui::RadioButton("Compute", &technique, static_cast<int>(SplatTechnique::ComputeRaster));
		settings.technique = static_cast<SplatTechnique>(technique);
		if (settings.technique == SplatTechnique::TransmittanceCulling)
		{
			ImGui::Indent();
			int chunks = static_cast<int>(settings.transmittance.chunkCount);
			ImGui::SetNextItemWidth(180.0f * scale);        // Leaves room for the labels
			if (ImGui::SliderInt("Chunk count", &chunks, 1, TransmittanceRaster::kMaxChunks, "%d", ImGuiSliderFlags_AlwaysClamp))
			{
				settings.transmittance.chunkCount = static_cast<uint32_t>(chunks);
			}
			ImGui::SetNextItemWidth(180.0f * scale);
			ImGui::SliderFloat("Saturation threshold", &settings.transmittance.saturationThreshold, kMinSaturationThreshold, kMaxSaturationThreshold, "%.3f",
			                   ImGuiSliderFlags_AlwaysClamp);
			ImGui::Unindent();
		}
		// The compute rasterizer sorts by itself
		if (settings.technique != SplatTechnique::ComputeRaster)
		{
			BuildSortChoice(settings, info.waveOps);
		}
		if (models)
		{
			BuildModelSection(*models, scale);
			const uint64_t       sceneBytes = models->Scene().GpuMemoryBytes();
			const GpuMemoryStats gpu        = models->Renderer().GpuMemoryUsage();
			constexpr double     kMiB       = 1024.0 * 1024.0;
			ImGui::SeparatorText("GPU Memory");
			ImGui::Text("Total: %.1f MB (scene %.1f MB)",
			            static_cast<double>(sceneBytes + gpu.Total()) / kMiB,
			            static_cast<double>(sceneBytes) / kMiB);
			ImGui::Text("Passes: pre %.1f, sort %.1f, rast %.1f, comp %.1f MB",
			            static_cast<double>(gpu.precomputeBytes) / kMiB,
			            static_cast<double>(gpu.sortBytes) / kMiB,
			            static_cast<double>(gpu.rasterBytes) / kMiB,
			            static_cast<double>(gpu.computeRasterBytes) / kMiB);
		}
		ImGui::SetNextItemWidth(180.0f * scale);
		if (ImGui::SliderFloat("SH LOD px", &settings.shLodPixels, 0.0f, 12.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp))
		{
			settings.ppwPreset = MobilePpwPreset::Custom;
		}
		BuildMobilePpwSection(settings, ppwMetrics, scale);
	}
	ImGui::End();
	return reset;
}

}        // namespace

float DensityScale(uint32_t density)
{
	// ACONFIGURATION_DENSITY_ANY and _NONE are the two largest values, and _DEFAULT is 0
	constexpr uint32_t kAny = 0xfffe;
	return density == 0 || density >= kAny ? 1.0f : std::max(static_cast<float>(density) / 240.0f, 1.0f);
}

Ui::Ui(Device &device, GLFWwindow *window, UiInfo info, bool visible, float touchScale) :
    m_info(std::move(info)), m_measured(window != nullptr || touchScale > 0.0f), m_glfw(window != nullptr), m_touch(touchScale > 0.0f), m_scale(m_touch ? touchScale : 1.0f), m_visible(visible)
{
	IMGUI_CHECKVERSION();
	ImGui::CreateContext();
	ImGui::GetIO().IniFilename = nullptr;        // No imgui.ini in the working directory
	if (m_touch)
	{
		ImGui::GetStyle().FontScaleDpi = m_scale;
		ImGui::GetStyle().ScaleAllSizes(m_scale);
	}
	if (m_glfw && !InitInput(window))
	{
		ImGui::DestroyContext();
		throw std::runtime_error("Failed to initialize Dear ImGui's GLFW backend");
	}
	const Result<void> initialised = imgui::init({.device = device, .colorFormat = kColorFormat});
	if (!initialised)
	{
		if (m_glfw)
		{
			ShutdownInput();
		}
		ImGui::DestroyContext();
		Check(initialised, "Initializing Dear ImGui");
	}
}

Ui::~Ui()
{
	imgui::shutdown();
	if (m_glfw)
	{
		ShutdownInput();
	}
	ImGui::DestroyContext();
}

bool Ui::WantsMouse() const
{
	return ImGui::GetIO().WantCaptureMouse;
}

bool Ui::WantsKeyboard() const
{
	return ImGui::GetIO().WantCaptureKeyboard;
}

bool Ui::Covers(float x, float y) const
{
	if (ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel))
	{
		return true;
	}
	// Those built in the last frame. ImGui::FindHoveredWindowEx is for use within NewFrame, and here it would go by
	// the frame before.
	return std::ranges::any_of(ImGui::GetCurrentContext()->Windows, [&](const ImGuiWindow *window) {
		return window->Active && !window->Hidden && window->OuterRectClipped.Contains(ImVec2(x, y));
	});
}

void Ui::ReleaseTouch()
{
	ImGuiIO &io = ImGui::GetIO();
	// A press that is still queued, and the widget that holds one, would take the release as a click
	io.ClearEventsQueue();
	ImGui::ClearActiveID();
	io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
	io.AddMouseButtonEvent(0, false);
	io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
}

bool Ui::NewFrame(const app::Camera &camera, Extent2D framebuffer, bool canResetCamera, SplatSettings &settings, SceneModels *models)
{
	imgui::newFrame();
	if (m_glfw)
	{
		NewInputFrame();
	}
	else
	{
		ImGuiIO &io    = ImGui::GetIO();
		io.DisplaySize = ImVec2(static_cast<float>(framebuffer.width), static_cast<float>(framebuffer.height));
		if (m_touch)
		{
			const float seconds = static_cast<float>(m_seconds);
			io.DeltaTime        = seconds > 0.0f ? seconds : kDefaultFrameSeconds;
		}
	}
	// Runs while the panel is hidden too, so that WantsMouse and WantsKeyboard stay right
	ImGui::NewFrame();
	// In a display of a few pixels ImGui would move the panel off its top left, and it would stay there
	const ImVec2 display = ImGui::GetIO().DisplaySize;
	const bool   fits    = display.x >= kMinDisplay && display.y >= kMinDisplay;
	const bool   built   = m_visible && fits;
	const bool   resized = m_touch && (display.x != static_cast<float>(m_panelDisplay.width) || display.y != static_cast<float>(m_panelDisplay.height));
	const bool   reset   = built && BuildPanel(m_info, m_timings, m_ppwMetrics, camera, framebuffer, m_measured, m_touch, resized, m_scale, canResetCamera, settings, m_visible, models);
	if (built)
	{
		m_panelDisplay = framebuffer;
	}
	ImGui::Render();
	return reset;
}

bool Ui::Prepare(CommandList &list)
{
	ImDrawData *drawData = ImGui::GetDrawData();
	imgui::prepare(list, drawData);
	return drawData != nullptr && drawData->TotalVtxCount > 0 && drawData->DisplaySize.x > 0.0f && drawData->DisplaySize.y > 0.0f;
}

void Ui::RenderInPass(CommandList &list)
{
	ImDrawData *drawData = ImGui::GetDrawData();
	if (drawData == nullptr || drawData->TotalVtxCount == 0 || drawData->DisplaySize.x <= 0.0f || drawData->DisplaySize.y <= 0.0f)
	{
		return;
	}
	imgui::render(list, drawData);
}

void Ui::Record(CommandList &list, Texture target, Extent2D extent)
{
	if (!Prepare(list))
	{
		return;
	}

	const std::array toBlend{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toBlend);

	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Load}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "ui"});
	RenderInPass(list);
	list.endRenderPass();
}

}        // namespace msplat::rojo::renderer
