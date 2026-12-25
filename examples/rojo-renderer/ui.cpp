#include "ui.h"
#include "check.h"
#include "frame.h"
#include "models.h"

#include <algorithm>
#include <array>
#include <imgui.h>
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

// Input from a window. Android has no GLFW backend, and a Ui is only made there without a window.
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

void BuildSortChoice(SplatSettings &settings)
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

	int method = static_cast<int>(settings.sortMethod);
	ImGui::RadioButton("Prescan Radix Sort", &method, static_cast<int>(RadixSorter::SortMethod::Prescan));
	ImGui::RadioButton("Integrated Scan Radix Sort", &method, static_cast<int>(RadixSorter::SortMethod::IntegratedScan));
	settings.sortMethod = static_cast<RadixSorter::SortMethod>(method);

	int variant = static_cast<int>(settings.sortVariant);
	ImGui::RadioButton("Portable", &variant, static_cast<int>(RadixSorter::ShaderVariant::Portable));
	ImGui::SameLine();
	ImGui::RadioButton("SubgroupOptimized", &variant, static_cast<int>(RadixSorter::ShaderVariant::SubgroupOptimized));
	settings.sortVariant = static_cast<RadixSorter::ShaderVariant>(variant);

	ImGui::Checkbox("Async Compute", &settings.asyncCompute);
}

// Returns true when "Reset camera" was pressed. `measured` is whether ImGui's frame times are real ones.
bool BuildPanel(const UiInfo &info, const std::vector<TimeLine> &timings, const app::Camera &camera, Extent2D framebuffer, bool measured,
                bool canResetCamera, SplatSettings &settings, bool &visible, SceneModels *models)
{
	bool reset = false;
	ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
	// A size on both axes, so that ImGui draws the window in its first frame
	// A window's is taller where there is room, for the GPU times
	const float height = measured ? std::clamp(ImGui::GetIO().DisplaySize.y - 20.0f, 480.0f, 640.0f) : 480.0f;
	ImGui::SetNextWindowSize(ImVec2(400, height), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("3DGS Renderer Controls", &visible))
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
		ImGui::TextDisabled("WASD QE move, right drag turns, H hides");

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
			ImGui::SetNextItemWidth(180.0f);        // Leaves room for the labels
			if (ImGui::SliderInt("Chunk count", &chunks, 1, TransmittanceRaster::kMaxChunks, "%d", ImGuiSliderFlags_AlwaysClamp))
			{
				settings.transmittance.chunkCount = static_cast<uint32_t>(chunks);
			}
			ImGui::SetNextItemWidth(180.0f);
			ImGui::SliderFloat("Saturation threshold", &settings.transmittance.saturationThreshold, kMinSaturationThreshold, kMaxSaturationThreshold, "%.3f",
			                   ImGuiSliderFlags_AlwaysClamp);
			ImGui::Unindent();
		}
		// The compute rasterizer sorts by itself
		if (settings.technique != SplatTechnique::ComputeRaster)
		{
			BuildSortChoice(settings);
		}
		if (models)
		{
			BuildModelSection(*models);
		}
	}
	ImGui::End();
	return reset;
}

}        // namespace

Ui::Ui(Device &device, GLFWwindow *window, UiInfo info, bool visible) :
    m_info(std::move(info)), m_window(window != nullptr), m_visible(visible)
{
	IMGUI_CHECKVERSION();
	ImGui::CreateContext();
	ImGui::GetIO().IniFilename = nullptr;        // No imgui.ini in the working directory
	if (m_window && !InitInput(window))
	{
		ImGui::DestroyContext();
		throw std::runtime_error("Failed to initialize Dear ImGui's GLFW backend");
	}
	const Result<void> initialised = imgui::init({.device = device, .colorFormat = kColorFormat});
	if (!initialised)
	{
		if (m_window)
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
	if (m_window)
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

bool Ui::NewFrame(const app::Camera &camera, Extent2D framebuffer, bool canResetCamera, SplatSettings &settings, SceneModels *models)
{
	imgui::newFrame();
	if (m_window)
	{
		NewInputFrame();
	}
	else
	{
		ImGui::GetIO().DisplaySize = ImVec2(static_cast<float>(framebuffer.width), static_cast<float>(framebuffer.height));
	}
	// Runs while the panel is hidden too, so that WantsMouse and WantsKeyboard stay right
	ImGui::NewFrame();
	// In a display of a few pixels ImGui would move the panel off its top left, and it would stay there
	const ImVec2 display = ImGui::GetIO().DisplaySize;
	const bool   fits    = display.x >= kMinDisplay && display.y >= kMinDisplay;
	const bool   reset   = m_visible && fits && BuildPanel(m_info, m_timings, camera, framebuffer, m_window, canResetCamera, settings, m_visible, models);
	ImGui::Render();
	return reset;
}

void Ui::Record(CommandList &list, Texture target, Extent2D extent)
{
	ImDrawData *drawData = ImGui::GetDrawData();
	imgui::prepare(list, drawData);
	if (drawData->TotalVtxCount == 0)
	{
		return;
	}

	const std::array toBlend{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toBlend);

	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Load}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "ui"});
	imgui::render(list, drawData);
	list.endRenderPass();
}

}        // namespace msplat::rojo::renderer
