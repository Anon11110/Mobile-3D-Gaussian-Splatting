// The panel of rojo-renderer, drawn offscreen as for a capture with --ui.

#include "frame.h"
#include "models.h"
#include "splat_renderer.h"
#include "test_support.h"
#include "ui.h"
#include <filesystem>
#include <format>
#include <fstream>
#include <imgui.h>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using msplat::rojo::renderer::kColorFormat;
using msplat::rojo::renderer::LoadModel;
using msplat::rojo::renderer::ModelMatrix;
using msplat::rojo::renderer::SceneModels;
using msplat::rojo::renderer::Transform;
using msplat::rojo::renderer::Ui;

namespace
{

constexpr uint32_t kWidth    = 640;
constexpr uint32_t kHeight   = 500;
constexpr uint32_t kRowPitch = kWidth * 4;        // 2560 bytes, a multiple of the copy pitch alignment

// Where the sort's radio buttons are with the hardware technique
constexpr float kRow         = 23.0f;
constexpr float kBackendY    = 337.0f;
constexpr float kPrescanY    = kBackendY + kRow;
constexpr float kIntegratedY = kPrescanY + kRow;
constexpr float kVariantY    = kIntegratedY + kRow;
constexpr float kGpuX        = 126.0f;
constexpr float kCpuX        = 176.0f;
constexpr float kPrescanX    = 27.0f;
constexpr float kPortableX   = 27.0f;
constexpr float kSubgroupX   = 110.0f;

// A target that is cleared to one colour, then drawn over by the panel.
struct PanelTarget
{
	Device  &device;
	Texture  target;
	Buffer   readback;
	Fence    fence;
	uint64_t frame = 0;
	bool     valid = false;

	SplatSettings settings;                // What the panel shows and changes
	SceneModels  *models = nullptr;        // Likewise, if any; changed as in the window
	float         top    = -100.0f;        // Of the window, with models

	explicit PanelTarget(Device &device) :
	    device(device)
	{
		auto createdTarget   = device.createTexture({.format = kColorFormat, .extent = {kWidth, kHeight, 1}, .usage = TextureUsage::RenderTarget, .label = "target"});
		auto createdReadback = device.createBuffer({.size = kRowPitch * kHeight, .memory = Memory::Readback, .label = "readback"});
		auto createdFence    = device.createFence(0, "done");
		if (createdTarget && createdReadback && createdFence)
		{
			target   = *createdTarget;
			readback = *createdReadback;
			fence    = *createdFence;
			valid    = true;
		}
	}
	PanelTarget(const PanelTarget &)            = delete;
	PanelTarget &operator=(const PanelTarget &) = delete;
	~PanelTarget()
	{
		device.destroy(fence);
		device.destroy(readback);
		device.destroy(target);
	}

	// `display` is the framebuffer size the panel is told of, in the top left of the target. Returns what
	// Ui::NewFrame does.
	bool Draw(Ui &ui, bool canReset = true, Extent2D display = {kWidth, kHeight})
	{
		if (models)
		{
			// Room for a model's controls, which the panel at its first size scrolls to
			ImGui::SetWindowSize("3DGS Renderer Controls", ImVec2(400.0f, kHeight - top));
			ImGui::SetWindowPos("3DGS Renderer Controls", ImVec2(10.0f, top));
		}
		const bool reset = ui.NewFrame(msplat::app::Camera{}, display, canReset, settings, models);
		device.beginFrame();
		CommandList      list = device.acquireCommandList(QueueType::Graphics, "panel");
		const std::array toTarget{TextureBarrier{.texture = target, .srcStage = Stage::Copy, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
		list.barrier({}, {}, toTarget);
		const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 1.0f, 0.0f, 1.0f}}};
		list.beginRenderPass({.colors = colors, .area = {0, 0, kWidth, kHeight}, .label = "clear"});
		list.endRenderPass();
		ui.Record(list, target, display);
		const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(target, {.extent = {kWidth, kHeight, 1}}, readback, {.rowPitch = kRowPitch});
		Submit(device, list, fence, ++frame);
		device.wait({fence, frame}, UINT64_MAX);
		if (models)
		{
			models->Apply(device, display, settings);
		}
		return reset;
	}

	// The number of pixels in the box that the panel changed.
	int Changed(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) const
	{
		const auto *pixels = reinterpret_cast<const uint8_t *>(device.cpuPointer(readback));
		int         count  = 0;
		for (uint32_t y = y0; y < y1; ++y)
		{
			for (uint32_t x = x0; x < x1; ++x)
			{
				const uint8_t *p = pixels + y * kRowPitch + x * 4;
				count += !(p[0] == 0 && p[1] == 255 && p[2] == 0 && p[3] == 255);
			}
		}
		return count;
	}
};

// Clicks the middle of "Reset camera", a frame for each event. Returns whether a frame reported it.
bool ClickReset(PanelTarget &panel, Ui &ui, bool canReset)
{
	ImGuiIO &io    = ImGui::GetIO();
	bool     reset = panel.Draw(ui, canReset);        // The window has to exist to be hovered
	io.AddMousePosEvent(64.0f, 251.0f);
	reset |= panel.Draw(ui, canReset);
	io.AddMouseButtonEvent(0, true);
	reset |= panel.Draw(ui, canReset);
	io.AddMouseButtonEvent(0, false);
	reset |= panel.Draw(ui, canReset);
	return reset;
}

// Clicks at (x, y), a frame for each event.
void Click(PanelTarget &panel, Ui &ui, float x, float y)
{
	ImGuiIO &io = ImGui::GetIO();
	panel.Draw(ui);
	io.AddMousePosEvent(x, y);
	panel.Draw(ui);
	io.AddMouseButtonEvent(0, true);
	panel.Draw(ui);
	io.AddMouseButtonEvent(0, false);
	panel.Draw(ui);
}

}        // namespace

// The panel is in the top left corner from the first frame on, and nowhere else.
ROJO_TEST(RojoRendererUiDrawsItsPanelFromTheFirstFrame)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {.backend = "Test", .adapter = "Adapter", .splatCount = 12, .shDegree = 3}, true);
	ROJO_ASSERT(ImGui::GetIO().IniFilename == nullptr);        // No imgui.ini in the working directory

	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, 10));
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, 10, kHeight));
	ROJO_ASSERT_EQ(0, panel.Changed(420, 0, kWidth, kHeight));
#endif
	return true;
}

ROJO_TEST(RojoRendererUiHiddenPanelLeavesTheImage)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, false);

	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, kHeight));
#endif
	ui.Toggle();
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
#endif
	ui.Toggle();
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, kHeight));
#endif
	return true;
}

// ImGui moves a window into a display that shrinks past it, and leaves it there when the display grows again.
ROJO_TEST(RojoRendererUiPanelStaysPutThroughATinyWindow)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	panel.Draw(ui);
	panel.Draw(ui, true, {2, 2});
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, 10));
	ROJO_ASSERT_EQ(0, panel.Changed(0, 0, 10, kHeight));
#endif
	return true;
}

ROJO_TEST(RojoRendererUiTellsTheMouseFromTheKeyboard)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	const Ui ui(test.device, nullptr, {}, true);

	ImGuiIO &io            = ImGui::GetIO();
	io.WantCaptureMouse    = true;
	io.WantCaptureKeyboard = false;
	ROJO_ASSERT(ui.WantsMouse() && !ui.WantsKeyboard());
	io.WantCaptureMouse    = false;
	io.WantCaptureKeyboard = true;
	ROJO_ASSERT(!ui.WantsMouse() && ui.WantsKeyboard());
	return true;
}

ROJO_TEST(RojoRendererUiResetsOnlyWhenAllowed)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	ROJO_ASSERT(!ClickReset(panel, ui, false));
	ROJO_ASSERT(ClickReset(panel, ui, true));        // The same click, so it was on the button
	return true;
}

// The three radio buttons switch the technique. The culling sliders, shown only for culling, change its two
// settings.
ROJO_TEST(RojoRendererUiChoosesTheTechnique)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	Click(panel, ui, 114.0f, 314.0f);        // "Transmittance"
	ROJO_ASSERT(panel.settings.technique == SplatTechnique::TransmittanceCulling);
	Click(panel, ui, 42.0f, 337.0f);        // The left end of the chunk slider
	ROJO_ASSERT_EQ(uint32_t(1), panel.settings.transmittance.chunkCount);
	panel.settings.transmittance.saturationThreshold = 0.5f;
	Click(panel, ui, 42.0f, 360.0f);        // The left end of the threshold slider, which is its smallest value
	ROJO_ASSERT(std::abs(panel.settings.transmittance.saturationThreshold - 0.001f) < 0.002f);

	Click(panel, ui, 236.0f, 314.0f);        // "Compute"
	ROJO_ASSERT(panel.settings.technique == SplatTechnique::ComputeRaster);
	// No sliders any more
	panel.settings.transmittance.chunkCount = 4;
	Click(panel, ui, 42.0f, 337.0f);
	ROJO_ASSERT_EQ(uint32_t(4), panel.settings.transmittance.chunkCount);

	Click(panel, ui, 27.0f, 314.0f);        // "Hardware"
	ROJO_ASSERT(panel.settings.technique == SplatTechnique::Hardware);
	return true;
}

// The sort's radio buttons, below the technique and its sliders. The GPU sort's method and shaders are offered
// with the GPU sort only, and none of it with the compute rasterizer. Every click starts from a setting that
// it would change.
ROJO_TEST(RojoRendererUiChoosesTheSort)
{
	using Method  = RadixSorter::SortMethod;
	using Variant = RadixSorter::ShaderVariant;

	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	Click(panel, ui, kCpuX, kBackendY);
	ROJO_ASSERT(panel.settings.sort == SortDevice::Cpu);
	// No method or shaders to choose now
	panel.settings.sortMethod = Method::IntegratedScan;
	Click(panel, ui, kPrescanX, kPrescanY);
	ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);

	Click(panel, ui, kGpuX, kBackendY);
	ROJO_ASSERT(panel.settings.sort == SortDevice::Gpu);
	Click(panel, ui, kPrescanX, kPrescanY);
	ROJO_ASSERT(panel.settings.sortMethod == Method::Prescan);
	Click(panel, ui, kPrescanX, kIntegratedY);
	ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	ROJO_ASSERT(panel.settings.sortVariant == Variant::SubgroupOptimized);
	Click(panel, ui, kPortableX, kVariantY);
	ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);

	// Below the sliders of the culling technique, two rows further down
	panel.settings.technique = SplatTechnique::TransmittanceCulling;
	Click(panel, ui, kCpuX, kBackendY + 2 * kRow);
	ROJO_ASSERT(panel.settings.sort == SortDevice::Cpu);

	panel.settings.technique = SplatTechnique::ComputeRaster;
	panel.settings.sort      = SortDevice::Gpu;
	Click(panel, ui, kCpuX, kBackendY);
	ROJO_ASSERT(panel.settings.sort == SortDevice::Gpu);
	panel.settings.sortMethod = Method::IntegratedScan;
	Click(panel, ui, kPrescanX, kPrescanY);
	ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);
	return true;
}

// Without wave operations, the two GPU sort choices that need them are disabled and reset to portable prescan.
ROJO_TEST(RojoRendererUiDisablesWaveSortsWithoutWaveOps)
{
	using Method  = RadixSorter::SortMethod;
	using Variant = RadixSorter::ShaderVariant;

	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);

	{
		Ui ui(test.device, nullptr, {.waveOps = false}, true);
		Click(panel, ui, kPrescanX, kIntegratedY);
		ROJO_ASSERT(panel.settings.sortMethod == Method::Prescan);
		Click(panel, ui, kSubgroupX, kVariantY);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);

		panel.settings.sortMethod  = Method::IntegratedScan;
		panel.settings.sortVariant = Variant::SubgroupOptimized;
		Click(panel, ui, kPrescanX, kPrescanY);
		ROJO_ASSERT(panel.settings.sortMethod == Method::Prescan);
		Click(panel, ui, kPortableX, kVariantY);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);

		panel.settings.sort        = SortDevice::Cpu;
		panel.settings.sortMethod  = Method::IntegratedScan;
		panel.settings.sortVariant = Variant::SubgroupOptimized;
		panel.Draw(ui);
		ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::SubgroupOptimized);
		Click(panel, ui, kGpuX, kBackendY);
		ROJO_ASSERT(panel.settings.sort == SortDevice::Gpu);
		ROJO_ASSERT(panel.settings.sortMethod == Method::Prescan);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);

		panel.settings.technique   = SplatTechnique::ComputeRaster;
		panel.settings.sortMethod  = Method::IntegratedScan;
		panel.settings.sortVariant = Variant::SubgroupOptimized;
		panel.Draw(ui);
		ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::SubgroupOptimized);
		Click(panel, ui, 27.0f, 314.0f);        // "Hardware"
		ROJO_ASSERT(panel.settings.technique == SplatTechnique::Hardware);
		ROJO_ASSERT(panel.settings.sortMethod == Method::Prescan);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::Portable);
	}

	{
		Ui ui(test.device, nullptr, {.waveOps = true}, true);
		Click(panel, ui, kPrescanX, kIntegratedY);
		ROJO_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
		Click(panel, ui, kSubgroupX, kVariantY);
		ROJO_ASSERT(panel.settings.sortVariant == Variant::SubgroupOptimized);
	}
	return true;
}

namespace
{

// Where the model controls are, with the window as PanelTarget places it. The first model is open.
constexpr float kShift       = -87.0f;        // The window's top is 100 above the target's, and the sort has a row more
constexpr float kLoadX       = 304.0f;
constexpr float kLoadY       = 453.0f + kShift;
constexpr float kComboX      = 138.0f;
constexpr float kFirstModelY = 473.0f + kShift;
constexpr float kRemoveY     = 490.0f + kShift;
constexpr float kNodeRow     = kRemoveY - kFirstModelY;        // From a closed model's node to the next's
constexpr float kPositionY   = 509.0f + kShift;
constexpr float kRotationY   = 532.0f + kShift;
constexpr float kScaleY      = 555.0f + kShift;
constexpr float kResetY      = 575.0f + kShift;
constexpr float kModelNodeX  = 70.0f;
constexpr float kRemoveX     = 63.0f;
constexpr float kResetX      = 95.0f;
constexpr float kScaleX      = 158.0f;
constexpr float kXs[3]       = {77.0f, 158.0f, 239.0f};

// Presses at (x, y), moves `by` pixels to the right and lets go.
void Drag(PanelTarget &panel, Ui &ui, float x, float y, float by)
{
	ImGuiIO &io = ImGui::GetIO();
	io.AddMousePosEvent(x, y);
	panel.Draw(ui);
	io.AddMouseButtonEvent(0, true);
	panel.Draw(ui);
	io.AddMousePosEvent(x + by, y);
	panel.Draw(ui);
	io.AddMouseButtonEvent(0, false);
	panel.Draw(ui);
}

// A working directory with the files of two of the panel's models, one splat in the garden and two in the kitchen.
struct ModelDirectory
{
	std::filesystem::path previous = std::filesystem::current_path();
	std::filesystem::path path     = std::filesystem::temp_directory_path() / std::format("msplat-rojo-panel-{}", std::random_device{}());

	ModelDirectory()
	{
		std::filesystem::create_directories(path / "assets/splats/garden");
		std::filesystem::create_directories(path / "assets/splats/kitchen");
		std::filesystem::current_path(path);
		Write("assets/splats/garden/garden-7k.splat", 1);
		Write("assets/splats/kitchen/kitchen-7k.splat", 2);
	}
	ModelDirectory(const ModelDirectory &)            = delete;
	ModelDirectory &operator=(const ModelDirectory &) = delete;
	~ModelDirectory()
	{
		std::error_code ignored;
		std::filesystem::current_path(previous, ignored);
		std::filesystem::remove_all(path, ignored);
	}

	static void Write(const char *file, uint32_t count)
	{
		std::ofstream out(file, std::ios::binary);
		for (uint32_t i = 0; i < count; ++i)
		{
			const float   values[6] = {0.3f + float(i), -0.2f, 0.1f, 0.1f, 0.1f, 0.1f};
			const uint8_t bytes[8]  = {255, 255, 255, 255, 255, 128, 128, 128};
			out.write(reinterpret_cast<const char *>(values), sizeof(values));
			out.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
		}
	}
};

// Whether the scene's centres of `model`, which starts at splat `first`, are those of its transform.
bool Placed(const SceneModels &models, size_t model, size_t first)
{
	const auto              &splats = *models.Models()[model].splats;
	const msplat::math::mat4 matrix = ModelMatrix(models.Models()[model].transform);
	const msplat::math::vec3 world(matrix * msplat::math::vec4(splats.posX[0], splats.posY[0], splats.posZ[0], 1.0f));
	const float              error = msplat::math::Length(models.Scene().Positions()[first] - world);
	if (error > 1e-5f)
	{
		std::cerr << "model " << model << " is " << error << " from its place" << std::endl;
	}
	return error <= 1e-5f;
}

}        // namespace

// Load and Remove, offering the files that exist.
ROJO_TEST(RojoRendererUiLoadsAndRemovesModels)
{
	const ModelDirectory directory;
	TestDevice           test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui   ui(test.device, nullptr, {}, true);
	auto models = SceneModels::Create(test.device, {});
	ROJO_ASSERT(models.has_value());
	panel.models = &*models;

	// The first file that exists is offered
	Click(panel, ui, kLoadX, kLoadY);
	ROJO_ASSERT_EQ(size_t(1), models->Models().size());
	ROJO_ASSERT(models->Models()[0].name == "Garden (7K)");

	// The list has the two that exist, so its second entry is the kitchen
	Click(panel, ui, kComboX, kLoadY);
	Click(panel, ui, kComboX, kLoadY + 36.0f);
	ROJO_ASSERT_EQ(4, models->selected);
	Click(panel, ui, kLoadX, kLoadY);
	ROJO_ASSERT_EQ(size_t(2), models->Models().size());
	ROJO_ASSERT(models->Models()[1].name == "Kitchen (7K)");
	ROJO_ASSERT_EQ(uint32_t(3), models->Scene().Count());

	Click(panel, ui, kModelNodeX, kFirstModelY);
	Click(panel, ui, kRemoveX, kRemoveY);
	ROJO_ASSERT_EQ(size_t(1), models->Models().size());
	ROJO_ASSERT(models->Models()[0].name == "Kitchen (7K)");
	ROJO_ASSERT_EQ(uint32_t(2), models->Scene().Count());
	models->Destroy(test.device);
	return true;
}

// Each component of position and rotation, the scale and Reset, from values that they have to change.
ROJO_TEST(RojoRendererUiMovesAModel)
{
	const ModelDirectory directory;
	TestDevice           test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui         ui(test.device, nullptr, {}, true);
	const auto garden  = LoadModel("assets/splats/garden/garden-7k.splat");
	const auto kitchen = LoadModel("assets/splats/kitchen/kitchen-7k.splat");
	ROJO_ASSERT(garden.has_value() && kitchen.has_value());
	auto models = SceneModels::Create(test.device, {*garden, *kitchen});
	ROJO_ASSERT(models.has_value());
	panel.models = &*models;

	Transform expected{.position = {1.0f, 2.0f, 3.0f}, .rotation = {10.0f, 20.0f, 30.0f}, .scale = 2.0f};
	models->SetTransform(0, expected);
	Click(panel, ui, kModelNodeX, kFirstModelY);
	const auto matches = [&] {
		const Transform &actual = models->Models()[0].transform;
		if (msplat::math::Length(actual.position - expected.position) > 1e-4f || msplat::math::Length(actual.rotation - expected.rotation) > 1e-4f ||
		    std::abs(actual.scale - expected.scale) > 1e-4f)
		{
			std::cerr << std::format("position {} {} {}, rotation {} {} {}, scale {}", actual.position.x, actual.position.y, actual.position.z,
			                         actual.rotation.x, actual.rotation.y, actual.rotation.z, actual.scale)
			          << std::endl;
			return false;
		}
		// The other model stays
		return Placed(*models, 0, 0) && Placed(*models, 1, 1) && models->Models()[1].transform.position == msplat::math::vec3(0.0f);
	};
	ROJO_ASSERT(matches());

	// 0.1 per pixel for the position, 1 degree for the rotation, 0.01 for the scale
	for (int axis = 0; axis < 3; ++axis)
	{
		Drag(panel, ui, kXs[axis], kPositionY, 20.0f);
		expected.position[axis] += 2.0f;
		ROJO_ASSERT(matches());
		Drag(panel, ui, kXs[axis], kRotationY, -15.0f);
		expected.rotation[axis] -= 15.0f;
		ROJO_ASSERT(matches());
	}
	Drag(panel, ui, kScaleX, kScaleY, 30.0f);
	expected.scale += 0.3f;
	ROJO_ASSERT(matches());

	Click(panel, ui, kResetX, kResetY);
	expected = {};
	ROJO_ASSERT(matches());

	// The ends of the panel's ranges
	models->SetTransform(0, {.position = {99.0f, -99.0f, 0.0f}, .rotation = {179.0f, 0.0f, 0.0f}, .scale = 9.9f});
	expected = {.position = {100.0f, -99.0f, 0.0f}, .rotation = {180.0f, 0.0f, 0.0f}, .scale = 10.0f};
	Drag(panel, ui, kXs[0], kPositionY, 50.0f);
	Drag(panel, ui, kXs[0], kRotationY, 50.0f);
	Drag(panel, ui, kScaleX, kScaleY, 50.0f);
	ROJO_ASSERT(matches());
	Drag(panel, ui, kXs[1], kPositionY, -60.0f);
	Drag(panel, ui, kScaleX - 60.0f, kScaleY, -1200.0f);
	expected.position.y = -100.0f;
	expected.scale      = 0.01f;
	ROJO_ASSERT(matches());
	models->Destroy(test.device);
	return true;
}

// The controls of the second model move, reset and remove it, and leave the first alone.
ROJO_TEST(RojoRendererUiActsOnTheModelItShows)
{
	const ModelDirectory directory;
	TestDevice           test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui         ui(test.device, nullptr, {}, true);
	const auto garden  = LoadModel("assets/splats/garden/garden-7k.splat");
	const auto kitchen = LoadModel("assets/splats/kitchen/kitchen-7k.splat");
	ROJO_ASSERT(garden.has_value() && kitchen.has_value());
	auto models = SceneModels::Create(test.device, {*garden, *kitchen});
	ROJO_ASSERT(models.has_value());
	panel.models = &*models;
	const msplat::math::vec3 first(1.0f, 2.0f, 3.0f);
	models->SetTransform(0, {.position = first});

	// The first stays closed, so the second is a row below it. With the window a row higher, the second's node and
	// controls are where the first's usually are.
	panel.top -= kNodeRow;
	Click(panel, ui, kModelNodeX, kFirstModelY);
	Drag(panel, ui, kXs[0], kPositionY, 20.0f);
	ROJO_ASSERT(models->Models()[0].transform.position == first);
	ROJO_ASSERT(std::abs(models->Models()[1].transform.position.x - 2.0f) < 1e-4f);
	ROJO_ASSERT(Placed(*models, 0, 0) && Placed(*models, 1, 1));

	Click(panel, ui, kResetX, kResetY);
	ROJO_ASSERT(models->Models()[0].transform.position == first);
	ROJO_ASSERT(models->Models()[1].transform.position == msplat::math::vec3(0.0f));
	ROJO_ASSERT(Placed(*models, 0, 0) && Placed(*models, 1, 1));

	Click(panel, ui, kRemoveX, kRemoveY);
	ROJO_ASSERT_EQ(size_t(1), models->Models().size());
	ROJO_ASSERT(models->Models()[0].name == "Garden (7K)");
	models->Destroy(test.device);
	return true;
}

// A model keeps its node closed when the open one before it is removed, though it takes its place.
ROJO_TEST(RojoRendererUiKeepsAModelsNodeAsItWas)
{
	const ModelDirectory directory;
	TestDevice           test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui         ui(test.device, nullptr, {}, true);
	const auto garden  = LoadModel("assets/splats/garden/garden-7k.splat");
	const auto kitchen = LoadModel("assets/splats/kitchen/kitchen-7k.splat");
	ROJO_ASSERT(garden.has_value() && kitchen.has_value());
	auto models = SceneModels::Create(test.device, {*garden, *kitchen});
	ROJO_ASSERT(models.has_value());
	panel.models = &*models;

	Click(panel, ui, kModelNodeX, kFirstModelY);
	Click(panel, ui, kRemoveX, kRemoveY);
	ROJO_ASSERT_EQ(size_t(1), models->Models().size());
	// A closed node has no button here
	Click(panel, ui, kRemoveX, kRemoveY);
	ROJO_ASSERT_EQ(size_t(1), models->Models().size());
	// Once opened it has
	Click(panel, ui, kModelNodeX, kFirstModelY);
	Click(panel, ui, kRemoveX, kRemoveY);
	ROJO_ASSERT(models->Models().empty());
	models->Destroy(test.device);
	return true;
}

// A file that cannot be loaded leaves the models, and the panel says why, in red.
ROJO_TEST(RojoRendererUiShowsWhyALoadFailed)
{
	const ModelDirectory directory;
	std::ofstream("assets/splats/garden/garden-7k.splat", std::ios::binary) << "not splats";
	TestDevice test;
	ROJO_ASSERT(test.valid);
	PanelTarget panel(test.device);
	ROJO_ASSERT(panel.valid);
	Ui   ui(test.device, nullptr, {}, true);
	auto models = SceneModels::Create(test.device, {});
	ROJO_ASSERT(models.has_value());
	panel.models = &*models;

	// The bytes of red and blue in a pixel
	constexpr size_t kRed  = kColorFormat == Format::BGRA8Unorm ? 2 : 0;
	constexpr size_t kBlue = 2 - kRed;
	const auto       red   = [&] {
		const auto *pixels = reinterpret_cast<const uint8_t *>(test.device.cpuPointer(panel.readback));
		int         count  = 0;
		for (size_t i = 0; i < size_t(kRowPitch) * kHeight; i += 4)
		{
			count += pixels[i + kRed] > 200 && pixels[i + 1] > 60 && pixels[i + 1] < 140 && pixels[i + kBlue] > 60 && pixels[i + kBlue] < 140;
		}
		return count;
	};
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(0, red());
#endif
	Click(panel, ui, kLoadX, kLoadY);
	ROJO_ASSERT(models->Models().empty());
	ROJO_ASSERT(models->Message().find("garden-7k.splat") != std::string::npos);
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(red() > 100);
#endif
	models->Destroy(test.device);
	return true;
}
