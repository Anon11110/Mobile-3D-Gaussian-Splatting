// The panel of rojo-renderer, drawn offscreen as for a capture with --ui.

#include "splat_renderer.h"
#include "test_support.h"
#include "ui.h"
#include <imgui.h>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RadixSorter;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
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

	SplatSettings settings;        // What the panel shows and changes

	explicit PanelTarget(Device &device) :
	    device(device)
	{
		auto createdTarget   = device.createTexture({.format = Format::BGRA8Unorm, .extent = {kWidth, kHeight, 1}, .usage = TextureUsage::RenderTarget, .label = "target"});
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
		const bool reset = ui.NewFrame(msplat::app::Camera{}, display, canReset, settings);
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
RHI_TEST(RojoRendererUiDrawsItsPanelFromTheFirstFrame)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {.backend = "Test", .adapter = "Adapter", .splatCount = 12, .shDegree = 3}, true);
	RHI_ASSERT(ImGui::GetIO().IniFilename == nullptr);        // No imgui.ini in the working directory

	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	RHI_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, 10));
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, 10, kHeight));
	RHI_ASSERT_EQ(0, panel.Changed(420, 0, kWidth, kHeight));
#endif
	return true;
}

RHI_TEST(RojoRendererUiHiddenPanelLeavesTheImage)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, false);

	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, kHeight));
#endif
	ui.Toggle();
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	RHI_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
#endif
	ui.Toggle();
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, kHeight));
#endif
	return true;
}

// ImGui moves a window into a display that shrinks past it, and leaves it there when the display grows again.
RHI_TEST(RojoRendererUiPanelStaysPutThroughATinyWindow)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	panel.Draw(ui);
	panel.Draw(ui, true, {2, 2});
	panel.Draw(ui);
#ifndef MSPLAT_ROJO_NULL
	RHI_ASSERT(panel.Changed(10, 10, 300, 200) > 50000);
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, kWidth, 10));
	RHI_ASSERT_EQ(0, panel.Changed(0, 0, 10, kHeight));
#endif
	return true;
}

RHI_TEST(RojoRendererUiTellsTheMouseFromTheKeyboard)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	const Ui ui(test.device, nullptr, {}, true);

	ImGuiIO &io            = ImGui::GetIO();
	io.WantCaptureMouse    = true;
	io.WantCaptureKeyboard = false;
	RHI_ASSERT(ui.WantsMouse() && !ui.WantsKeyboard());
	io.WantCaptureMouse    = false;
	io.WantCaptureKeyboard = true;
	RHI_ASSERT(!ui.WantsMouse() && ui.WantsKeyboard());
	return true;
}

RHI_TEST(RojoRendererUiResetsOnlyWhenAllowed)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	RHI_ASSERT(!ClickReset(panel, ui, false));
	RHI_ASSERT(ClickReset(panel, ui, true));        // The same click, so it was on the button
	return true;
}

// The three radio buttons switch the technique. The culling sliders, shown only for culling, change its two
// settings.
RHI_TEST(RojoRendererUiChoosesTheTechnique)
{
	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	Click(panel, ui, 114.0f, 314.0f);        // "Transmittance"
	RHI_ASSERT(panel.settings.technique == SplatTechnique::TransmittanceCulling);
	Click(panel, ui, 42.0f, 337.0f);        // The left end of the chunk slider
	RHI_ASSERT_EQ(uint32_t(1), panel.settings.transmittance.chunkCount);
	panel.settings.transmittance.saturationThreshold = 0.5f;
	Click(panel, ui, 42.0f, 360.0f);        // The left end of the threshold slider, which is its smallest value
	RHI_ASSERT(std::abs(panel.settings.transmittance.saturationThreshold - 0.001f) < 0.002f);

	Click(panel, ui, 236.0f, 314.0f);        // "Compute"
	RHI_ASSERT(panel.settings.technique == SplatTechnique::ComputeRaster);
	// No sliders any more
	panel.settings.transmittance.chunkCount = 4;
	Click(panel, ui, 42.0f, 337.0f);
	RHI_ASSERT_EQ(uint32_t(4), panel.settings.transmittance.chunkCount);

	Click(panel, ui, 27.0f, 314.0f);        // "Hardware"
	RHI_ASSERT(panel.settings.technique == SplatTechnique::Hardware);
	return true;
}

// The sort's radio buttons, below the technique and its sliders. The GPU sort's method and shaders are offered
// with the GPU sort only, and none of it with the compute rasterizer. Every click starts from a setting that
// it would change.
RHI_TEST(RojoRendererUiChoosesTheSort)
{
	using Method  = RadixSorter::SortMethod;
	using Variant = RadixSorter::ShaderVariant;

	TestDevice test;
	RHI_ASSERT(test.valid);
	PanelTarget panel(test.device);
	RHI_ASSERT(panel.valid);
	Ui ui(test.device, nullptr, {}, true);

	Click(panel, ui, kCpuX, kBackendY);
	RHI_ASSERT(panel.settings.sort == SortDevice::Cpu);
	// No method or shaders to choose now
	panel.settings.sortMethod = Method::IntegratedScan;
	Click(panel, ui, kPrescanX, kPrescanY);
	RHI_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	RHI_ASSERT(panel.settings.sortVariant == Variant::Portable);

	Click(panel, ui, kGpuX, kBackendY);
	RHI_ASSERT(panel.settings.sort == SortDevice::Gpu);
	Click(panel, ui, kPrescanX, kPrescanY);
	RHI_ASSERT(panel.settings.sortMethod == Method::Prescan);
	Click(panel, ui, kPrescanX, kIntegratedY);
	RHI_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	RHI_ASSERT(panel.settings.sortVariant == Variant::SubgroupOptimized);
	Click(panel, ui, kPortableX, kVariantY);
	RHI_ASSERT(panel.settings.sortVariant == Variant::Portable);

	// Below the sliders of the culling technique, two rows further down
	panel.settings.technique = SplatTechnique::TransmittanceCulling;
	Click(panel, ui, kCpuX, kBackendY + 2 * kRow);
	RHI_ASSERT(panel.settings.sort == SortDevice::Cpu);

	panel.settings.technique = SplatTechnique::ComputeRaster;
	panel.settings.sort      = SortDevice::Gpu;
	Click(panel, ui, kCpuX, kBackendY);
	RHI_ASSERT(panel.settings.sort == SortDevice::Gpu);
	panel.settings.sortMethod = Method::IntegratedScan;
	Click(panel, ui, kPrescanX, kPrescanY);
	RHI_ASSERT(panel.settings.sortMethod == Method::IntegratedScan);
	Click(panel, ui, kSubgroupX, kVariantY);
	RHI_ASSERT(panel.settings.sortVariant == Variant::Portable);
	return true;
}
