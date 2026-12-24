#include "test_support.h"
#include <cmath>
#include <imgui.h>
#include <rojoRHI/ImGuiAdapter.h>

using namespace rojoRHI;
using namespace msplat::rojo::test;

// third-party/imgui, which the current renderer uses, is older than this.
static_assert(IMGUI_VERSION_NUM >= 19280, "these are not the Dear ImGui headers of msplat-imgui-rojo");

namespace
{

constexpr uint32_t kWidth    = 128;
constexpr uint32_t kHeight   = 64;
constexpr uint32_t kRowPitch = kWidth * 4;        // 512 bytes, a multiple of the copy pitch alignment

using Pixel = std::array<int, 4>;        // RGBA

// The clear colour (0, 0.2, 0.4, 1) as the target stores it.
constexpr Pixel kBackground{0, 51, 102, 255};
constexpr Pixel kOrange{255, 128, 0, 255};
constexpr Pixel kGreen{0, 255, 0, 255};
constexpr Pixel kWhite{255, 255, 255, 255};

// An ImGui context with no platform backend; shuts the renderer down if a test leaves early.
struct ImGuiSession
{
	bool rendererReady = false;

	ImGuiSession()
	{
		IMGUI_CHECKVERSION();        // the headers and the linked library must be the same ImGui
		ImGui::CreateContext();
		ImGuiIO &io    = ImGui::GetIO();
		io.IniFilename = nullptr;
		io.DisplaySize = ImVec2(float(kWidth), float(kHeight));
		io.DeltaTime   = 1.0f / 60.0f;
	}
	~ImGuiSession()
	{
		if (rendererReady)
		{
			imgui::shutdown();
		}
		ImGui::DestroyContext();
	}
};

bool WantsTexture(const ImDrawData &drawData, ImTextureStatus status)
{
	for (const ImTextureData *texture : *drawData.Textures)
	{
		if (texture->Status == status)
		{
			return true;
		}
	}
	return false;
}

// Records the draw data of the ImGui frame just rendered over a cleared target, and waits for it.
void DrawFrame(Device &device, Texture target, Buffer readback, Fence fence, uint64_t frame)
{
	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "imgui");
	imgui::prepare(list, ImGui::GetDrawData());
	const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);
	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 0.2f, 0.4f, 1.0f}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, kWidth, kHeight}, .label = "imgui"});
	imgui::render(list, ImGui::GetDrawData());
	list.endRenderPass();
	const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(target, {.extent = {kWidth, kHeight, 1}}, readback, {.rowPitch = kRowPitch});
	Submit(device, list, fence, frame);
	device.wait({fence, frame}, UINT64_MAX);
}

struct Box
{
	int x0, y0, x1, y1;        // x1 and y1 are outside the box

	bool Contains(int x, int y) const
	{
		return x >= x0 && x < x1 && y >= y0 && y < y1;
	}
};

// Boxes in target pixels.
constexpr Box kRect{8, 8, 24, 20};
constexpr Box kClip{40, 8, 56, 24};

// Draws an orange rectangle on kRect, and a larger green one clipped to kClip.
void DrawBoxes(float pixelsPerUnit)
{
	const auto  point = [pixelsPerUnit](int x, int y) { return ImVec2(float(x) / pixelsPerUnit, float(y) / pixelsPerUnit); };
	ImDrawList *draw  = ImGui::GetForegroundDrawList();
	draw->AddRectFilled(point(kRect.x0, kRect.y0), point(kRect.x1, kRect.y1), IM_COL32(255, 128, 0, 255));
	draw->PushClipRect(point(kClip.x0, kClip.y0), point(kClip.x1, kClip.y1));
	draw->AddRectFilled(point(32, 0), point(72, 40), IM_COL32(0, 255, 0, 255));
	draw->PopClipRect();
}

// Checks a pixel that only DrawBoxes may have touched.
bool MatchesBoxes(int x, int y, const Pixel &actual)
{
	const Pixel expected = kRect.Contains(x, y) ? kOrange : kClip.Contains(x, y) ? kGreen :
	                                                                               kBackground;
	if (actual != expected)
	{
		std::cerr << "pixel (" << x << ", " << y << "): expected RGBA " << expected[0] << " " << expected[1] << " " << expected[2] << " " << expected[3]
		          << " but got " << actual[0] << " " << actual[1] << " " << actual[2] << " " << actual[3] << std::endl;
		return false;
	}
	return true;
}

// Every pixel of an RGBA8 image is known except those inside `glyph`, the quad of a large 'O'.
bool CheckImage(const uint8_t *pixels, const Box &glyph)
{
	int lit    = 0;
	int opaque = 0;
	for (int y = 0; y < int(kHeight); ++y)
	{
		for (int x = 0; x < int(kWidth); ++x)
		{
			const uint8_t *p = pixels + y * kRowPitch + x * 4;
			const Pixel    actual{p[0], p[1], p[2], p[3]};
			if (glyph.Contains(x, y))
			{
				lit += actual != kBackground;
				opaque += actual == kWhite;
				continue;
			}
			if (!MatchesBoxes(x, y, actual))
			{
				return false;
			}
		}
	}

	// The middle of an 'O' is empty. It would be filled if the glyph sampled a texture that was never written.
	const uint8_t *middle = pixels + (glyph.y0 + glyph.y1) / 2 * kRowPitch + (glyph.x0 + glyph.x1) / 2 * 4;
	ROJO_ASSERT(Pixel({middle[0], middle[1], middle[2], middle[3]}) == kBackground);
	ROJO_ASSERT(lit > 40);
	ROJO_ASSERT(opaque > 10);
	return true;
}

}        // namespace

ROJO_TEST(ImGuiAdapterDrawsRectanglesAndText)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	auto target = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kWidth, kHeight, 1}, .usage = TextureUsage::RenderTarget, .label = "target"});
	ROJO_ASSERT(target.has_value());
	auto readback = device.createBuffer({.size = kRowPitch * kHeight, .memory = Memory::Readback, .label = "readback"});
	ROJO_ASSERT(readback.has_value());
	auto fence = device.createFence(0, "done");
	ROJO_ASSERT(fence.has_value());

	{
		ImGuiSession session;
		auto         initialised = imgui::init({.device = device, .colorFormat = Format::RGBA8Unorm});
		ROJO_ASSERT(initialised.has_value());
		session.rendererReady = true;

		// First frame: creates the font texture.
		imgui::newFrame();
		ImGui::NewFrame();
		DrawBoxes(1.0f);
		ImGui::Render();
		ROJO_ASSERT(WantsTexture(*ImGui::GetDrawData(), ImTextureStatus_WantCreate));
		DrawFrame(device, *target, *readback, *fence, 1);

		// Second frame: a glyph size not used before, so the font texture is updated.
		constexpr float  kFontSize = 39.0f;
		constexpr ImVec2 kTextPos(88.0f, 16.0f);
		imgui::newFrame();
		ImGui::NewFrame();
		DrawBoxes(1.0f);
		ImGui::GetForegroundDrawList()->AddText(ImGui::GetFont(), kFontSize, kTextPos, IM_COL32(255, 255, 255, 255), "O");
		const ImFontGlyph *o = ImGui::GetFont()->GetFontBaked(kFontSize)->FindGlyph('O');
		const Box          glyph{int(std::floor(kTextPos.x + o->X0)), int(std::floor(kTextPos.y + o->Y0)), int(std::ceil(kTextPos.x + o->X1)), int(std::ceil(kTextPos.y + o->Y1))};
		ImGui::Render();
		ROJO_ASSERT(WantsTexture(*ImGui::GetDrawData(), ImTextureStatus_WantUpdates));
		DrawFrame(device, *target, *readback, *fence, 2);

		ROJO_ASSERT(glyph.x0 >= 76 && glyph.x1 <= int(kWidth) && glyph.y0 >= 0 && glyph.y1 <= int(kHeight));
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT(CheckImage(reinterpret_cast<const uint8_t *>(device.cpuPointer(*readback)), glyph));
#endif

		imgui::shutdown();
		session.rendererReady = false;
		ROJO_ASSERT(ImGui::GetIO().BackendRendererUserData == nullptr);
	}

	device.destroy(*fence);
	device.destroy(*readback);
	device.destroy(*target);
	return true;
}

// A Retina display: ImGui works in half as many units as the target has pixels, and the target is BGRA.
ROJO_TEST(ImGuiAdapterScalesToABgraFramebuffer)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	auto target = device.createTexture({.format = Format::BGRA8Unorm, .extent = {kWidth, kHeight, 1}, .usage = TextureUsage::RenderTarget, .label = "target"});
	ROJO_ASSERT(target.has_value());
	auto readback = device.createBuffer({.size = kRowPitch * kHeight, .memory = Memory::Readback, .label = "readback"});
	ROJO_ASSERT(readback.has_value());
	auto fence = device.createFence(0, "done");
	ROJO_ASSERT(fence.has_value());

	{
		ImGuiSession session;
		ImGuiIO     &io            = ImGui::GetIO();
		io.DisplaySize             = ImVec2(float(kWidth / 2), float(kHeight / 2));
		io.DisplayFramebufferScale = ImVec2(2.0f, 2.0f);
		auto initialised           = imgui::init({.device = device, .colorFormat = Format::BGRA8Unorm});
		ROJO_ASSERT(initialised.has_value());
		session.rendererReady = true;

		imgui::newFrame();
		ImGui::NewFrame();
		DrawBoxes(2.0f);
		ImGui::Render();
		DrawFrame(device, *target, *readback, *fence, 1);

#ifndef MSPLAT_ROJO_NULL
		const auto *pixels = reinterpret_cast<const uint8_t *>(device.cpuPointer(*readback));
		for (int y = 0; y < int(kHeight); ++y)
		{
			for (int x = 0; x < int(kWidth); ++x)
			{
				const uint8_t *p = pixels + y * kRowPitch + x * 4;
				ROJO_ASSERT(MatchesBoxes(x, y, Pixel{p[2], p[1], p[0], p[3]}));
			}
		}
#endif

		imgui::shutdown();
		session.rendererReady = false;
	}

	device.destroy(*fence);
	device.destroy(*readback);
	device.destroy(*target);
	return true;
}
