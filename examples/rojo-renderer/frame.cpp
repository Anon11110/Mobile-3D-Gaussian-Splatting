#include "frame.h"
#include <array>
#include <format>
#include <string_view>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

std::string_view FormatName(Format format)
{
	switch (format)
	{
		case Format::BGRA8Unorm:
			return "BGRA8Unorm";
		case Format::RGBA8Unorm:
			return "RGBA8Unorm";
		default:
			return "another format";
	}
}

}        // namespace

std::expected<void, std::string> CheckSwapchainFormat(Format sdrSwapchainFormat)
{
	if (sdrSwapchainFormat == kColorFormat)
	{
		return {};
	}
	return std::unexpected(std::format("this device's surfaces take {} (Capabilities::sdrSwapchainFormat), but the renderer draws in {}; kColorFormat in frame.h has to be the format the device states", FormatName(sdrSwapchainFormat), FormatName(kColorFormat)));
}

void RecordSplats(Device &device, CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  Texture target, Extent2D extent, const SplatSettings &settings)
{
	SplatFrame splatFrame  = MakeSplatFrame(camera.GetViewMatrix(), camera.GetProjectionMatrix(), camera.GetPosition(), extent);
	splatFrame.shLodPixels = settings.shLodPixels;
	renderer.Prepare(device, list, scene.Inputs(list), splatFrame, settings);
	renderer.Rasterize(device, list);

	const std::array toTarget{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);

	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "splats"});
	list.setViewport({.width = static_cast<float>(extent.width), .height = static_cast<float>(extent.height)});
	list.setScissor({0, 0, extent.width, extent.height});
	renderer.Draw(device, list);
	list.endRenderPass();
}

}        // namespace msplat::rojo::renderer
