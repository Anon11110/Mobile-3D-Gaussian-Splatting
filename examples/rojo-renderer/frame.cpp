#include "frame.h"
#include "check.h"
#include <array>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

void RecordSplats(Device &device, CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  Texture target, Extent2D extent, const SplatSettings &settings)
{
	renderer.Prepare(device, list, scene.Inputs(), MakeSplatFrame(camera.GetViewMatrix(), camera.GetProjectionMatrix(), camera.GetPosition(), extent), settings);
	Check(renderer.Rasterize(device, list, extent), "Rasterizing the splats");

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
