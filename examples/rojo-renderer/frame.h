#pragma once

#include "depth_occluder.h"
#include "platform.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include <expected>
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>
#include <string>

namespace msplat::rojo::renderer
{

class Ui;

// The swapchain's format, which is also that of captured images: BGRA8Unorm, but RGBA8Unorm on Android, whose
// surfaces need not offer BGRA8Unorm. It is what Capabilities::sdrSwapchainFormat states for the platform.
inline constexpr rojoRHI::Format kColorFormat = kAndroid ? rojoRHI::Format::RGBA8Unorm : rojoRHI::Format::BGRA8Unorm;

// Whether `sdrSwapchainFormat`, which the device's Capabilities state for the platform, is kColorFormat, which
// swapchains are made with. If not, the error says so, naming both.
std::expected<void, std::string> CheckSwapchainFormat(rojoRHI::Format sdrSwapchainFormat);

// Composite pipeline matching Format::D32Float so DepthOccluder::RecordOpaqueShade and ComputeRaster's
// premultiplied composite share one single unified swapchain render pass on tile-based GPUs.
class DepthComposite
{
  public:
	static rojoRHI::Result<DepthComposite> Create(rojoRHI::Device &device, rojoRHI::Format colorFormat);
	void                                   Destroy(rojoRHI::Device &device);
	void                                   Draw(rojoRHI::Device &device, rojoRHI::CommandList &list, const ComputeRaster &compute);

  private:
	rojoRHI::Pipeline m_pipeline;
};

// Records the splats (and optionally DepthOccluder + Ui) over opaque black into `target`, a kColorFormat colour
// target of `extent` pixels whose contents are discarded. The camera's projection is that for `extent`.
// When `ui` is non-null and its pipeline matches the swapchain pass (no depth, single color attachment),
// Ui::Prepare runs before beginRenderPass and Ui::RenderInPass runs inside the same pass (saving one full
// swapchain Load+Store roundtrip).
// When `settings.technique == TransmittanceCulling && settings.tbdrSinglePass && renderer.CanDrawTbdrSinglePass()`
// (and no occluder), all chunks, saturation marking, and final composite run in one TBDR RenderPass with
// Transient + AttachmentRead attachments and StoreOp::DontCare.
// The target is left in Layout::ColorAttachment after Stage::ColorAttachment writes.
void RecordSplats(rojoRHI::Device &device, rojoRHI::CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  rojoRHI::Texture target, rojoRHI::Extent2D extent, const SplatSettings &settings = {}, Ui *ui = nullptr,
                  DepthOccluder *occluder = nullptr, DepthComposite *depthComposite = nullptr, float timeSeconds = 0.0f);

}        // namespace msplat::rojo::renderer
