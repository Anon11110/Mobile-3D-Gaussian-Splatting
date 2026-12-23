#pragma once

#include "splat_renderer.h"
#include "splat_scene.h"
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::renderer
{

// The swapchain's format, which is also that of captured images
inline constexpr rojoRHI::Format kColorFormat = rojoRHI::Format::BGRA8Unorm;

// Records the splats over opaque black into `target`, a kColorFormat colour target of `extent` pixels whose
// contents are discarded. The camera's projection is that for `extent`. The target is left in
// Layout::ColorAttachment, so that a later pass can draw over the splats; the caller's barrier takes it from
// there, after Stage::ColorAttachment writes. Earlier frames may use the same target as a colour attachment.
// renderer.Resize for `extent` and `settings` has succeeded, before this device frame.
void RecordSplats(rojoRHI::Device &device, rojoRHI::CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  rojoRHI::Texture target, rojoRHI::Extent2D extent, const SplatSettings &settings = {});

}        // namespace msplat::rojo::renderer
