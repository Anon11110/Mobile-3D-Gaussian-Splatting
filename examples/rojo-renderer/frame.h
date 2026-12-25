#pragma once

#include "platform.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include <expected>
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>
#include <string>

namespace msplat::rojo::renderer
{

// The swapchain's format, which is also that of captured images: BGRA8Unorm, but RGBA8Unorm on Android, whose
// surfaces need not offer BGRA8Unorm. It is what Capabilities::sdrSwapchainFormat states for the platform.
inline constexpr rojoRHI::Format kColorFormat = kAndroid ? rojoRHI::Format::RGBA8Unorm : rojoRHI::Format::BGRA8Unorm;

// Whether `sdrSwapchainFormat`, which the device's Capabilities state for the platform, is kColorFormat, which
// swapchains are made with. If not, the error says so, naming both.
std::expected<void, std::string> CheckSwapchainFormat(rojoRHI::Format sdrSwapchainFormat);

// Records the splats over opaque black into `target`, a kColorFormat colour target of `extent` pixels whose
// contents are discarded. The camera's projection is that for `extent`. The target is left in
// Layout::ColorAttachment, so that a later pass can draw over the splats; the caller's barrier takes it from
// there, after Stage::ColorAttachment writes. Earlier frames may use the same target as a colour attachment.
// renderer.Resize for `extent` and `settings` has succeeded, before this device frame.
void RecordSplats(rojoRHI::Device &device, rojoRHI::CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  rojoRHI::Texture target, rojoRHI::Extent2D extent, const SplatSettings &settings = {});

}        // namespace msplat::rojo::renderer
