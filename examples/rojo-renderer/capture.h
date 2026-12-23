#pragma once

#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "ui.h"
#include <rojoRHI/RHI.h>

namespace msplat::rojo::renderer
{

// Renders the frames of --capture offscreen at options.size and writes the last one to options.capture, with
// the panel if options.ui, with its section about `models` if there are any. Returns the error of
// SplatRenderer::Resize, with no device frame open and nothing written, so that the caller can destroy what it
// made. Throws on other failures.
rojoRHI::Result<void> RunCapture(rojoRHI::Device &device, SplatRenderer &renderer, const SplatScene &scene, const Options &options, const UiInfo &info,
                                 SceneModels *models = nullptr);

}        // namespace msplat::rojo::renderer
