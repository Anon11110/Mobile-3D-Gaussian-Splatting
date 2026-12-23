#pragma once

#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "ui.h"
#include <rojoRHI/RHI.h>

namespace msplat::rojo::renderer
{

// Renders the frames of --capture offscreen at options.size and writes the last one to options.capture, with
// the panel if options.ui. Throws on failure.
void RunCapture(rojoRHI::Device &device, SplatRenderer &renderer, const SplatScene &scene, const Options &options, const UiInfo &info);

}        // namespace msplat::rojo::renderer
