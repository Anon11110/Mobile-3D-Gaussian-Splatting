#pragma once

#include "options.h"
#include <cstdint>
#include <msplat/app/camera.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::renderer
{

// The camera of the command line, with the settings of the current renderer, for a target of options.size.
app::Camera MakeCamera(const Options &options);

// The current renderer's projection for a target of `extent` pixels, neither side 0.
void SetAspect(app::Camera &camera, rojoRHI::Extent2D extent);

// The longest step Camera::Update moves by, so that a held key does not throw the camera after a stall.
inline constexpr float kMaxTimeStep = 0.1f;

// The camera's time step for a frame at `now` seconds, the one before being at `last`.
float TimeStep(double now, double last);

// Passes a mouse button event to the camera. A press belongs to the panel when it wants the mouse; a release
// always reaches the camera, so that a drag cannot get stuck.
void ForwardMouseButton(app::Camera &camera, int button, int action, int mods, bool uiWantsMouse);

// Moves the camera to where --orbit has it in frame `frame`, looking at the target.
void PlaceOrbitCamera(app::Camera &camera, const Options &options, uint32_t frame);

}        // namespace msplat::rojo::renderer
