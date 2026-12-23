#pragma once

#include <cstdint>
#include <msplat/core/math/math.h>

namespace msplat::rojo::renderer
{

// One degree per frame
inline constexpr uint32_t kOrbitFramesPerTurn = 360;

// Where the camera of --orbit is in frame `frame`, counted from 0: `start` turned about the vertical axis
// through `target`. A positive turn takes +z towards +x.
math::vec3 OrbitPosition(const math::vec3 &start, const math::vec3 &target, uint32_t frame);

}        // namespace msplat::rojo::renderer
