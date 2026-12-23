#include "orbit.h"

namespace msplat::rojo::renderer
{

math::vec3 OrbitPosition(const math::vec3 &start, const math::vec3 &target, uint32_t frame)
{
	// Whole turns are dropped before going to float, so that long runs do not lose precision
	const float      angle  = math::Radians(360.0f / kOrbitFramesPerTurn * static_cast<float>(frame % kOrbitFramesPerTurn));
	const math::vec3 offset = start - target;
	const float      cosine = math::Cos(angle);
	const float      sine   = math::Sin(angle);
	return target + math::vec3(offset.x * cosine + offset.z * sine, offset.y, offset.z * cosine - offset.x * sine);
}

}        // namespace msplat::rojo::renderer
