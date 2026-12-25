#include "view.h"
#include "orbit.h"

#include <algorithm>

namespace msplat::rojo::renderer
{

namespace
{

// GLFW_RELEASE, the action that the camera and the callbacks number the same way
constexpr int kActionRelease = 0;

}        // namespace

app::Camera MakeCamera(const Options &options)
{
	app::Camera camera;
	camera.SetPosition(options.cameraPosition);
	camera.SetTarget(options.cameraTarget);
	camera.SetMovementSpeed(5.0f);
	camera.SetMouseSensitivity(0.1f);
	SetAspect(camera, options.size);
	return camera;
}

void SetAspect(app::Camera &camera, rojoRHI::Extent2D extent)
{
	camera.SetPerspectiveProjection(45.0f, static_cast<float>(extent.width) / static_cast<float>(extent.height), 0.1f, 1000.0f);
}

float TimeStep(double now, double last)
{
	return std::min(static_cast<float>(now - last), kMaxTimeStep);
}

void ForwardMouseButton(app::Camera &camera, int button, int action, int mods, bool uiWantsMouse)
{
	if (action == kActionRelease || !uiWantsMouse)
	{
		camera.OnMouseButton(button, action, mods);
	}
}

void PlaceOrbitCamera(app::Camera &camera, const Options &options, uint32_t frame)
{
	camera.SetPosition(OrbitPosition(options.cameraPosition, options.cameraTarget, frame));
	camera.SetTarget(options.cameraTarget);
}

}        // namespace msplat::rojo::renderer
