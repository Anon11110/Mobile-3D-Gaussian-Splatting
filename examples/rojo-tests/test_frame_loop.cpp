// What the window loops share: the swapchain's format, the clock, and a frame's steps.

#include "frame.h"
#include "frame_loop.h"
#include "models.h"
#include "options.h"
#include "orbit.h"
#include "test_support.h"
#include "ui.h"
#include "view.h"
#include <cmath>
#include <imgui.h>
#include <iostream>

using namespace rojoRHI;
using namespace msplat::rojo::renderer;
using msplat::app::Camera;
using msplat::rojo::test::TestDevice;

namespace
{

constexpr Extent2D kExtent{320, 240};

// What a FrameLoop works on, and the panel of a touch screen, which takes the frame's time from it.
struct Loop
{
	TestDevice                 test;
	Options                    options;
	Camera                     camera;
	std::optional<SceneModels> models;
	std::optional<Ui>          ui;
	std::optional<FrameLoop>   frames;

	explicit Loop(uint32_t frameCount = 0, bool orbit = false) :
	    test(2)
	{
		options.frames = frameCount;
		options.orbit  = orbit;
		options.size   = kExtent;
		camera         = MakeCamera(options);
		if (!test.valid)
		{
			return;
		}
		models.emplace(SceneModels::Create(test.device, {}).value());
		ui.emplace(test.device, nullptr, UiInfo{}, true, 1.0f);
		frames.emplace(test.device, *models, options, *ui, camera);
	}
	Loop(const Loop &)            = delete;
	Loop &operator=(const Loop &) = delete;
	~Loop()
	{
		frames.reset();
		ui.reset();
		if (models)
		{
			models->Destroy(test.device);
		}
	}
};

}        // namespace

// The swapchain takes the format that the device states for the platform, and says so when it does not.
ROJO_TEST(FrameLoopColorFormatIsWhatTheDeviceStatesForSwapchains)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	ROJO_ASSERT(test.device.capabilities().sdrSwapchainFormat == kColorFormat);
	ROJO_ASSERT(CheckSwapchainFormat(test.device.capabilities().sdrSwapchainFormat).has_value());
	ROJO_ASSERT(kColorFormat == (kAndroid ? Format::RGBA8Unorm : Format::BGRA8Unorm));
	return true;
}

ROJO_TEST(FrameLoopRefusesASwapchainFormatThatIsNotTheDevices)
{
	const Format other   = kColorFormat == Format::RGBA8Unorm ? Format::BGRA8Unorm : Format::RGBA8Unorm;
	const auto   refused = CheckSwapchainFormat(other);
	ROJO_ASSERT(!refused.has_value());
	// It names the capability, and both formats
	ROJO_ASSERT(refused.error().find("sdrSwapchainFormat") != std::string::npos);
	ROJO_ASSERT(refused.error().find("RGBA8Unorm") != std::string::npos);
	ROJO_ASSERT(refused.error().find("BGRA8Unorm") != std::string::npos);
	ROJO_ASSERT(!CheckSwapchainFormat(Format::RGBA16Float).has_value());
	return true;
}

// The time step is fixed when the number of frames is, and else the time since the last frame, at most
// kMaxTimeStep, counted from the last restart.
ROJO_TEST(FrameLoopTimeStepIsFixedForASetNumberOfFrames)
{
	Loop loop(5);
	ROJO_ASSERT(loop.test.valid);
	loop.frames->Restart(10.0);
	ROJO_ASSERT_EQ(1.0f / 60.0f, loop.frames->TimeStep(10.5));
	ROJO_ASSERT_EQ(1.0f / 60.0f, loop.frames->TimeStep(10.001));
	return true;
}

ROJO_TEST(FrameLoopTimeStepStartsAtTheRestartAndIsCapped)
{
	Loop loop;
	ROJO_ASSERT(loop.test.valid);
	loop.frames->Restart(10.0);
	ROJO_ASSERT(std::abs(loop.frames->TimeStep(10.016) - 0.016f) < 1e-6f);
	ROJO_ASSERT_EQ(kMaxTimeStep, loop.frames->TimeStep(70.0));

	// After a stretch with no frames, the next one's step is not the stretch
	loop.frames->Restart(500.0);
	ROJO_ASSERT(std::abs(loop.frames->TimeStep(500.01) - 0.01f) < 1e-6f);
	loop.frames->Begin(kExtent, 500.01);
	ROJO_ASSERT(std::abs(loop.frames->TimeStep(500.03) - 0.02f) < 1e-6f);
	return true;
}

// The panel gets the time since the last frame, and after a restart not the time the restart skipped: a frame of no
// time counts as a sixtieth of a second.
ROJO_TEST(FrameLoopGivesThePanelTheFramesTime)
{
	Loop loop;
	ROJO_ASSERT(loop.test.valid);
	loop.frames->Restart(500.0);
	loop.frames->Begin(kExtent, 500.0);
	ROJO_ASSERT(std::abs(ImGui::GetIO().DeltaTime - 1.0f / 60.0f) < 1e-6f);
	loop.frames->Begin(kExtent, 500.025);
	ROJO_ASSERT(std::abs(ImGui::GetIO().DeltaTime - 0.025f) < 1e-6f);
	// After a pause too, when the last frame's time is still there
	loop.frames->Restart(900.0);
	loop.frames->Begin(kExtent, 900.0);
	ROJO_ASSERT(std::abs(ImGui::GetIO().DeltaTime - 1.0f / 60.0f) < 1e-6f);
	return true;
}

ROJO_TEST(FrameLoopOrbitPlacesTheCameraByTheFramesPresented)
{
	Loop loop(0, true);
	ROJO_ASSERT(loop.test.valid);
	const msplat::math::vec3 start = loop.options.cameraPosition;
	loop.camera.SetPosition(start + msplat::math::vec3(1.0f, 2.0f, 3.0f));
	loop.frames->Begin(kExtent, 1.0);
	ROJO_ASSERT(loop.camera.GetPosition() == OrbitPosition(start, loop.options.cameraTarget, 0));
	return true;
}

#ifdef MSPLAT_ROJO_NULL

// A swapchain on the null device takes any surface, so this is where a frame can run without a window.
ROJO_TEST(FrameLoopPresentsTheFramesAsked)
{
	Loop loop(3);
	ROJO_ASSERT(loop.test.valid);
	int       surface   = 0;
	Swapchain swapchain = CreateSwapchain(loop.test.device, &surface).value();
	double    now       = 0.0;
	loop.frames->Restart(now);
	while (!loop.frames->Finished())
	{
		ROJO_ASSERT(loop.frames->Presented() < 3);
		loop.frames->Begin(kExtent, now += 0.016);
		ROJO_ASSERT(loop.frames->Draw(swapchain, kExtent));
	}
	ROJO_ASSERT_EQ(uint32_t(3), loop.frames->Presented());
	ROJO_ASSERT(loop.frames->Resized().has_value());
	loop.frames->Report(kExtent);
	loop.test.device.destroy(swapchain);
	return true;
}

ROJO_TEST(FrameLoopOrbitMovesTheCameraFrameByFrame)
{
	Loop loop(4, true);
	ROJO_ASSERT(loop.test.valid);
	int       surface   = 0;
	Swapchain swapchain = CreateSwapchain(loop.test.device, &surface).value();
	double    now       = 0.0;
	for (uint32_t frame = 0; !loop.frames->Finished(); ++frame)
	{
		loop.frames->Begin(kExtent, now += 0.016);
		ROJO_ASSERT(loop.camera.GetPosition() == OrbitPosition(loop.options.cameraPosition, loop.options.cameraTarget, frame));
		ROJO_ASSERT(loop.frames->Draw(swapchain, kExtent));
	}
	ROJO_ASSERT_EQ(uint32_t(4), loop.frames->Presented());
	loop.test.device.destroy(swapchain);
	return true;
}

ROJO_TEST(FrameLoopCreateSwapchainSucceedsOnTheNullDevice)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	int       surface   = 0;
	Swapchain swapchain = CreateSwapchain(test.device, &surface).value();
	test.device.destroy(swapchain);
	return true;
}

#endif
