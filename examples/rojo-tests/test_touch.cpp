// Touch input: the fingers on a screen as camera movement, and Dear ImGui's panel for a touch screen.

#include "frame.h"
#include "options.h"
#include "test_support.h"
#include "touch.h"
#include "ui.h"
#include "view.h"
#include <cmath>
#include <format>
#include <imgui.h>
#include <imgui_internal.h>
#include <iostream>
#include <vector>

using namespace msplat::rojo::renderer;
namespace math = msplat::math;
using msplat::app::Camera;
using msplat::rojo::SplatSettings;
using msplat::rojo::test::TestDevice;

namespace
{

constexpr float kHeight = 1000.0f;

// The renderer's camera for a square window, 3 in front of the origin.
Camera MakeTestCamera()
{
	Options options;
	options.size = {1000, 1000};
	return MakeCamera(options);
}

TouchEvent Event(TouchAction action, std::vector<TouchPoint> down)
{
	return {action, std::move(down)};
}

bool Near(const math::vec3 &a, const math::vec3 &b, float tolerance = 1e-5f)
{
	if (math::Length(a - b) > tolerance)
	{
		std::cerr << std::format("expected ({}, {}, {}) but got ({}, {}, {})", b.x, b.y, b.z, a.x, a.y, a.z) << std::endl;
		return false;
	}
	return true;
}

// Whether two cameras are where they are and look where they look.
bool Same(const Camera &a, const Camera &b)
{
	return Near(a.GetPosition(), b.GetPosition()) && Near(a.GetFront(), b.GetFront());
}

// Whether moving the mouse turns the camera, as it does during a drag.
bool Turns(Camera &camera)
{
	camera.OnMouseMove(100.0, 100.0);
	const math::vec3 before = camera.GetFront();
	camera.OnMouseMove(150.0, 120.0);
	return camera.GetFront() != before;
}

// The pixel of a world point, in a window of `size` pixels with row 0 at the top.
math::vec2 PixelOf(const Camera &camera, const math::vec3 &point, float size)
{
	const math::vec4 clip = camera.GetViewProjectionMatrix() * math::vec4(point, 1.0f);
	return {(clip.x / clip.w * 0.5f + 0.5f) * size, (0.5f - clip.y / clip.w * 0.5f) * size};
}

// The movement of the camera along `direction`, in world units.
float Along(const Camera &camera, const math::vec3 &start, const math::vec3 &direction)
{
	return math::Dot(camera.GetPosition() - start, direction);
}

}        // namespace

// One finger drags as the drag button of the camera does.
ROJO_TEST(TouchOneFingerTurnsTheCameraAsADragDoes)
{
	Camera           camera  = MakeTestCamera();
	Camera           dragged = MakeTestCamera();
	const math::vec3 start   = camera.GetPosition();
	Touch            touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 160, 130}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 200, 120}}), false, kHeight);

	dragged.OnMouseButton(kTouchDragButton, 1, 0);
	dragged.OnMouseMove(100.0, 100.0);
	dragged.OnMouseMove(160.0, 130.0);
	dragged.OnMouseMove(200.0, 120.0);
	ROJO_ASSERT(Same(camera, dragged));
	ROJO_ASSERT(camera.GetFront() != MakeTestCamera().GetFront());
	ROJO_ASSERT(Near(camera.GetPosition(), start));

	// The finger goes up: the drag is over
	touch.Handle(camera, Event(TouchAction::Up, {}), false, kHeight);
	ROJO_ASSERT(!Turns(camera));
	return true;
}

// Fingers moving apart go forward, and together back, along the view direction and nowhere else.
ROJO_TEST(TouchPinchMovesAlongTheViewDirection)
{
	Camera camera = MakeTestCamera();
	camera.OnMouseButton(kTouchDragButton, 1, 0);
	camera.OnMouseMove(0.0, 0.0);
	camera.OnMouseMove(300.0, -200.0);
	camera.OnMouseButton(kTouchDragButton, 0, 0);        // Looking some other way
	const math::vec3 start = camera.GetPosition();
	const math::vec3 front = camera.GetFront();
	Touch            touch;

	// 200 apart, then 400: a fifth of the window's height more
	touch.Handle(camera, Event(TouchAction::Down, {{1, 400, 500}, {2, 600, 500}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 300, 500}, {2, 700, 500}}), false, kHeight);
	ROJO_ASSERT(Near(camera.GetFront(), front));
	ROJO_ASSERT(Near(camera.GetPosition(), start + front * (0.2f * kPinchPerHeight)));

	// And back together, to 100 apart
	touch.Handle(camera, Event(TouchAction::Move, {{1, 450, 500}, {2, 550, 500}}), false, kHeight);
	ROJO_ASSERT(Near(camera.GetPosition(), start + front * (-0.1f * kPinchPerHeight)));
	return true;
}

// The scene follows two fingers that move together: a point 3 away goes where the fingers do. World +y is at
// the bottom of the image, so the camera goes the way that moves it there.
ROJO_TEST(TouchTwoFingerDragMakesTheSceneFollowTheFingers)
{
	Camera           camera = MakeTestCamera();
	Touch            touch;
	const math::vec3 point(0.4f, -0.3f, 0.0f);

	touch.Handle(camera, Event(TouchAction::Down, {{1, 400, 500}, {2, 600, 500}}), false, kHeight);
	const math::vec2 before = PixelOf(camera, point, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 450, 540}, {2, 650, 540}}), false, kHeight);
	math::vec2 after = PixelOf(camera, point, kHeight);
	ROJO_ASSERT(std::abs(after.x - before.x - 50.0f) < 1.0f);
	ROJO_ASSERT(std::abs(after.y - before.y - 40.0f) < 1.0f);

	// Up and to the left
	touch.Handle(camera, Event(TouchAction::Move, {{1, 350, 440}, {2, 550, 440}}), false, kHeight);
	after = PixelOf(camera, point, kHeight);
	ROJO_ASSERT(std::abs(after.x - before.x + 50.0f) < 1.0f);
	ROJO_ASSERT(std::abs(after.y - before.y + 60.0f) < 1.0f);

	// Neither pinching nor turning
	ROJO_ASSERT(Near(camera.GetFront(), MakeTestCamera().GetFront()));
	ROJO_ASSERT(std::abs(Along(camera, {0.0f, 0.0f, 3.0f}, camera.GetFront())) < 1e-4f);
	return true;
}

// Fingers travel as a share of the window's height, so the same share moves the camera as far in a window of
// any size.
ROJO_TEST(TouchDistancesScaleWithTheWindowHeight)
{
	const math::vec3 start(0.0f, 0.0f, 3.0f);
	for (const float height : {500.0f, 1000.0f, 2000.0f})
	{
		const float scale   = height / kHeight;
		Camera      pinched = MakeTestCamera();
		Camera      panned  = MakeTestCamera();
		Touch       first, second;

		first.Handle(pinched, Event(TouchAction::Down, {{1, 400 * scale, 500 * scale}, {2, 600 * scale, 500 * scale}}), false, height);
		first.Handle(pinched, Event(TouchAction::Move, {{1, 300 * scale, 500 * scale}, {2, 700 * scale, 500 * scale}}), false, height);
		ROJO_ASSERT(std::abs(Along(pinched, start, pinched.GetFront()) - 0.2f * kPinchPerHeight) < 1e-4f);

		second.Handle(panned, Event(TouchAction::Down, {{1, 400 * scale, 500 * scale}, {2, 600 * scale, 500 * scale}}), false, height);
		second.Handle(panned, Event(TouchAction::Move, {{1, 500 * scale, 500 * scale}, {2, 700 * scale, 500 * scale}}), false, height);
		// The fingers went right by a tenth of the height, so the camera goes left by that much
		ROJO_ASSERT(std::abs(Along(panned, start, panned.GetRight()) + 0.1f * kPanPerHeight) < 1e-4f);
	}
	return true;
}

// A second finger, or the loss of one, takes the camera from one gesture to another without a jump, and the
// gesture that goes on starts from where the fingers are.
ROJO_TEST(TouchChangingTheNumberOfFingersNeverJumpsTheCamera)
{
	Camera camera = MakeTestCamera();
	Touch  touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 130, 120}}), false, kHeight);
	Camera before = camera;

	// A second finger far away: nothing moves, not even with the same fingers reported again
	touch.Handle(camera, Event(TouchAction::Down, {{1, 130, 120}, {2, 800, 700}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));
	touch.Handle(camera, Event(TouchAction::Move, {{1, 130, 120}, {2, 800, 700}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));

	// The first finger goes up: the second goes on turning the camera from where it is
	touch.Handle(camera, Event(TouchAction::Up, {{2, 800, 700}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));
	touch.Handle(camera, Event(TouchAction::Move, {{2, 810, 700}}), false, kHeight);
	Camera dragged = before;
	dragged.OnMouseButton(kTouchDragButton, 1, 0);
	dragged.OnMouseMove(800.0, 700.0);
	dragged.OnMouseMove(810.0, 700.0);
	ROJO_ASSERT(Same(camera, dragged));
	ROJO_ASSERT(camera.GetFront() != before.GetFront());

	// A finger back on the screen after the pinch's fingers went: the same
	before = camera;
	touch.Handle(camera, Event(TouchAction::Down, {{2, 810, 700}, {3, 200, 300}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{2, 840, 700}, {3, 230, 300}}), false, kHeight);
	const math::vec3 moved = camera.GetPosition();
	touch.Handle(camera, Event(TouchAction::Up, {{3, 230, 300}}), false, kHeight);
	ROJO_ASSERT(Near(camera.GetPosition(), moved));
	ROJO_ASSERT(Near(camera.GetFront(), before.GetFront()));
	return true;
}

// Only the first two fingers move the camera: a third neither moves it nor jumps it, and takes the place of one
// that goes up without a jump.
ROJO_TEST(TouchUsesTheFirstTwoFingers)
{
	Camera camera = MakeTestCamera();
	Touch  touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 400, 500}, {2, 600, 500}}), false, kHeight);
	const Camera before = camera;
	touch.Handle(camera, Event(TouchAction::Down, {{1, 400, 500}, {2, 600, 500}, {3, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 400, 500}, {2, 600, 500}, {3, 900, 900}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));

	// The first goes up, and the third takes its place, far from where the first was
	touch.Handle(camera, Event(TouchAction::Up, {{2, 600, 500}, {3, 900, 900}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));
	touch.Handle(camera, Event(TouchAction::Move, {{2, 600, 500}, {3, 900, 900}}), false, kHeight);
	ROJO_ASSERT(Same(camera, before));
	// And those two move it
	touch.Handle(camera, Event(TouchAction::Move, {{2, 600, 500}, {3, 1000, 900}}), false, kHeight);
	ROJO_ASSERT(camera.GetPosition() != before.GetPosition());
	return true;
}

// Cancel ends the drag, the pinch and what owns the gesture, even if the fingers are still reported.
ROJO_TEST(TouchCancelEndsEverything)
{
	Camera camera = MakeTestCamera();
	Touch  touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Cancel, {}), false, kHeight);
	ROJO_ASSERT(!Turns(camera));

	// The finger that was cancelled is still down: its next event begins a gesture, and moves nothing yet
	camera = MakeTestCamera();
	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Cancel, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 900, 900}}), false, kHeight);
	ROJO_ASSERT(Same(camera, MakeTestCamera()));
	touch.Handle(camera, Event(TouchAction::Move, {{1, 910, 900}}), false, kHeight);
	ROJO_ASSERT(camera.GetFront() != MakeTestCamera().GetFront());
	touch.Handle(camera, Event(TouchAction::Cancel, {}), false, kHeight);

	// A pinch is over too
	camera = MakeTestCamera();
	touch.Handle(camera, Event(TouchAction::Down, {{1, 400, 500}, {2, 600, 500}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Cancel, {{1, 400, 500}, {2, 600, 500}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 300, 500}, {2, 700, 500}}), false, kHeight);
	ROJO_ASSERT(Same(camera, MakeTestCamera()));

	// A gesture of the panel's is over: the next one is judged again
	touch.Handle(camera, Event(TouchAction::Cancel, {}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), true, kHeight);
	touch.Handle(camera, Event(TouchAction::Cancel, {}), true, kHeight);
	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 200, 100}}), false, kHeight);
	ROJO_ASSERT(camera.GetFront() != MakeTestCamera().GetFront());
	return true;
}

// A gesture that begins on the panel is the panel's until every finger is up, however many fingers join it and
// whatever Dear ImGui says later.
ROJO_TEST(TouchAGestureOnThePanelStaysThePanels)
{
	Camera camera = MakeTestCamera();
	Touch  touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), true, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 300, 300}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Down, {{1, 300, 300}, {2, 600, 600}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 350, 350}, {2, 700, 650}}), false, kHeight);
	// The panel's finger goes up, and the other stays: still the panel's
	touch.Handle(camera, Event(TouchAction::Up, {{2, 700, 650}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{2, 800, 650}}), false, kHeight);
	ROJO_ASSERT(Same(camera, MakeTestCamera()));
	ROJO_ASSERT(!Turns(camera));

	touch.Handle(camera, Event(TouchAction::Up, {}), false, kHeight);

	// Now a gesture outside the panel is the camera's
	touch.Handle(camera, Event(TouchAction::Down, {{1, 100, 100}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 160, 100}}), false, kHeight);
	ROJO_ASSERT(camera.GetFront() != MakeTestCamera().GetFront());
	return true;
}

// A gesture that begins outside the panel is the camera's until every finger is up, over the panel or not.
ROJO_TEST(TouchAGestureOutsideThePanelStaysTheCameras)
{
	Camera camera = MakeTestCamera();
	Touch  touch;

	touch.Handle(camera, Event(TouchAction::Down, {{1, 500, 500}}), false, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 560, 500}}), true, kHeight);        // Over the panel now
	const math::vec3 turned = camera.GetFront();
	ROJO_ASSERT(turned != MakeTestCamera().GetFront());

	// A second finger on the panel pinches
	touch.Handle(camera, Event(TouchAction::Down, {{1, 560, 500}, {2, 50, 50}}), true, kHeight);
	touch.Handle(camera, Event(TouchAction::Move, {{1, 560, 500}, {2, 50, 0}}), true, kHeight);
	ROJO_ASSERT(Near(camera.GetFront(), turned));
	ROJO_ASSERT(camera.GetPosition() != math::vec3(0.0f, 0.0f, 3.0f));
	return true;
}

// Dear ImGui takes a touch as a hover first: a press that comes with the position is processed a frame later
// (#2702). What it says about the mouse is right after the first NewFrame the touch reaches, if no earlier touch is
// still being handled.
ROJO_TEST(TouchImGuiKnowsAFirstTouchAfterTheFirstFrame)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Ui            ui(test.device, nullptr, {}, true, 1.0f);
	SplatSettings settings;
	// The panel has to exist to be hovered
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ImGuiIO &io = ImGui::GetIO();

	for (const bool onPanel : {true, false, true})
	{
		// As ImGui's Android backend gives a finger that goes down
		io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
		io.AddMousePosEvent(onPanel ? 100.0f : 500.0f, onPanel ? 18.0f : 300.0f);
		io.AddMouseButtonEvent(0, true);
		ROJO_ASSERT(!ui.WantsMouse());        // Before the frame it is as of the one before
		ui.NewFrame(Camera{}, {640, 500}, true, settings);
		ROJO_ASSERT_EQ(onPanel, ui.WantsMouse());
		ROJO_ASSERT(!io.MouseDown[0]);        // The press is the next frame's

		// The finger goes up
		io.AddMouseButtonEvent(0, false);
		io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
		for (int frame = 0; frame < 4; ++frame)
		{
			ui.NewFrame(Camera{}, {640, 500}, true, settings);
		}
		ROJO_ASSERT(!ui.WantsMouse());
	}
	return true;
}

// The density that Android reports, in dots per inch, as the factor for sizes: 240 and less are 1.
ROJO_TEST(TouchDensityScaleIsTheDensityOver240ButAtLeastOne)
{
	ROJO_ASSERT_EQ(1.0f, DensityScale(240));
	ROJO_ASSERT_EQ(2.0f, DensityScale(480));
	ROJO_ASSERT_EQ(1.75f, DensityScale(420));
	ROJO_ASSERT_EQ(1.0f, DensityScale(160));
	ROJO_ASSERT_EQ(1.0f, DensityScale(120));
	// ACONFIGURATION_DENSITY_DEFAULT, _ANY and _NONE
	ROJO_ASSERT_EQ(1.0f, DensityScale(0));
	ROJO_ASSERT_EQ(1.0f, DensityScale(0xfffe));
	ROJO_ASSERT_EQ(1.0f, DensityScale(0xffff));
	return true;
}

namespace
{

ImGuiWindow *Panel()
{
	return ImGui::FindWindowByName("3DGS Renderer Controls");
}

}        // namespace

// With nothing to bring a closed panel back, it starts collapsed and has no close button; the title bar's arrow
// opens it. Elsewhere it starts open, with one.
ROJO_TEST(TouchPanelStartsCollapsedWithoutACloseButton)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	{
		Ui ui(test.device, nullptr, {}, true);
		ui.NewFrame(Camera{}, {640, 500}, true, settings);
		ui.NewFrame(Camera{}, {640, 500}, true, settings);
		ROJO_ASSERT(Panel() != nullptr && !Panel()->Collapsed && Panel()->HasCloseButton);
	}

	Ui ui(test.device, nullptr, {}, true, 1.0f);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(Panel() != nullptr);
	ROJO_ASSERT(Panel()->Collapsed && !Panel()->HasCloseButton);

	// A tap on the arrow, a frame for each event as the panel gets them
	ImGuiIO &io = ImGui::GetIO();
	io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
	io.AddMousePosEvent(20.0f, 19.0f);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	io.AddMouseButtonEvent(0, true);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	io.AddMouseButtonEvent(0, false);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(!Panel()->Collapsed);
	return true;
}

// Fonts and sizes grow by the density with Dear ImGui's own means, and the panel's size too, as far as the
// window allows.
ROJO_TEST(TouchPanelScalesWithTheScreensDensity)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;

	ImGuiStyle normal;
	float      title = 0.0f;        // The title bar is a line of text and its padding high
	ImVec2     plainSize;
	{
		Ui plain(test.device, nullptr, {}, true);
		normal = ImGui::GetStyle();
		plain.NewFrame(Camera{}, {1200, 900}, true, settings);
		title     = Panel()->TitleBarHeight;
		plainSize = Panel()->SizeFull;
	}
	// Not made for a touch screen: neither scaled nor clamped to the window
	ROJO_ASSERT_EQ(1.0f, normal.FontScaleDpi);
	ROJO_ASSERT_EQ(400.0f, plainSize.x);

	{
		Ui ui(test.device, nullptr, {}, true, 2.0f);
		ROJO_ASSERT_EQ(2.0f, ImGui::GetStyle().FontScaleDpi);
		ROJO_ASSERT_EQ(normal.FramePadding.x * 2.0f, ImGui::GetStyle().FramePadding.x);
		ROJO_ASSERT_EQ(normal.ItemSpacing.y * 2.0f, ImGui::GetStyle().ItemSpacing.y);
		ROJO_ASSERT_EQ(normal.ScrollbarSize * 2.0f, ImGui::GetStyle().ScrollbarSize);
		ui.NewFrame(Camera{}, {1200, 900}, true, settings);
		ROJO_ASSERT_EQ(title * 2.0f, Panel()->TitleBarHeight);
		ROJO_ASSERT_EQ(800.0f, Panel()->SizeFull.x);        // Twice 400
		ROJO_ASSERT(Panel()->SizeFull.y > plainSize.y);
	}
	{
		// A window that is narrow for the panel at that scale: the panel is clamped to it
		Ui ui(test.device, nullptr, {}, true, 2.0f);
		ui.NewFrame(Camera{}, {500, 300}, true, settings);
		ui.NewFrame(Camera{}, {500, 300}, true, settings);
		ROJO_ASSERT(Panel()->SizeFull.x <= 500.0f);
		ROJO_ASSERT(Panel()->SizeFull.y <= 300.0f);
		ROJO_ASSERT(Panel()->Pos.x >= 0.0f && Panel()->Pos.x + Panel()->SizeFull.x <= 500.0f);
		ROJO_ASSERT(Panel()->Pos.y >= 0.0f && Panel()->Pos.y + Panel()->SizeFull.y <= 300.0f);
	}
	return true;
}

// Dear ImGui asserts on a frame of no time. A touch screen has no backend to measure it, so the frame's seconds
// are given, and a 0 from a clock just restarted counts as a sixtieth of a second.
ROJO_TEST(TouchPanelFrameTimeIsAboveZero)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	Ui            ui(test.device, nullptr, {}, true, 1.0f);

	ui.SetFrameSeconds(0.0);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(std::abs(ImGui::GetIO().DeltaTime - 1.0f / 60.0f) < 1e-6f);
	ui.SetFrameSeconds(0.02);
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(std::abs(ImGui::GetIO().DeltaTime - 0.02f) < 1e-6f);
	return true;
}

namespace
{

// A touch screen as the Android window drives it: Dear ImGui gets each event as its Android backend gives it, and
// after the panel's frame the camera gets it, with whether the panel is where the first finger is.
struct Screen
{
	Ui                     &ui;
	Camera                  camera = MakeTestCamera();
	Touch                   touch;
	std::vector<TouchEvent> pending;
	SplatSettings           settings;

	void Finger(TouchAction action, float x, float y)
	{
		ImGuiIO &io = ImGui::GetIO();
		io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
		io.AddMousePosEvent(x, y);
		if (action == TouchAction::Down)
		{
			io.AddMouseButtonEvent(0, true);
			pending.push_back(Event(action, {{1, x, y}}));
		}
		else if (action == TouchAction::Up)
		{
			io.AddMouseButtonEvent(0, false);
			io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
			pending.push_back(Event(action, {}));
		}
		else
		{
			pending.push_back(Event(action, {{1, x, y}}));
		}
	}

	void Frame()
	{
		ui.NewFrame(camera, {640, 500}, true, settings);
		for (const TouchEvent &event : pending)
		{
			const bool onPanel = !event.down.empty() && ui.Covers(event.down.front().x, event.down.front().y);
			touch.Handle(camera, event, onPanel, 500.0f);
		}
		pending.clear();
	}
};

// Whether a tap at `tap`, and at once a drag from `from`, turns the camera. With `oneFrame` all their events arrive
// within one frame, else each in a frame of its own.
bool TapThenDragTurns(TestDevice &test, math::vec2 tap, math::vec2 from, bool oneFrame)
{
	Ui     ui(test.device, nullptr, {}, true, 1.0f);
	Screen screen{.ui = ui};
	screen.Frame();
	screen.Frame();
	const auto finger = [&](TouchAction action, float x, float y) {
		screen.Finger(action, x, y);
		if (!oneFrame)
		{
			screen.Frame();
		}
	};
	finger(TouchAction::Down, tap.x, tap.y);
	finger(TouchAction::Up, tap.x, tap.y);
	finger(TouchAction::Down, from.x, from.y);
	finger(TouchAction::Move, from.x + 30.0f, from.y);
	finger(TouchAction::Move, from.x + 60.0f, from.y);
	finger(TouchAction::Up, from.x + 60.0f, from.y);
	screen.Frame();
	return screen.camera.GetFront() != MakeTestCamera().GetFront();
}

constexpr math::vec2 kOnPanel{100.0f, 18.0f};        // The collapsed panel's title bar
constexpr math::vec2 kOnScene{500.0f, 300.0f};

}        // namespace

// Dear ImGui handles its input over several frames, so that what it says about the mouse can be of an earlier
// touch. A gesture is judged by where its own finger is.
ROJO_TEST(TouchAGestureIsJudgedByItsOwnPosition)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const bool oneFrame : {false, true})
	{
		ROJO_ASSERT(TapThenDragTurns(test, kOnPanel, kOnScene, oneFrame));
		ROJO_ASSERT(!TapThenDragTurns(test, kOnScene, kOnPanel, oneFrame));
	}
	return true;
}

// The panel is where its window is, and everywhere while a popup such as a list is open.
ROJO_TEST(TouchPanelCoversItsWindowAndEverythingUnderAPopup)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	Ui            ui(test.device, nullptr, {}, true, 1.0f);
	// From the first frame that shows it to the first that does not
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(ui.Covers(kOnPanel.x, kOnPanel.y));
	ROJO_ASSERT(!ui.Covers(kOnScene.x, kOnScene.y));
	ui.Toggle();
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(!ui.Covers(kOnPanel.x, kOnPanel.y));
	ui.Toggle();
	ui.NewFrame(Camera{}, {640, 500}, true, settings);
	ROJO_ASSERT(ui.Covers(kOnPanel.x, kOnPanel.y));

	ImGui::NewFrame();
	ImGui::Begin("Popup test");
	ImGui::OpenPopup("list");
	if (ImGui::BeginPopup("list"))
	{
		ImGui::EndPopup();
	}
	ImGui::End();
	ImGui::Render();
	ROJO_ASSERT(ui.Covers(kOnScene.x, kOnScene.y));
	return true;
}

// The system may take a gesture away, or the window, with the finger still down. The press ends then, and presses
// nothing, whether Dear ImGui has handled it yet or not.
ROJO_TEST(TouchReleaseEndsThePanelsPressWithoutAClick)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	for (const int framesBefore : {0, 3})
	{
		Ui         ui(test.device, nullptr, {}, true, 1.0f);
		const auto frames = [&](int count) {
			for (int i = 0; i < count; ++i)
			{
				ui.NewFrame(Camera{}, {640, 500}, true, settings);
			}
		};
		frames(2);
		ImGuiIO &io = ImGui::GetIO();

		// On the arrow that opens the panel
		io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
		io.AddMousePosEvent(20.0f, 19.0f);
		io.AddMouseButtonEvent(0, true);
		frames(framesBefore);
		ROJO_ASSERT_EQ(framesBefore > 0, io.MouseDown[0]);

		ui.ReleaseTouch();
		frames(5);
		ROJO_ASSERT(!io.MouseDown[0]);
		ROJO_ASSERT_EQ(ImGuiID(0), ImGui::GetActiveID());
		ROJO_ASSERT(!ui.WantsMouse());        // Nor does the finger hover over the panel
		ROJO_ASSERT(Panel()->Collapsed);
	}
	return true;
}

// A rotation leaves the panel where the old size had it, so it is placed and sized again for the new one. It stays
// open or collapsed, as the user has it.
ROJO_TEST(TouchPanelFitsTheDisplayAfterItsSizeChanges)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	SplatSettings settings;
	for (const bool collapsed : {false, true})
	{
		Ui ui(test.device, nullptr, {}, true, 2.0f);
		ui.NewFrame(Camera{}, {900, 1200}, true, settings);
		ImGui::SetWindowCollapsed("3DGS Renderer Controls", collapsed);
		// Where the user moved it is below the new size
		ImGui::SetWindowPos("3DGS Renderer Controls", ImVec2(20.0f, 700.0f));
		ui.NewFrame(Camera{}, {900, 1200}, true, settings);
		ui.NewFrame(Camera{}, {1200, 500}, true, settings);
		ui.NewFrame(Camera{}, {1200, 500}, true, settings);
		ROJO_ASSERT_EQ(collapsed, Panel()->Collapsed);
		ROJO_ASSERT(Panel()->Pos.x >= 0.0f && Panel()->Pos.x + Panel()->SizeFull.x <= 1200.0f);
		ROJO_ASSERT(Panel()->Pos.y >= 0.0f && Panel()->Pos.y + Panel()->SizeFull.y <= 500.0f);
	}
	return true;
}
