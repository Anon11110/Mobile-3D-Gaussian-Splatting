#pragma once

#include "platform.h"
#include <cstdint>
#include <msplat/app/camera.h>
#include <vector>

namespace msplat::rojo::renderer
{

// The button whose drag turns the camera in app::Camera::OnMouseButton: the left one on Android, where a touch
// stands for it, and the right one elsewhere. It is numbered as GLFW numbers buttons.
inline constexpr int kTouchDragButton = kAndroid ? 0 : 1;

// How far the camera moves, in world units, while the fingers travel one window height. Sliding follows the
// fingers for what is about 3 units away, as with the default camera.
inline constexpr float kPanPerHeight   = 2.5f;
inline constexpr float kPinchPerHeight = 4.0f;

// A finger on the screen, in pixels of the window.
struct TouchPoint
{
	int32_t id = 0;
	float   x  = 0.0f;
	float   y  = 0.0f;
};

enum class TouchAction
{
	Down,
	Move,
	Up,
	Cancel,
};

// What happened, and the fingers that are down after it: those of an Up do not include the finger that went up.
struct TouchEvent
{
	TouchAction             action = TouchAction::Move;
	std::vector<TouchPoint> down;
};

// Turns the fingers on the screen into camera movement. One finger turns the camera as a drag does. Two fingers
// move it: pinching along the view direction, sliding sideways and up or down so that the scene follows them. Only
// the first two fingers of a gesture count.
class Touch
{
  public:
	// `onPanel` is whether the panel is where the finger that went down first is (Ui::Covers). It is read for the
	// first event of a gesture, the one that puts a finger down on a screen that had none: a gesture that begins on
	// the panel is the panel's until every finger is up, and one that begins elsewhere is the camera's.
	// `windowHeight` is that of the window in pixels, which distances are measured against.
	void Handle(app::Camera &camera, const TouchEvent &event, bool onPanel, float windowHeight);

  private:
	enum class Owner
	{
		None,
		Camera,
		Panel,
	};

	// Ends what the camera is doing, so that it is as before the gesture.
	void Release(app::Camera &camera);

	Owner                   m_owner = Owner::None;
	std::vector<int32_t>    m_order;                  // The fingers down, in the order they came
	std::vector<TouchPoint> m_active;                 // The first two of them, as of the last event
	float                   m_centerX  = 0.0f;        // Of the two active fingers
	float                   m_centerY  = 0.0f;
	float                   m_distance = 0.0f;        // Between them
};

}        // namespace msplat::rojo::renderer
