#include "touch.h"
#include <algorithm>
#include <cmath>

namespace msplat::rojo::renderer
{

namespace
{

// The camera's own numbers for a button going down and up
constexpr int kPress   = 1;
constexpr int kRelease = 0;

const TouchPoint *Find(const std::vector<TouchPoint> &points, int32_t id)
{
	const auto found = std::ranges::find(points, id, &TouchPoint::id);
	return found == points.end() ? nullptr : &*found;
}

}        // namespace

void Touch::Release(app::Camera &camera)
{
	if (m_active.size() == 1)
	{
		camera.OnMouseButton(kTouchDragButton, kRelease, 0);
	}
	m_active.clear();
}

void Touch::Handle(app::Camera &camera, const TouchEvent &event, bool onPanel, float windowHeight)
{
	if (event.action == TouchAction::Cancel || event.down.empty())
	{
		Release(camera);
		m_owner = Owner::None;
		m_order.clear();
		return;
	}
	// Judged once, by the event that puts the first finger down
	if (m_owner == Owner::None)
	{
		m_owner = onPanel ? Owner::Panel : Owner::Camera;
	}
	if (m_owner == Owner::Panel || windowHeight <= 0.0f)
	{
		return;
	}

	// The fingers in the order they came, and the first two of them
	std::erase_if(m_order, [&](int32_t id) { return Find(event.down, id) == nullptr; });
	for (const TouchPoint &point : event.down)
	{
		if (std::ranges::find(m_order, point.id) == m_order.end())
		{
			m_order.push_back(point.id);
		}
	}
	std::vector<TouchPoint> active;
	for (size_t i = 0; i < m_order.size() && i < 2; ++i)
	{
		active.push_back(*Find(event.down, m_order[i]));
	}

	// Other fingers than before: the old gesture ends and a new one begins where the fingers are, so that the
	// camera does not move
	const bool sameFingers = std::ranges::equal(active, m_active, {}, &TouchPoint::id, &TouchPoint::id);
	if (!sameFingers)
	{
		Release(camera);
		if (active.size() == 1)
		{
			camera.OnMouseButton(kTouchDragButton, kPress, 0);
			camera.OnMouseMove(active[0].x, active[0].y);
		}
		else
		{
			m_centerX  = (active[0].x + active[1].x) * 0.5f;
			m_centerY  = (active[0].y + active[1].y) * 0.5f;
			m_distance = std::hypot(active[1].x - active[0].x, active[1].y - active[0].y);
		}
		m_active = active;
		return;
	}

	m_active = active;
	if (active.size() == 1)
	{
		camera.OnMouseMove(active[0].x, active[0].y);
		return;
	}

	const float centerX  = (active[0].x + active[1].x) * 0.5f;
	const float centerY  = (active[0].y + active[1].y) * 0.5f;
	const float distance = std::hypot(active[1].x - active[0].x, active[1].y - active[0].y);
	// Sliding takes the camera the other way, so that what it sees goes with the fingers: right with them, and
	// towards the bottom of the image, where the projection puts the camera's up
	const float      pan   = kPanPerHeight / windowHeight;
	const float      pinch = kPinchPerHeight / windowHeight;
	const math::vec3 slide = camera.GetRight() * (centerX - m_centerX) + camera.GetUp() * (centerY - m_centerY);
	camera.SetPosition(camera.GetPosition() - slide * pan + camera.GetFront() * ((distance - m_distance) * pinch));
	m_centerX  = centerX;
	m_centerY  = centerY;
	m_distance = distance;
}

}        // namespace msplat::rojo::renderer
