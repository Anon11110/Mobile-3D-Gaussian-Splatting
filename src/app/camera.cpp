#include "app/camera.h"
#include <cstring>

#if !defined(__ANDROID__)
#	include <GLFW/glfw3.h>
#endif

namespace msplat::app
{

Camera::Camera() :
    m_position(0.0f, 0.0f, 6.0f),
    m_worldUp(0.0f, 1.0f, 0.0f),
    m_yaw(-90.0f),
    m_pitch(0.0f),
    m_movementSpeed(5.0f),
    m_mouseSensitivity(0.1f),
    m_lastMouseX(0.0),
    m_lastMouseY(0.0),
    m_mouseButtonPressed(false),
    m_firstMouse(true)
{
	// Initialize key states
	std::memset(m_keysPressed, 0, sizeof(m_keysPressed));

	// Calculate initial camera vectors
	UpdateCameraVectors();
	UpdateViewMatrix();

	// Set default perspective projection
	SetPerspectiveProjection(45.0f, 1.0f, 0.1f, 100.0f);
}

#if !defined(__ANDROID__)
void Camera::Update(float deltaTime, GLFWwindow *window)
{
	float velocity = m_movementSpeed * deltaTime;

	// Update position based on key states (for smooth movement)
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
		m_position += m_front * velocity;
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
		m_position -= m_front * velocity;
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
		m_position -= m_right * velocity;
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
		m_position += m_right * velocity;
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
		m_position -= m_worldUp * velocity;
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
		m_position += m_worldUp * velocity;

	UpdateViewMatrix();
}
#else
void Camera::Update(float deltaTime, void *window)
{
	// Android input handling is done via touch events through OnMouseMove/OnKey
	// The key states are tracked internally, so just update based on those
	float velocity = m_movementSpeed * deltaTime;

	if (m_keysPressed['W'] || m_keysPressed['w'])
		m_position += m_front * velocity;
	if (m_keysPressed['S'] || m_keysPressed['s'])
		m_position -= m_front * velocity;
	if (m_keysPressed['A'] || m_keysPressed['a'])
		m_position -= m_right * velocity;
	if (m_keysPressed['D'] || m_keysPressed['d'])
		m_position += m_right * velocity;
	if (m_keysPressed['Q'] || m_keysPressed['q'])
		m_position -= m_worldUp * velocity;
	if (m_keysPressed['E'] || m_keysPressed['e'])
		m_position += m_worldUp * velocity;

	UpdateViewMatrix();
}
#endif

void Camera::SetPosition(const math::vec3 &position)
{
	m_position = position;
	UpdateViewMatrix();
}

void Camera::SetTarget(const math::vec3 &target)
{
	m_front = math::Normalize(target - m_position);

	// Calculate yaw and pitch from the front vector
	m_pitch = -math::Degrees(math::Asin(m_front.y));
	m_yaw   = math::Degrees(math::Atan2(m_front.z, m_front.x));

	UpdateCameraVectors();
	UpdateViewMatrix();
}

void Camera::SetPerspectiveProjection(float fov, float aspect, float nearPlane, float farPlane)
{
	m_projectionMatrix = math::Perspective(math::Radians(fov), aspect, nearPlane, farPlane);
	// Puts world +y at the bottom of the image
	m_projectionMatrix[1][1] *= -1;
}

void Camera::SetOrthographicProjection(float left, float right, float bottom, float top,
                                       float nearPlane, float farPlane)
{
	m_projectionMatrix = math::Ortho(left, right, bottom, top, nearPlane, farPlane);
	// Puts world +y at the bottom of the image
	m_projectionMatrix[1][1] *= -1;
}

void Camera::OnMouseMove(double xpos, double ypos)
{
	if (m_firstMouse)
	{
		m_lastMouseX = xpos;
		m_lastMouseY = ypos;
		m_firstMouse = false;
	}

	if (!m_mouseButtonPressed)
	{
		m_lastMouseX = xpos;
		m_lastMouseY = ypos;
		return;
	}

	float xoffset = static_cast<float>(xpos - m_lastMouseX);
	float yoffset = static_cast<float>(m_lastMouseY - ypos);        // Reversed since y-coordinates go from bottom to top

	m_lastMouseX = xpos;
	m_lastMouseY = ypos;

	xoffset *= m_mouseSensitivity;
	yoffset *= m_mouseSensitivity;

	m_yaw += xoffset;
	m_pitch += yoffset;

	// Constrain pitch to avoid flipping
	m_pitch = math::Clamp(m_pitch, -89.0f, 89.0f);

	UpdateCameraVectors();
	UpdateViewMatrix();
}

void Camera::OnMouseButton(int button, int action, int mods)
{
	// Use right mouse button for camera control on desktop
	// On Android, use left mouse button for camera control
	// GLFW_MOUSE_BUTTON_LEFT = 0, GLFW_MOUSE_BUTTON_RIGHT = 1
	// GLFW_PRESS = 1, GLFW_RELEASE = 0
	constexpr int MOUSE_BUTTON_LEFT  = 0;
	constexpr int MOUSE_BUTTON_RIGHT = 1;
	constexpr int ACTION_PRESS       = 1;
	constexpr int ACTION_RELEASE     = 0;

#if defined(__ANDROID__)
	// On Android, use left mouse button for camera rotation
	if (button == MOUSE_BUTTON_LEFT)
#else
	// On desktop, use right mouse button for camera rotation
	if (button == MOUSE_BUTTON_RIGHT)
#endif
	{
		if (action == ACTION_PRESS)
		{
			m_mouseButtonPressed = true;
			m_firstMouse         = true;
		}
		else if (action == ACTION_RELEASE)
		{
			m_mouseButtonPressed = false;
		}
	}
}

void Camera::OnKey(int key, int action, int mods)
{
	// Track key states for smooth movement
	// GLFW_PRESS = 1, GLFW_RELEASE = 0
	constexpr int ACTION_PRESS   = 1;
	constexpr int ACTION_RELEASE = 0;

	if (key >= 0 && key < 512)
	{
		if (action == ACTION_PRESS)
			m_keysPressed[key] = true;
		else if (action == ACTION_RELEASE)
			m_keysPressed[key] = false;
	}
}

void Camera::UpdateCameraVectors()
{
	// Calculate the new front vector
	math::vec3 front;
	front.x = math::Cos(math::Radians(m_yaw)) * math::Cos(math::Radians(m_pitch));
	front.y = math::Sin(math::Radians(-m_pitch));
	front.z = math::Sin(math::Radians(m_yaw)) * math::Cos(math::Radians(m_pitch));
	m_front = math::Normalize(front);

	// Re-calculate the right and up vectors
	m_right = math::Normalize(math::Cross(m_front, m_worldUp));
	m_up    = math::Normalize(math::Cross(m_right, m_front));
}

void Camera::UpdateViewMatrix()
{
	m_viewMatrix = math::LookAt(m_position, m_position + m_front, m_up);
}

}        // namespace msplat::app