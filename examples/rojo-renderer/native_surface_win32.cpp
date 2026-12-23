#include "native_surface.h"

#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

void *GetNativeSurface(GLFWwindow *window)
{
	return glfwGetWin32Window(window);
}
