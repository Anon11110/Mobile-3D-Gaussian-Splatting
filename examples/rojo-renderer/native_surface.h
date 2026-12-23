#pragma once

struct GLFWwindow;

// Returns the surface RojoRHI presents to: a CAMetalLayer* on macOS, an HWND on Windows.
// The window owns it.
void *GetNativeSurface(GLFWwindow *window);
