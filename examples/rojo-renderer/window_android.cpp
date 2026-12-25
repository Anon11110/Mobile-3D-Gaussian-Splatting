// Window and RunWindow of window.h on Android, where no window is implemented yet.

#include "window.h"

#include <stdexcept>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

constexpr const char *kNotImplemented = "A window is not implemented on Android yet; --capture is needed";

}        // namespace

Window::Window(Extent2D)
{
	throw std::runtime_error(kNotImplemented);
}

Window::~Window() = default;

void Window::Show(const std::string &)
{
}

Result<void> RunWindow(Device &, const Window &, SceneModels &, const Options &, const UiInfo &)
{
	throw std::runtime_error(kNotImplemented);
}

}        // namespace msplat::rojo::renderer
