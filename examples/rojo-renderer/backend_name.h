#pragma once

#include <string_view>

namespace msplat::rojo::renderer
{

// The name for people of a value of the CMake variable ROJORHI_BACKEND.
inline std::string_view BackendName(std::string_view backend)
{
	if (backend == "metal4")
	{
		return "Metal 4";
	}
	if (backend == "d3d12")
	{
		return "Direct3D 12";
	}
	if (backend == "vulkan")
	{
		return "Vulkan";
	}
	if (backend == "null")
	{
		return "Null";
	}
	return backend;
}

}        // namespace msplat::rojo::renderer
