#pragma once

#include <rojoRHI/RHI.h>
#include <stdexcept>
#include <string>

namespace msplat::rojo::renderer
{

// The value of a result, or an exception that names what failed.
template <class T>
T Check(rojoRHI::Result<T> result, const char *what)
{
	if (!result)
	{
		throw std::runtime_error(std::string(what) + " failed: " + result.error().message);
	}
	return *std::move(result);
}

}        // namespace msplat::rojo::renderer
