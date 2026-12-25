#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <rojoRHI/RHI.h>
#include <span>
#include <string>

namespace msplat::rojo::renderer
{

// Writes pixels of `format`, BGRA8Unorm or RGBA8Unorm, top row first and `rowPitch` bytes apart, as a binary
// PPM. The bytes of red, green and blue are written as they are.
std::expected<void, std::string> WritePpm(const std::filesystem::path &path, uint32_t width, uint32_t height, rojoRHI::Format format, std::span<const std::byte> pixels, size_t rowPitch);

}        // namespace msplat::rojo::renderer
