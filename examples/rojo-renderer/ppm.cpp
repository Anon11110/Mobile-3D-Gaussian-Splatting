#include "ppm.h"
#include <format>
#include <fstream>
#include <system_error>
#include <vector>

namespace msplat::rojo::renderer
{

std::expected<void, std::string> WritePpm(const std::filesystem::path &path, uint32_t width, uint32_t height, rojoRHI::Format format, std::span<const std::byte> pixels, size_t rowPitch)
{
	if (format != rojoRHI::Format::BGRA8Unorm && format != rojoRHI::Format::RGBA8Unorm)
	{
		return std::unexpected(std::format("cannot write {}: the pixels are neither BGRA8Unorm nor RGBA8Unorm", path.string()));
	}
	const size_t rowBytes = size_t(width) * 4;
	if (width == 0 || height == 0 || rowPitch < rowBytes || pixels.size() < rowPitch * (height - 1) + rowBytes)
	{
		return std::unexpected(std::format("cannot write {}: {} bytes are not a {}x{} image with rows {} bytes apart", path.string(), pixels.size(), width, height, rowPitch));
	}
	// The bytes of red and blue in a pixel
	const size_t red  = format == rojoRHI::Format::BGRA8Unorm ? 2 : 0;
	const size_t blue = 2 - red;

	const std::string failed = std::format("cannot write {}", path.string());
	std::ofstream     file(path, std::ios::binary);
	if (!file)
	{
		return std::unexpected(failed);
	}
	file << std::format("P6\n{} {}\n255\n", width, height);
	std::vector<char> row(size_t(width) * 3);
	for (uint32_t y = 0; y < height; ++y)
	{
		const std::byte *line = pixels.data() + rowPitch * y;
		for (uint32_t x = 0; x < width; ++x)
		{
			row[x * 3 + 0] = static_cast<char>(line[x * 4 + red]);
			row[x * 3 + 1] = static_cast<char>(line[x * 4 + 1]);
			row[x * 3 + 2] = static_cast<char>(line[x * 4 + blue]);
		}
		file.write(row.data(), static_cast<std::streamsize>(row.size()));
	}
	file.close();
	if (!file)
	{
		// Part of an image would pass for one. Only a file is removed: the path may name a device.
		std::error_code ignored;
		if (std::filesystem::is_regular_file(path, ignored))
		{
			std::filesystem::remove(path, ignored);
		}
		return std::unexpected(failed);
	}
	return {};
}

}        // namespace msplat::rojo::renderer
