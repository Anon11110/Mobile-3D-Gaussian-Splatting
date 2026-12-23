#include "ppm.h"
#include <format>
#include <fstream>
#include <system_error>
#include <vector>

namespace msplat::rojo::renderer
{

std::expected<void, std::string> WritePpm(const std::filesystem::path &path, uint32_t width, uint32_t height, std::span<const std::byte> bgra, size_t rowPitch)
{
	const size_t rowBytes = size_t(width) * 4;
	if (width == 0 || height == 0 || rowPitch < rowBytes || bgra.size() < rowPitch * (height - 1) + rowBytes)
	{
		return std::unexpected(std::format("cannot write {}: {} bytes are not a {}x{} image with rows {} bytes apart", path.string(), bgra.size(), width, height, rowPitch));
	}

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
		const std::byte *pixels = bgra.data() + rowPitch * y;
		for (uint32_t x = 0; x < width; ++x)
		{
			row[x * 3 + 0] = static_cast<char>(pixels[x * 4 + 2]);
			row[x * 3 + 1] = static_cast<char>(pixels[x * 4 + 1]);
			row[x * 3 + 2] = static_cast<char>(pixels[x * 4 + 0]);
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
