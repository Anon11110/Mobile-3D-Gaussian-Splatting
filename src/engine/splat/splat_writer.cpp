#include <msplat/engine/splat/splat_writer.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace msplat::engine
{

namespace
{

constexpr uint32_t kPlyShCoeffsPerChannel = 15;
constexpr uint32_t kPlyShRestFloats       = kPlyShCoeffsPerChannel * 3;        // 45
constexpr uint32_t kPlyFloatsPerVertex    = 3 + 3 + 3 + kPlyShRestFloats + 1 + 3 + 4;
constexpr size_t   kChunkVertices         = 4096;

void SetError(std::string *errorOut, const std::string &message)
{
	if (errorOut)
	{
		*errorOut = message;
	}
}

std::string PathToUtf8(const std::filesystem::path &path)
{
	const std::u8string u8 = path.u8string();
	return std::string(u8.begin(), u8.end());
}

}        // namespace

bool SaveSplatPly(const std::filesystem::path &path, const SplatSoA &splats,
                  bool undoConvertAxes, std::string *errorOut)
{
	const uint32_t count = splats.numSplats;
	if (count == 0)
	{
		SetError(errorOut, "cannot write empty splat cloud to PLY");
		return false;
	}

	const bool sizesValid =
	    splats.posX.size() >= count && splats.posY.size() >= count && splats.posZ.size() >= count &&
	    splats.scaleX.size() >= count && splats.scaleY.size() >= count && splats.scaleZ.size() >= count &&
	    splats.rotX.size() >= count && splats.rotY.size() >= count && splats.rotZ.size() >= count &&
	    splats.rotW.size() >= count && splats.opacity.size() >= count &&
	    splats.fDc0.size() >= count && splats.fDc1.size() >= count && splats.fDc2.size() >= count &&
	    splats.fRest.size() >= size_t(count) * splats.shCoeffsPerSplat;
	if (!sizesValid)
	{
		SetError(errorOut, "SplatSoA arrays are smaller than numSplats");
		return false;
	}

	if (!path.parent_path().empty())
	{
		std::error_code ec;
		std::filesystem::create_directories(path.parent_path(), ec);
	}

	std::ofstream file(path, std::ios::binary | std::ios::trunc);
	if (!file)
	{
		SetError(errorOut, "failed to open PLY for writing: " + PathToUtf8(path));
		return false;
	}

	std::string header;
	header.reserve(2048);
	header += "ply\n";
	header += "format binary_little_endian 1.0\n";
	header += "element vertex " + std::to_string(count) + "\n";
	header += "property float x\n";
	header += "property float y\n";
	header += "property float z\n";
	header += "property float nx\n";
	header += "property float ny\n";
	header += "property float nz\n";
	header += "property float f_dc_0\n";
	header += "property float f_dc_1\n";
	header += "property float f_dc_2\n";
	for (uint32_t i = 0; i < kPlyShRestFloats; ++i)
	{
		header += "property float f_rest_" + std::to_string(i) + "\n";
	}
	header += "property float opacity\n";
	header += "property float scale_0\n";
	header += "property float scale_1\n";
	header += "property float scale_2\n";
	header += "property float rot_0\n";
	header += "property float rot_1\n";
	header += "property float rot_2\n";
	header += "property float rot_3\n";
	header += "end_header\n";

	file.write(header.data(), static_cast<std::streamsize>(header.size()));

	const uint32_t     perSplat   = splats.shCoeffsPerSplat;
	const uint32_t     perChannel = std::min(perSplat / 3u, kPlyShCoeffsPerChannel);
	const float        axisSign   = undoConvertAxes ? -1.0f : 1.0f;
	std::vector<float> chunk(std::min(size_t(count), kChunkVertices) * kPlyFloatsPerVertex);

	for (uint32_t base = 0; base < count; base += static_cast<uint32_t>(kChunkVertices))
	{
		const uint32_t n = std::min(count - base, static_cast<uint32_t>(kChunkVertices));
		for (uint32_t local = 0; local < n; ++local)
		{
			const uint32_t i = base + local;
			float         *v = chunk.data() + size_t(local) * kPlyFloatsPerVertex;

			v[0] = splats.posX[i];
			v[1] = splats.posY[i];
			v[2] = splats.posZ[i] * axisSign;
			v[3] = 0.0f;
			v[4] = 0.0f;
			v[5] = 0.0f;
			v[6] = splats.fDc0[i];
			v[7] = splats.fDc1[i];
			v[8] = splats.fDc2[i];

			std::fill(v + 9, v + 9 + kPlyShRestFloats, 0.0f);
			if (perChannel > 0)
			{
				const float   *srcRest  = splats.fRest.data() + size_t(i) * perSplat;
				const uint32_t srcPerCh = perSplat / 3u;
				for (uint32_t c = 0; c < 3; ++c)
				{
					for (uint32_t k = 0; k < perChannel; ++k)
					{
						v[9 + c * kPlyShCoeffsPerChannel + k] = srcRest[c * srcPerCh + k];
					}
				}
			}

			// SplatSoA stores opacity as logit, scale as log-scale, and rot_0..3 as (w, x, y, z).
			v[54] = splats.opacity[i];
			v[55] = splats.scaleX[i];
			v[56] = splats.scaleY[i];
			v[57] = splats.scaleZ[i];
			v[58] = splats.rotX[i];
			v[59] = splats.rotY[i] * axisSign;
			v[60] = splats.rotZ[i] * axisSign;
			v[61] = splats.rotW[i];
		}

		const size_t bytes = size_t(n) * kPlyFloatsPerVertex * sizeof(float);
		file.write(reinterpret_cast<const char *>(chunk.data()), static_cast<std::streamsize>(bytes));
		if (!file)
		{
			break;
		}
	}

	file.close();
	if (!file)
	{
		std::error_code ec;
		if (std::filesystem::is_regular_file(path, ec))
		{
			std::filesystem::remove(path, ec);
		}
		SetError(errorOut, "failed while writing PLY data: " + PathToUtf8(path));
		return false;
	}
	return true;
}

}        // namespace msplat::engine
