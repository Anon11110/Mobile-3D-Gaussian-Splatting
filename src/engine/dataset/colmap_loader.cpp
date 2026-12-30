#include <msplat/engine/dataset/colmap_loader.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <msplat/core/log.h>
#include <msplat/engine/splat/splat_math.h>
#include <numeric>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace msplat::engine
{

namespace
{

constexpr float kDefaultInitOpacityLogit = -1.386294361f;        // logit(0.2), matching InstantGS pcd_init_opacity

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

bool ReadFileBytes(const std::filesystem::path &path, std::vector<uint8_t> &out, std::string *errorOut)
{
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file)
	{
		SetError(errorOut, "failed to open file: " + PathToUtf8(path));
		return false;
	}
	const std::streampos size = file.tellg();
	if (size < 0)
	{
		SetError(errorOut, "failed to query file size: " + PathToUtf8(path));
		return false;
	}
	out.resize(static_cast<size_t>(size));
	file.seekg(0, std::ios::beg);
	if (!out.empty() && !file.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size())))
	{
		SetError(errorOut, "failed to read file: " + PathToUtf8(path));
		return false;
	}
	return true;
}

class BinaryReader
{
  public:
	explicit BinaryReader(const std::vector<uint8_t> &bytes) :
	    m_data(bytes.data()), m_size(bytes.size())
	{}

	template <typename T>
	bool Read(T &out)
	{
		if (m_offset + sizeof(T) > m_size)
		{
			return false;
		}
		std::memcpy(&out, m_data + m_offset, sizeof(T));
		m_offset += sizeof(T);
		return true;
	}

	bool Skip(size_t bytes)
	{
		if (bytes > m_size - m_offset)
		{
			return false;
		}
		m_offset += bytes;
		return true;
	}

	bool ReadCString(std::string &out)
	{
		const uint8_t *start = m_data + m_offset;
		const void    *nul   = std::memchr(start, 0, m_size - m_offset);
		if (!nul)
		{
			return false;
		}
		const size_t len = static_cast<size_t>(static_cast<const uint8_t *>(nul) - start);
		out.assign(reinterpret_cast<const char *>(start), len);
		m_offset += len + 1;
		return true;
	}

  private:
	const uint8_t *m_data   = nullptr;
	size_t         m_size   = 0;
	size_t         m_offset = 0;
};

uint32_t PackRgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255)
{
	return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (uint32_t(a) << 24);
}

bool TryLoadPpmP6(const std::filesystem::path &path, uint32_t &outWidth, uint32_t &outHeight,
                  std::vector<uint32_t> &outPixels, bool &isPpm, std::string *errorOut)
{
	isPpm = false;
	std::vector<uint8_t> bytes;
	if (!ReadFileBytes(path, bytes, errorOut))
	{
		return false;
	}
	if (bytes.size() < 3 || bytes[0] != 'P' || bytes[1] != '6' || !std::isspace(bytes[2]))
	{
		return false;
	}
	isPpm = true;

	size_t pos    = 2;
	auto   nextTk = [&](std::string &token) -> bool {
		while (pos < bytes.size())
		{
			if (std::isspace(bytes[pos]))
			{
				++pos;
			}
			else if (bytes[pos] == '#')
			{
				while (pos < bytes.size() && bytes[pos] != '\n')
				{
					++pos;
				}
			}
			else
			{
				break;
			}
		}
		const size_t start = pos;
		while (pos < bytes.size() && !std::isspace(bytes[pos]) && bytes[pos] != '#')
		{
			++pos;
		}
		if (pos == start)
		{
			return false;
		}
		token.assign(reinterpret_cast<const char *>(bytes.data() + start), pos - start);
		return true;
	};

	auto parseUint = [](const std::string &tok, uint64_t &val) -> bool {
		const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
		return ec == std::errc{} && ptr == tok.data() + tok.size();
	};
	std::string wTok, hTok, maxTok;
	uint64_t    w = 0, h = 0, maxVal = 0;
	if (!nextTk(wTok) || !nextTk(hTok) || !nextTk(maxTok) ||
	    !parseUint(wTok, w) || !parseUint(hTok, h) || !parseUint(maxTok, maxVal))
	{
		SetError(errorOut, "invalid PPM header: " + PathToUtf8(path));
		return false;
	}
	if (w == 0 || h == 0 || maxVal != 255 || pos >= bytes.size() || !std::isspace(bytes[pos]))
	{
		SetError(errorOut, "unsupported PPM dimensions or maxval (expected 255): " + PathToUtf8(path));
		return false;
	}
	++pos;        // Single whitespace byte terminating PPM header

	const size_t rgbBytes = size_t(w) * size_t(h) * 3;
	if (bytes.size() - pos < rgbBytes)
	{
		SetError(errorOut, "truncated PPM pixel data: " + PathToUtf8(path));
		return false;
	}

	outWidth  = static_cast<uint32_t>(w);
	outHeight = static_cast<uint32_t>(h);
	outPixels.resize(size_t(outWidth) * size_t(outHeight));
	const uint8_t *src = bytes.data() + pos;
	for (size_t i = 0; i < outPixels.size(); ++i)
	{
		outPixels[i] = PackRgba8(src[i * 3 + 0], src[i * 3 + 1], src[i * 3 + 2], 255);
	}
	return true;
}

std::vector<uint32_t> ResizeRgba8Bilinear(const std::vector<uint32_t> &src, uint32_t srcW, uint32_t srcH,
                                          uint32_t dstW, uint32_t dstH)
{
	if (srcW == dstW && srcH == dstH)
	{
		return src;
	}
	std::vector<uint32_t> dst(size_t(dstW) * size_t(dstH));
	const float           scaleX = static_cast<float>(srcW) / static_cast<float>(dstW);
	const float           scaleY = static_cast<float>(srcH) / static_cast<float>(dstH);

	for (uint32_t y = 0; y < dstH; ++y)
	{
		const float    sy = std::clamp((static_cast<float>(y) + 0.5f) * scaleY - 0.5f, 0.0f, static_cast<float>(srcH - 1));
		const uint32_t y0 = static_cast<uint32_t>(sy);
		const uint32_t y1 = std::min(y0 + 1u, srcH - 1u);
		const float    fy = sy - static_cast<float>(y0);

		for (uint32_t x = 0; x < dstW; ++x)
		{
			const float    sx = std::clamp((static_cast<float>(x) + 0.5f) * scaleX - 0.5f, 0.0f, static_cast<float>(srcW - 1));
			const uint32_t x0 = static_cast<uint32_t>(sx);
			const uint32_t x1 = std::min(x0 + 1u, srcW - 1u);
			const float    fx = sx - static_cast<float>(x0);

			const uint32_t p00 = src[size_t(y0) * srcW + x0];
			const uint32_t p10 = src[size_t(y0) * srcW + x1];
			const uint32_t p01 = src[size_t(y1) * srcW + x0];
			const uint32_t p11 = src[size_t(y1) * srcW + x1];

			const float w00 = (1.0f - fx) * (1.0f - fy);
			const float w10 = fx * (1.0f - fy);
			const float w01 = (1.0f - fx) * fy;
			const float w11 = fx * fy;

			const auto interp = [&](uint32_t shift) -> uint8_t {
				const float v = w00 * float((p00 >> shift) & 0xFFu) +
				                w10 * float((p10 >> shift) & 0xFFu) +
				                w01 * float((p01 >> shift) & 0xFFu) +
				                w11 * float((p11 >> shift) & 0xFFu);
				return static_cast<uint8_t>(std::clamp(std::lround(v), 0l, 255l));
			};
			dst[size_t(y) * dstW + x] = PackRgba8(interp(0), interp(8), interp(16), 255);
		}
	}
	return dst;
}

bool ParseCamerasBin(const std::filesystem::path &path, std::unordered_map<uint32_t, ColmapCamera> &out,
                     std::string *errorOut)
{
	std::vector<uint8_t> bytes;
	if (!ReadFileBytes(path, bytes, errorOut))
	{
		return false;
	}
	BinaryReader reader(bytes);
	uint64_t     numCameras = 0;
	if (!reader.Read(numCameras))
	{
		SetError(errorOut, "truncated cameras.bin header");
		return false;
	}

	out.clear();
	for (uint64_t i = 0; i < numCameras; ++i)
	{
		ColmapCamera cam{};
		int32_t      modelId = -1;
		uint64_t     w = 0, h = 0;
		if (!reader.Read(cam.id) || !reader.Read(modelId) || !reader.Read(w) || !reader.Read(h))
		{
			SetError(errorOut, "truncated cameras.bin entry");
			return false;
		}
		cam.modelId = static_cast<uint32_t>(modelId);
		cam.width   = static_cast<uint32_t>(w);
		cam.height  = static_cast<uint32_t>(h);

		double params[8]{};
		size_t numParams = 0;
		switch (modelId)
		{
			case 0:        // SIMPLE_PINHOLE: f, cx, cy
				numParams = 3;
				break;
			case 1:        // PINHOLE: fx, fy, cx, cy
				numParams = 4;
				break;
			case 2:        // SIMPLE_RADIAL: f, cx, cy, k
				numParams = 4;
				break;
			case 3:        // RADIAL: f, cx, cy, k1, k2
				numParams = 5;
				break;
			case 4:        // OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
				numParams = 8;
				break;
			default:
				SetError(errorOut, "unsupported COLMAP camera model id: " + std::to_string(modelId));
				return false;
		}
		for (size_t p = 0; p < numParams; ++p)
		{
			if (!reader.Read(params[p]))
			{
				SetError(errorOut, "truncated cameras.bin intrinsics");
				return false;
			}
		}

		if (modelId == 0 || modelId == 2 || modelId == 3)
		{
			cam.fx = params[0];
			cam.fy = params[0];
			cam.cx = params[1];
			cam.cy = params[2];
			if (modelId == 2)
			{
				cam.hasDistortion = std::abs(params[3]) > 1e-6;
			}
			else if (modelId == 3)
			{
				cam.hasDistortion = (std::abs(params[3]) + std::abs(params[4])) > 1e-6;
			}
		}
		else
		{
			cam.fx = params[0];
			cam.fy = params[1];
			cam.cx = params[2];
			cam.cy = params[3];
			if (modelId == 4)
			{
				cam.hasDistortion = (std::abs(params[4]) + std::abs(params[5]) +
				                     std::abs(params[6]) + std::abs(params[7])) > 1e-6;
			}
		}

		if (cam.hasDistortion)
		{
			LOG_WARNING("COLMAP camera {} (model {}) has non-zero distortion; expected undistorted images",
			            cam.id, cam.modelId);
		}
		out[cam.id] = cam;
	}
	return true;
}

void BuildRendererCameraFromColmap(const ColmapCamera &cam, const double qvec[4], const double tvec[3],
                                   uint32_t dstW, uint32_t dstH, float nearPlane, float farPlane,
                                   bool applyConvertAxes, ColmapImage &outImage)
{
	double       qw = qvec[0], qx = qvec[1], qy = qvec[2], qz = qvec[3];
	const double qLen = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
	if (qLen > 0.0)
	{
		qw /= qLen;
		qx /= qLen;
		qy /= qLen;
		qz /= qLen;
	}
	else
	{
		qw = 1.0;
		qx = qy = qz = 0.0;
	}

	// OpenCV world-to-camera rotation R_c (row-major): p_c = R_c * p_w + t_c.
	const double r[3][3] = {
	    {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)},
	    {2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)},
	    {2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)}};

	// Camera center in COLMAP world space: C = -R_c^T * t_c.
	double camX = -(r[0][0] * tvec[0] + r[1][0] * tvec[1] + r[2][0] * tvec[2]);
	double camY = -(r[0][1] * tvec[0] + r[1][1] * tvec[1] + r[2][1] * tvec[2]);
	double camZ = -(r[0][2] * tvec[0] + r[1][2] * tvec[1] + r[2][2] * tvec[2]);

	// Left-multiply by F = diag(1, -1, -1) to convert OpenCV (+Y down, +Z forward) to SplatFrame (+Y up, -Z forward).
	// Right-multiply by S = diag(1, 1, -1) when applyConvertAxes is true so world points share LoadSplats' Z-mirror.
	double wView[3][3];
	double tView[3] = {tvec[0], -tvec[1], -tvec[2]};
	for (int row = 0; row < 3; ++row)
	{
		const double rowSign = (row == 0) ? 1.0 : -1.0;
		for (int col = 0; col < 3; ++col)
		{
			const double colSign = (applyConvertAxes && col == 2) ? -1.0 : 1.0;
			wView[row][col]      = rowSign * r[row][col] * colSign;
		}
	}
	if (applyConvertAxes)
	{
		camZ = -camZ;
	}

	// Column-major view[col * 4 + row].
	std::fill(std::begin(outImage.view), std::end(outImage.view), 0.0f);
	for (int col = 0; col < 3; ++col)
	{
		for (int row = 0; row < 3; ++row)
		{
			outImage.view[col * 4 + row] = static_cast<float>(wView[row][col]);
		}
	}
	outImage.view[12] = static_cast<float>(tView[0]);
	outImage.view[13] = static_cast<float>(tView[1]);
	outImage.view[14] = static_cast<float>(tView[2]);
	outImage.view[15] = 1.0f;

	outImage.cameraPos[0] = static_cast<float>(camX);
	outImage.cameraPos[1] = static_cast<float>(camY);
	outImage.cameraPos[2] = static_cast<float>(camZ);
	outImage.cameraPos[3] = 1.0f;

	// Exact intrinsics scaled to (dstW, dstH).
	const double sx = static_cast<double>(dstW) / static_cast<double>(cam.width);
	const double sy = static_cast<double>(dstH) / static_cast<double>(cam.height);
	const double fx = cam.fx * sx;
	const double fy = cam.fy * sy;
	const double cx = cam.cx * sx;
	const double cy = cam.cy * sy;
	const double w  = static_cast<double>(dstW);
	const double h  = static_cast<double>(dstH);
	const double n  = static_cast<double>(nearPlane);
	const double f  = static_cast<double>(farPlane);

	// Column-major projection matching SplatProjection: ndc.y up -> screenPos.y = (0.5 - 0.5*ndc.y)*H = fy*yc/zc + cy.
	std::fill(std::begin(outImage.projection), std::end(outImage.projection), 0.0f);
	outImage.projection[0]  = static_cast<float>(2.0 * fx / w);
	outImage.projection[5]  = static_cast<float>(2.0 * fy / h);
	outImage.projection[8]  = static_cast<float>(-(2.0 * cx / w - 1.0));
	outImage.projection[9]  = static_cast<float>(2.0 * cy / h - 1.0);
	outImage.projection[10] = static_cast<float>(-f / (f - n));
	outImage.projection[11] = -1.0f;
	outImage.projection[14] = static_cast<float>(-(f * n) / (f - n));

	outImage.focal[0] = static_cast<float>(fx);
	outImage.focal[1] = static_cast<float>(fy);
	outImage.width    = dstW;
	outImage.height   = dstH;
}

bool ParsePoints3DBin(const std::filesystem::path &path, bool applyConvertAxes, SplatSoA &out, std::string *errorOut)
{
	std::vector<uint8_t> bytes;
	if (!ReadFileBytes(path, bytes, errorOut))
	{
		return false;
	}
	BinaryReader reader(bytes);
	uint64_t     numPoints = 0;
	if (!reader.Read(numPoints))
	{
		SetError(errorOut, "truncated points3D.bin header");
		return false;
	}
	if (numPoints == 0)
	{
		SetError(errorOut, "points3D.bin contains zero points");
		return false;
	}

	out.Resize(static_cast<uint32_t>(numPoints), 45);
	std::fill(out.fRest.begin(), out.fRest.end(), 0.0f);

	for (uint64_t i = 0; i < numPoints; ++i)
	{
		uint64_t pointId = 0;
		double   xyz[3]{};
		uint8_t  rgb[3]{};
		double   err      = 0.0;
		uint64_t trackLen = 0;
		if (!reader.Read(pointId) || !reader.Read(xyz[0]) || !reader.Read(xyz[1]) || !reader.Read(xyz[2]) ||
		    !reader.Read(rgb[0]) || !reader.Read(rgb[1]) || !reader.Read(rgb[2]) || !reader.Read(err) ||
		    !reader.Read(trackLen))
		{
			SetError(errorOut, "truncated points3D.bin entry");
			return false;
		}
		if (!reader.Skip(static_cast<size_t>(trackLen) * (sizeof(uint32_t) + sizeof(uint32_t))))
		{
			SetError(errorOut, "truncated points3D.bin track");
			return false;
		}

		out.posX[i]    = static_cast<float>(xyz[0]);
		out.posY[i]    = static_cast<float>(xyz[1]);
		out.posZ[i]    = static_cast<float>(applyConvertAxes ? -xyz[2] : xyz[2]);
		out.opacity[i] = kDefaultInitOpacityLogit;
		out.rotX[i]    = 1.0f;        // w
		out.rotY[i]    = 0.0f;        // x
		out.rotZ[i]    = 0.0f;        // y
		out.rotW[i]    = 0.0f;        // z
		out.fDc0[i]    = (static_cast<float>(rgb[0]) / 255.0f - 0.5f) / SH_C0;
		out.fDc1[i]    = (static_cast<float>(rgb[1]) / 255.0f - 0.5f) / SH_C0;
		out.fDc2[i]    = (static_cast<float>(rgb[2]) / 255.0f - 0.5f) / SH_C0;
	}

	InitializeSplatScalesFrom3NN(out);
	return true;
}

uint64_t HashCell(int32_t ix, int32_t iy, int32_t iz)
{
	uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(ix)) * 73856093ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(iy)) * 19349663ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(iz)) * 83492791ull;
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return h;
}

void InsertBestDist(std::array<float, 3> &best, float d2)
{
	if (d2 < best[0])
	{
		best[2] = best[1];
		best[1] = best[0];
		best[0] = d2;
	}
	else if (d2 < best[1])
	{
		best[2] = best[1];
		best[1] = d2;
	}
	else if (d2 < best[2])
	{
		best[2] = d2;
	}
}

float Percentile(std::vector<float> &vals, float p)
{
	if (vals.empty())
	{
		return 0.0f;
	}
	const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::lround(p * float(vals.size() - 1))));
	std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(idx), vals.end());
	return vals[idx];
}

}        // namespace

bool LoadImageRgba8(const std::filesystem::path &path, uint32_t &outWidth, uint32_t &outHeight,
                    std::vector<uint32_t> &outPixels, std::string *errorOut)
{
	bool isPpm = false;
	if (TryLoadPpmP6(path, outWidth, outHeight, outPixels, isPpm, errorOut))
	{
		return true;
	}
	if (isPpm)
	{
		return false;
	}

	const std::string pathStr = PathToUtf8(path);
	int               w = 0, h = 0, channels = 0;
	unsigned char    *raw = stbi_load(pathStr.c_str(), &w, &h, &channels, 4);
	if (!raw || w <= 0 || h <= 0)
	{
		if (raw)
		{
			stbi_image_free(raw);
		}
		SetError(errorOut, std::string("failed to decode image ") + pathStr + ": " +
		                       (stbi_failure_reason() ? stbi_failure_reason() : "unknown error"));
		return false;
	}
	outWidth  = static_cast<uint32_t>(w);
	outHeight = static_cast<uint32_t>(h);
	outPixels.resize(size_t(outWidth) * size_t(outHeight));
	std::memcpy(outPixels.data(), raw, outPixels.size() * sizeof(uint32_t));
	stbi_image_free(raw);
	return true;
}

bool WritePpmRgba8(const std::filesystem::path &path, uint32_t width, uint32_t height,
                   const uint32_t *pixels, std::string *errorOut)
{
	if (width == 0 || height == 0 || !pixels)
	{
		SetError(errorOut, "invalid image arguments for WritePpmRgba8");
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
		SetError(errorOut, "failed to open PPM for writing: " + PathToUtf8(path));
		return false;
	}
	const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
	file.write(header.data(), static_cast<std::streamsize>(header.size()));

	std::vector<char> row(size_t(width) * 3);
	for (uint32_t y = 0; y < height; ++y)
	{
		const uint32_t *line = pixels + size_t(y) * width;
		for (uint32_t x = 0; x < width; ++x)
		{
			const uint32_t px = line[x];
			row[x * 3 + 0]    = static_cast<char>(px & 0xFFu);
			row[x * 3 + 1]    = static_cast<char>((px >> 8) & 0xFFu);
			row[x * 3 + 2]    = static_cast<char>((px >> 16) & 0xFFu);
		}
		file.write(row.data(), static_cast<std::streamsize>(row.size()));
	}
	file.close();
	if (!file)
	{
		std::error_code ec;
		if (std::filesystem::is_regular_file(path, ec))
		{
			std::filesystem::remove(path, ec);
		}
		SetError(errorOut, "failed to write PPM: " + PathToUtf8(path));
		return false;
	}
	return true;
}

void ComputeRobustSceneBounds(const SplatSoA &splats, math::vec3 &outCenter, float &outRadius)
{
	const uint32_t n = splats.numSplats;
	if (n == 0)
	{
		outCenter = math::vec3(0.0f);
		outRadius = 1.0f;
		return;
	}

	std::vector<float> xs, ys, zs;
	xs.reserve(n);
	ys.reserve(n);
	zs.reserve(n);
	for (uint32_t i = 0; i < n; ++i)
	{
		const float x = splats.posX[i];
		const float y = splats.posY[i];
		const float z = splats.posZ[i];
		if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
		{
			xs.push_back(x);
			ys.push_back(y);
			zs.push_back(z);
		}
	}
	if (xs.empty())
	{
		outCenter = math::vec3(0.0f);
		outRadius = 1.0f;
		return;
	}

	const float xLo = Percentile(xs, 0.05f), xHi = Percentile(xs, 0.95f);
	const float yLo = Percentile(ys, 0.05f), yHi = Percentile(ys, 0.95f);
	const float zLo = Percentile(zs, 0.05f), zHi = Percentile(zs, 0.95f);
	outCenter = math::vec3(0.5f * (xLo + xHi), 0.5f * (yLo + yHi), 0.5f * (zLo + zHi));

	std::vector<float> dists;
	dists.reserve(n);
	for (uint32_t i = 0; i < n; ++i)
	{
		const float x = splats.posX[i];
		const float y = splats.posY[i];
		const float z = splats.posZ[i];
		if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
		{
			const float dx = x - outCenter.x;
			const float dy = y - outCenter.y;
			const float dz = z - outCenter.z;
			dists.push_back(std::sqrt(dx * dx + dy * dy + dz * dz));
		}
	}
	outRadius = std::max(Percentile(dists, 0.95f), 1e-3f);
}

void InitializeSplatScalesFrom3NN(SplatSoA &splats, float minDistSq, float maxDistSq)
{
	const uint32_t n = splats.numSplats;
	if (n == 0)
	{
		return;
	}
	if (n == 1)
	{
		const float logS = 0.5f * std::log(std::clamp(1.0f, minDistSq, maxDistSq));
		splats.scaleX[0] = splats.scaleY[0] = splats.scaleZ[0] = logS;
		return;
	}

	constexpr float kInf = std::numeric_limits<float>::infinity();

	if (n <= 512)
	{
		for (uint32_t i = 0; i < n; ++i)
		{
			std::array<float, 3> best{kInf, kInf, kInf};
			const float          px = splats.posX[i], py = splats.posY[i], pz = splats.posZ[i];
			for (uint32_t j = 0; j < n; ++j)
			{
				if (j == i)
				{
					continue;
				}
				const float dx = splats.posX[j] - px;
				const float dy = splats.posY[j] - py;
				const float dz = splats.posZ[j] - pz;
				InsertBestDist(best, dx * dx + dy * dy + dz * dz);
			}
			uint32_t found = 0;
			float    sum   = 0.0f;
			for (float d2 : best)
			{
				if (std::isfinite(d2))
				{
					sum += d2;
					++found;
				}
			}
			const float meanD2 = found > 0 ? (sum / float(found)) : minDistSq;
			const float logS   = 0.5f * std::log(std::clamp(meanD2, minDistSq, maxDistSq));
			splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = logS;
		}
		return;
	}

	math::vec3 center{};
	float      radius = 1.0f;
	ComputeRobustSceneBounds(splats, center, radius);
	const float cellSize    = std::max((2.0f * radius) / std::cbrt(static_cast<float>(n)), 1e-4f);
	const float invCellSize = 1.0f / cellSize;

	std::unordered_map<uint64_t, uint32_t> head;
	head.reserve(n * 2);
	std::vector<uint32_t> next(n, UINT32_MAX);
	std::vector<int32_t>  cellX(n), cellY(n), cellZ(n);

	for (uint32_t i = 0; i < n; ++i)
	{
		const int32_t ix = static_cast<int32_t>(std::floor((splats.posX[i] - center.x) * invCellSize));
		const int32_t iy = static_cast<int32_t>(std::floor((splats.posY[i] - center.y) * invCellSize));
		const int32_t iz = static_cast<int32_t>(std::floor((splats.posZ[i] - center.z) * invCellSize));
		cellX[i]         = ix;
		cellY[i]         = iy;
		cellZ[i]         = iz;
		const uint64_t h = HashCell(ix, iy, iz);
		auto [it, ins]   = head.emplace(h, i);
		if (!ins)
		{
			next[i]    = it->second;
			it->second = i;
		}
	}

	for (uint32_t i = 0; i < n; ++i)
	{
		std::array<float, 3> best{kInf, kInf, kInf};
		const float          px = splats.posX[i], py = splats.posY[i], pz = splats.posZ[i];
		const int32_t        cx = cellX[i], cy = cellY[i], cz = cellZ[i];

		for (int32_t ring = 0; ring <= 4; ++ring)
		{
			for (int32_t dz = -ring; dz <= ring; ++dz)
			{
				for (int32_t dy = -ring; dy <= ring; ++dy)
				{
					for (int32_t dx = -ring; dx <= ring; ++dx)
					{
						if (ring > 0 && std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) != ring)
						{
							continue;
						}
						const auto it = head.find(HashCell(cx + dx, cy + dy, cz + dz));
						if (it == head.end())
						{
							continue;
						}
						for (uint32_t j = it->second; j != UINT32_MAX; j = next[j])
						{
							if (j == i)
							{
								continue;
							}
							const float ddx = splats.posX[j] - px;
							const float ddy = splats.posY[j] - py;
							const float ddz = splats.posZ[j] - pz;
							InsertBestDist(best, ddx * ddx + ddy * ddy + ddz * ddz);
						}
					}
				}
			}
			const float minOuterDist = static_cast<float>(ring) * cellSize;
			if (std::isfinite(best[2]) && best[2] <= minOuterDist * minOuterDist)
			{
				break;
			}
		}

		if (!std::isfinite(best[2]))
		{
			// Rare outlier fallback: linear scan keeps output deterministic and accurate.
			best = {kInf, kInf, kInf};
			for (uint32_t j = 0; j < n; ++j)
			{
				if (j == i)
				{
					continue;
				}
				const float ddx = splats.posX[j] - px;
				const float ddy = splats.posY[j] - py;
				const float ddz = splats.posZ[j] - pz;
				InsertBestDist(best, ddx * ddx + ddy * ddy + ddz * ddz);
			}
		}

		const float meanD2 = (best[0] + best[1] + best[2]) / 3.0f;
		const float logS   = 0.5f * std::log(std::clamp(meanD2, minDistSq, maxDistSq));
		splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = logS;
	}
}

bool LoadColmapDataset(const std::filesystem::path &datasetDir, ColmapDataset &out,
                       const ColmapLoadOptions &options, std::string *errorOut)
{
	std::filesystem::path sparseDir;
	for (const auto &candidate : {datasetDir / "sparse" / "0", datasetDir / "sparse", datasetDir})
	{
		if (std::filesystem::exists(candidate / "cameras.bin") &&
		    std::filesystem::exists(candidate / "images.bin") &&
		    std::filesystem::exists(candidate / "points3D.bin"))
		{
			sparseDir = candidate;
			break;
		}
	}
	if (sparseDir.empty())
	{
		SetError(errorOut, "could not find COLMAP {cameras,images,points3D}.bin under " + PathToUtf8(datasetDir));
		return false;
	}

	std::unordered_map<uint32_t, ColmapCamera> cameras;
	if (!ParseCamerasBin(sparseDir / "cameras.bin", cameras, errorOut))
	{
		return false;
	}

	SplatSoA sparsePoints;
	if (!ParsePoints3DBin(sparseDir / "points3D.bin", options.applyConvertAxes, sparsePoints, errorOut))
	{
		return false;
	}

	std::vector<uint8_t> imageBytes;
	if (!ReadFileBytes(sparseDir / "images.bin", imageBytes, errorOut))
	{
		return false;
	}
	BinaryReader reader(imageBytes);
	uint64_t     numImages = 0;
	if (!reader.Read(numImages))
	{
		SetError(errorOut, "truncated images.bin header");
		return false;
	}
	if (numImages == 0)
	{
		SetError(errorOut, "images.bin contains zero registered images");
		return false;
	}

	const std::filesystem::path imagesDir = datasetDir / "images";
	std::vector<ColmapImage>    images;
	images.reserve(static_cast<size_t>(numImages));

	uint32_t dstW = options.targetWidth;
	uint32_t dstH = options.targetHeight;

	auto resolveAutoTargetSize = [&](uint32_t srcW, uint32_t srcH) {
		double scale = 1.0;
		if (options.maxDimension > 0)
		{
			const uint32_t maxSide = std::max(srcW, srcH);
			if (maxSide > options.maxDimension)
			{
				scale = std::min(scale, static_cast<double>(options.maxDimension) / static_cast<double>(maxSide));
			}
		}
		if (options.maxTotalImageBytes > 0 && numImages > 0)
		{
			const double fullBytes = static_cast<double>(numImages) * static_cast<double>(srcW) *
			                         static_cast<double>(srcH) * static_cast<double>(sizeof(uint32_t));
			if (fullBytes > static_cast<double>(options.maxTotalImageBytes))
			{
				scale = std::min(scale, std::sqrt(static_cast<double>(options.maxTotalImageBytes) / fullBytes));
			}
		}
		if (scale < 1.0)
		{
			dstW = std::max(2u, static_cast<uint32_t>(std::floor(static_cast<double>(srcW) * scale)) & ~1u);
			dstH = std::max(2u, static_cast<uint32_t>(std::floor(static_cast<double>(srcH) * scale)) & ~1u);
		}
		else
		{
			dstW = srcW;
			dstH = srcH;
		}
	};

	for (uint64_t i = 0; i < numImages; ++i)
	{
		ColmapImage img{};
		double      qvec[4]{};
		double      tvec[3]{};
		uint64_t    numPts2D = 0;
		if (!reader.Read(img.id) ||
		    !reader.Read(qvec[0]) || !reader.Read(qvec[1]) || !reader.Read(qvec[2]) || !reader.Read(qvec[3]) ||
		    !reader.Read(tvec[0]) || !reader.Read(tvec[1]) || !reader.Read(tvec[2]) ||
		    !reader.Read(img.cameraId) || !reader.ReadCString(img.name) || !reader.Read(numPts2D))
		{
			SetError(errorOut, "truncated images.bin entry");
			return false;
		}
		if (!reader.Skip(static_cast<size_t>(numPts2D) * (sizeof(double) * 2 + sizeof(uint64_t))))
		{
			SetError(errorOut, "truncated images.bin keypoints");
			return false;
		}

		const auto camIt = cameras.find(img.cameraId);
		if (camIt == cameras.end())
		{
			SetError(errorOut, "images.bin references unknown camera_id " + std::to_string(img.cameraId));
			return false;
		}
		const ColmapCamera &cam = camIt->second;

		uint32_t imgW = cam.width;
		uint32_t imgH = cam.height;
		if (options.loadImages)
		{
			const std::filesystem::path imgPath = imagesDir / img.name;
			if (!LoadImageRgba8(imgPath, imgW, imgH, img.pixelsRgba8, errorOut))
			{
				return false;
			}
			if (dstW == 0 || dstH == 0)
			{
				resolveAutoTargetSize(imgW, imgH);
			}
			if (imgW != dstW || imgH != dstH)
			{
				img.pixelsRgba8 = ResizeRgba8Bilinear(img.pixelsRgba8, imgW, imgH, dstW, dstH);
			}
		}
		else if (dstW == 0 || dstH == 0)
		{
			resolveAutoTargetSize(cam.width, cam.height);
		}

		BuildRendererCameraFromColmap(cam, qvec, tvec, dstW, dstH, options.nearPlane, options.farPlane,
		                              options.applyConvertAxes, img);
		images.push_back(std::move(img));
	}

	std::sort(images.begin(), images.end(), [](const ColmapImage &a, const ColmapImage &b) {
		return a.id < b.id;
	});

	// Standard 3DGS / InstantGS camera-rig extent (getNerfppNorm): 1.1 * max camera distance from rig center.
	// Prevents far outdoor background/sky points in points3D.bin from inflating lrPos and splitScaleThreshold.
	float sceneExtent = 1.0f;
	if (images.size() >= 2)
	{
		math::vec3 camMean(0.0f);
		for (const ColmapImage &img : images)
		{
			camMean.x += img.cameraPos[0];
			camMean.y += img.cameraPos[1];
			camMean.z += img.cameraPos[2];
		}
		camMean /= static_cast<float>(images.size());

		float maxCamDist = 0.0f;
		for (const ColmapImage &img : images)
		{
			const float dx = img.cameraPos[0] - camMean.x;
			const float dy = img.cameraPos[1] - camMean.y;
			const float dz = img.cameraPos[2] - camMean.z;
			maxCamDist     = std::max(maxCamDist, std::sqrt(dx * dx + dy * dy + dz * dz));
		}
		sceneExtent = std::max(maxCamDist * 1.1f, 0.5f);
	}
	else
	{
		math::vec3 center{};
		float      radius = 1.0f;
		ComputeRobustSceneBounds(sparsePoints, center, radius);
		sceneExtent = std::max(radius, 0.5f);
	}

	out.images       = std::move(images);
	out.sparsePoints = std::move(sparsePoints);
	out.width        = dstW;
	out.height       = dstH;
	out.sceneExtent  = sceneExtent;
	return true;
}

}        // namespace msplat::engine
