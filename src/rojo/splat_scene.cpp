#include "splat_scene.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <format>
#include <limits>
#include <msplat/core/parallel.h>
#include <msplat/engine/splat/splat_loader.h>
#include <msplat/engine/splat/splat_math.h>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t kMaxShCoeffsPerChannel = 15;
constexpr uint32_t kMortonAxisBits        = 21;
constexpr uint32_t kMortonMaxCoord        = (1u << kMortonAxisBits) - 1u;
constexpr int32_t  kMxInt8MinExp          = -126;
constexpr int32_t  kMxInt8MaxExp          = 120;                      // Guarantees 127 * 2^e < FLT_MAX
constexpr double   kQuatPackScale         = 722.6631303726516;        // sqrt(2.0) * 511.0
constexpr double   kQuatInvScale          = 1.0 / kQuatPackScale;

// Low 16 bits = half(a), high 16 bits = half(b)
uint32_t PackHalf2x16(float a, float b)
{
	return static_cast<uint32_t>(FloatToHalf(a)) | (static_cast<uint32_t>(FloatToHalf(b)) << 16);
}

// Spreads the low 21 bits of `x` into bit positions 0, 3, 6, ..., 60.
constexpr uint64_t SplitBy3(uint32_t x)
{
	uint64_t v = x & kMortonMaxCoord;
	v          = (v | (v << 32)) & 0x001F00000000FFFFull;
	v          = (v | (v << 16)) & 0x001F0000FF0000FFull;
	v          = (v | (v << 8)) & 0x100F00F00F00F00Full;
	v          = (v | (v << 4)) & 0x10C30C30C30C30C3ull;
	v          = (v | (v << 2)) & 0x1249249249249249ull;
	return v;
}

uint64_t MortonCode63(double x, double y, double z, const std::array<double, 3> &lo, const std::array<double, 3> &invExtent)
{
	const auto quantize = [](double value, double origin, double scale) -> uint32_t {
		if (scale == 0.0)
		{
			return 0u;
		}
		const double normalized = std::clamp((value - origin) * scale, 0.0, 1.0);
		return std::min(static_cast<uint32_t>(normalized * static_cast<double>(kMortonMaxCoord)), kMortonMaxCoord);
	};
	return SplitBy3(quantize(x, lo[0], invExtent[0])) | (SplitBy3(quantize(y, lo[1], invExtent[1])) << 1) | (SplitBy3(quantize(z, lo[2], invExtent[2])) << 2);
}

// Computes the per-model source-index permutation (length `splats.numSplats`). Models below kMortonMinSplats
// keep input order; degenerate axes map cleanly to 0; non-finite positions sink to the end.
void ComputeModelOrder(const engine::SplatSoA &splats, std::span<uint32_t> outOrder)
{
	const uint32_t count = splats.numSplats;
	if (count < kMortonMinSplats)
	{
		std::iota(outOrder.begin(), outOrder.end(), 0u);
		return;
	}

	std::array<double, 3> lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
	std::array<double, 3> hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
	bool                  hasFinite = false;
	for (uint32_t i = 0; i < count; ++i)
	{
		const float x = splats.posX[i];
		const float y = splats.posY[i];
		const float z = splats.posZ[i];
		if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
		{
			hasFinite = true;
			lo[0]     = std::min(lo[0], double(x));
			lo[1]     = std::min(lo[1], double(y));
			lo[2]     = std::min(lo[2], double(z));
			hi[0]     = std::max(hi[0], double(x));
			hi[1]     = std::max(hi[1], double(y));
			hi[2]     = std::max(hi[2], double(z));
		}
	}
	if (!hasFinite)
	{
		std::iota(outOrder.begin(), outOrder.end(), 0u);
		return;
	}

	std::array<double, 3> invExtent{};
	for (size_t axis = 0; axis < 3; ++axis)
	{
		const double extent = hi[axis] - lo[axis];
		invExtent[axis]     = (extent > 1e-12 && std::isfinite(extent)) ? (1.0 / extent) : 0.0;
	}

	std::vector<std::pair<uint64_t, uint32_t>> keys(count);
	core::ParallelFor(size_t(count), [&](size_t begin, size_t end) {
		for (size_t i = begin; i < end; ++i)
		{
			const float x = splats.posX[i];
			const float y = splats.posY[i];
			const float z = splats.posZ[i];
			if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
			{
				keys[i] = {MortonCode63(x, y, z, lo, invExtent), static_cast<uint32_t>(i)};
			}
			else
			{
				keys[i] = {UINT64_MAX, static_cast<uint32_t>(i)};
			}
		}
	});
	core::ParallelSort(keys.begin(), keys.end());
	for (uint32_t i = 0; i < count; ++i)
	{
		outOrder[i] = keys[i].second;
	}
}

int8_t UnpackSignedByte(uint32_t word, uint32_t byteIndex)
{
	return static_cast<int8_t>((word >> (byteIndex * 8u)) & 0xFFu);
}

}        // namespace

// FloatToHalf rounds towards zero, gives a signed zero below the normal range of a half, and preserves quiet NaN.
uint16_t FloatToHalf(float value)
{
	uint32_t f;
	std::memcpy(&f, &value, sizeof(f));

	const uint32_t sign = (f >> 31) & 1u;
	const uint32_t bits = (f >> 23) & 0xFFu;
	const uint32_t mant = f & 0x7FFFFFu;

	if (bits == 0xFFu && mant != 0u)
	{
		return 0x7E00u;        // Quiet NaN
	}
	const int32_t exp = static_cast<int32_t>(bits) - 127;
	if (exp > 15)
	{
		return static_cast<uint16_t>((sign << 15) | 0x7BFFu);        // Max finite half
	}
	if (exp < -14)
	{
		return static_cast<uint16_t>(sign << 15);
	}

	return static_cast<uint16_t>((sign << 15) | ((exp + 15) << 10) | (mant >> 13));
}

uint32_t PackOpacityMesh(float opacity, uint32_t meshIndex)
{
	return static_cast<uint32_t>(FloatToHalf(opacity)) | ((meshIndex & 0xFFFFu) << 16);
}

uint32_t PackQuatSmallestThree(const math::vec4 &rotation)
{
	const float c[4]    = {rotation.x, rotation.y, rotation.z, rotation.w};
	uint32_t    largest = 0;
	float       maxAbs  = std::abs(c[0]);
	for (uint32_t i = 1; i < 4; ++i)
	{
		const float a = std::abs(c[i]);
		if (a > maxAbs)
		{
			maxAbs  = a;
			largest = i;
		}
	}

	const double sign   = c[largest] < 0.0f ? -1.0 : 1.0;
	uint32_t     packed = largest << 30;
	uint32_t     shift  = 0;
	for (uint32_t i = 0; i < 4; ++i)
	{
		if (i == largest)
		{
			continue;
		}
		const int32_t q = std::clamp(static_cast<int32_t>(std::lround(double(c[i]) * sign * kQuatPackScale)), -511, 511);
		packed |= static_cast<uint32_t>(q + 511) << shift;
		shift += 10;
	}
	return packed;
}

math::vec4 UnpackQuatSmallestThree(uint32_t packed)
{
	const uint32_t largest = packed >> 30;
	const float    a       = static_cast<float>(static_cast<double>(static_cast<int32_t>(packed & 0x3FFu) - 511) * kQuatInvScale);
	const float    b       = static_cast<float>(static_cast<double>(static_cast<int32_t>((packed >> 10) & 0x3FFu) - 511) * kQuatInvScale);
	const float    c       = static_cast<float>(static_cast<double>(static_cast<int32_t>((packed >> 20) & 0x3FFu) - 511) * kQuatInvScale);
	const float    d       = std::sqrt(std::max(0.0f, 1.0f - (a * a + b * b + c * c)));
	switch (largest)
	{
		case 0:
			return math::vec4(d, a, b, c);
		case 1:
			return math::vec4(a, d, b, c);
		case 2:
			return math::vec4(a, b, d, c);
		default:
			return math::vec4(a, b, c, d);
	}
}

PackedQuatScale PackQuatScale(const math::vec3 &scale, const math::vec4 &rotation)
{
	const double lenSq = double(rotation.x) * rotation.x + double(rotation.y) * rotation.y +
	                     double(rotation.z) * rotation.z + double(rotation.w) * rotation.w;
	if (!std::isfinite(lenSq) || !(lenSq > 0.0))
	{
		return {.scaleX = std::numeric_limits<float>::quiet_NaN(),
		        .scaleY = scale.y,
		        .scaleZ = scale.z,
		        .quat   = PackQuatSmallestThree(math::vec4(0.0f, 0.0f, 0.0f, 1.0f))};
	}
	const double     invLen = 1.0 / std::sqrt(lenSq);
	const math::vec4 unit(static_cast<float>(rotation.x * invLen),
	                      static_cast<float>(rotation.y * invLen),
	                      static_cast<float>(rotation.z * invLen),
	                      static_cast<float>(rotation.w * invLen));
	return {.scaleX = scale.x,
	        .scaleY = scale.y,
	        .scaleZ = scale.z,
	        .quat   = PackQuatSmallestThree(unit)};
}

void PackShRestMxInt8Block(std::span<const float> rowMajorValues, uint32_t shDegree, std::span<uint32_t> dst)
{
	const uint32_t clampedDegree = std::min(shDegree, 3u);
	const uint32_t numRows       = ShRestRowCount(clampedDegree);
	const uint32_t blockWords    = ShRestBlockWords(clampedDegree);
	if (numRows == 0 || dst.size() < blockWords)
	{
		return;
	}
	std::fill(dst.begin(), dst.begin() + blockWords, 0u);

	const size_t expBase = size_t(numRows) * kShRowWords;
	for (uint32_t row = 0; row < numRows; ++row)
	{
		const float *values = rowMajorValues.data() + size_t(row) * kShBlockSplats;
		double       maxAbs = 0.0;
		for (uint32_t lane = 0; lane < kShBlockSplats; ++lane)
		{
			const float v = values[lane];
			if (std::isfinite(v))
			{
				maxAbs = std::max(maxAbs, std::abs(double(v)));
			}
		}
		if (maxAbs == 0.0)
		{
			continue;
		}

		int32_t exponent = static_cast<int32_t>(std::ceil(std::log2(maxAbs / 127.0)));
		// Guard exact boundary rounding so 127 * 2^exponent >= maxAbs whenever in normal exponent range.
		if (std::ldexp(127.0, exponent) < maxAbs)
		{
			++exponent;
		}
		exponent = std::clamp(exponent, kMxInt8MinExp, kMxInt8MaxExp);

		const double invScale = std::ldexp(1.0, -exponent);
		uint32_t    *rowDst   = dst.data() + size_t(row) * kShRowWords;
		for (uint32_t w = 0; w < kShRowWords; ++w)
		{
			uint32_t word = 0;
			for (uint32_t b = 0; b < 4; ++b)
			{
				const float raw = values[w * 4 + b];
				int32_t     q   = 0;
				if (std::isfinite(raw))
				{
					const double scaled = std::clamp(double(raw) * invScale, -127.0, 127.0);
					q                   = static_cast<int32_t>(std::lround(scaled));
				}
				else if (std::isinf(raw))
				{
					q = raw > 0.0f ? 127 : -127;
				}
				word |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8u);
			}
			rowDst[w] = word;
		}

		const uint32_t expWord = row >> 2;
		const uint32_t expByte = row & 3u;
		dst[expBase + expWord] |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(exponent))) << (expByte * 8u);
	}
}

std::vector<uint32_t> PackShRestMxInt8(std::span<const float> fRest, uint32_t splatCount, uint32_t coeffsPerSplat, uint32_t shDegree)
{
	const uint32_t clampedDegree = std::min(shDegree, 3u);
	const uint32_t numRows       = ShRestRowCount(clampedDegree);
	if (numRows == 0 || splatCount == 0)
	{
		return {};
	}

	const uint32_t        numCoeffs   = numRows / 3u;
	const uint32_t        perChannel  = coeffsPerSplat / 3u;
	const uint32_t        blockWords  = ShRestBlockWords(clampedDegree);
	const uint32_t        totalBlocks = (splatCount + kShBlockSplats - 1u) / kShBlockSplats;
	std::vector<uint32_t> packed(size_t(totalBlocks) * blockWords, 0u);

	core::ParallelFor(size_t(totalBlocks), [&](size_t begin, size_t end) {
		std::array<float, kMaxShCoeffsPerChannel * 3 * kShBlockSplats> blockValues{};
		const size_t                                                   usedValues = size_t(numRows) * kShBlockSplats;
		for (size_t block = begin; block < end; ++block)
		{
			std::fill(blockValues.begin(), blockValues.begin() + usedValues, 0.0f);
			const uint32_t blockFirst = static_cast<uint32_t>(block) * kShBlockSplats;
			const uint32_t laneCount  = std::min(kShBlockSplats, splatCount - blockFirst);
			const uint32_t copyCoeffs = std::min(numCoeffs, perChannel);
			for (uint32_t lane = 0; lane < laneCount; ++lane)
			{
				const size_t base = size_t(blockFirst + lane) * coeffsPerSplat;
				for (uint32_t coeff = 0; coeff < copyCoeffs; ++coeff)
				{
					for (uint32_t channel = 0; channel < 3; ++channel)
					{
						blockValues[size_t(coeff * 3u + channel) * kShBlockSplats + lane] = fRest[base + size_t(channel) * perChannel + coeff];
					}
				}
			}
			PackShRestMxInt8Block(std::span(blockValues.data(), usedValues), clampedDegree, std::span(packed).subspan(block * blockWords, blockWords));
		}
	});
	return packed;
}

float UnpackShRestMxInt8(std::span<const uint32_t> shRest, uint32_t shDegree, uint32_t splatIndex, uint32_t coeff, uint32_t channel)
{
	const uint32_t clampedDegree = std::min(shDegree, 3u);
	const uint32_t numRows       = ShRestRowCount(clampedDegree);
	const uint32_t row           = coeff * 3u + channel;
	if (row >= numRows)
	{
		return 0.0f;
	}

	const uint32_t blockWords = ShRestBlockWords(clampedDegree);
	const uint32_t block      = splatIndex >> 5;
	const uint32_t lane       = splatIndex & 31u;
	const size_t   blockBase  = size_t(block) * blockWords;
	const size_t   expBase    = blockBase + size_t(numRows) * kShRowWords;

	const int8_t q        = UnpackSignedByte(shRest[blockBase + size_t(row) * kShRowWords + (lane >> 2)], lane & 3u);
	const int8_t exponent = UnpackSignedByte(shRest[expBase + (row >> 2)], row & 3u);
	return std::ldexp(static_cast<float>(q), static_cast<int>(exponent));
}

PackedSplats PackSplats(std::span<const SplatModel> models)
{
	size_t   count    = 0;
	uint32_t shDegree = 0;
	for (const SplatModel &model : models)
	{
		count += model.splats->numSplats;
		if (model.splats->shCoeffsPerSplat > 0)
		{
			shDegree = std::max(shDegree, std::min(model.splats->shDegree, 3u));
		}
	}

	PackedSplats packed;
	packed.positions.resize(count);
	packed.quatScale.resize(count);
	packed.colors.resize(count * 2);
	packed.sourceIndices.resize(count);
	packed.modelMatrices.reserve(models.size() * 16);
	packed.shDegree = shDegree;

	uint32_t first = 0;
	for (uint32_t mesh = 0; mesh < models.size(); ++mesh)
	{
		const engine::SplatSoA &splats = *models[mesh].splats;
		const float *const      matrix = &models[mesh].matrix[0][0];
		packed.modelMatrices.insert(packed.modelMatrices.end(), matrix, matrix + 16);

		ComputeModelOrder(splats, std::span(packed.sourceIndices).subspan(first, splats.numSplats));

		core::ParallelFor(size_t(splats.numSplats), [&](size_t begin, size_t end) {
			for (size_t i = begin; i < end; ++i)
			{
				const size_t   dst     = size_t(first) + i;
				const uint32_t src     = packed.sourceIndices[dst];
				const float    opacity = engine::TransformOpacity(splats.opacity[src]);

				packed.positions[dst] = {
				    .x           = splats.posX[src],
				    .y           = splats.posY[src],
				    .z           = splats.posZ[src],
				    .opacityMesh = PackOpacityMesh(opacity, mesh),
				};

				const math::vec3 scale = engine::TransformScale({splats.scaleX[src], splats.scaleY[src], splats.scaleZ[src]});
				// The file's rot_0 to rot_3 are (w, x, y, z)
				const math::vec4 rotation(splats.rotY[src], splats.rotZ[src], splats.rotW[src], splats.rotX[src]);
				packed.quatScale[dst] = PackQuatScale(scale, rotation);

				const math::vec3 rgb       = engine::ComputeSHDegree0Color(splats.fDc0[src], splats.fDc1[src], splats.fDc2[src]);
				packed.colors[dst * 2 + 0] = PackHalf2x16(rgb.x, rgb.y);
				packed.colors[dst * 2 + 1] = PackHalf2x16(rgb.z, opacity);
			}
		});

		first += splats.numSplats;
	}

	if (shDegree > 0 && count > 0)
	{
		const uint32_t numRows     = ShRestRowCount(shDegree);
		const uint32_t numCoeffs   = numRows / 3u;
		const uint32_t blockWords  = ShRestBlockWords(shDegree);
		const uint32_t totalBlocks = (static_cast<uint32_t>(count) + kShBlockSplats - 1u) / kShBlockSplats;
		packed.shRest.assign(size_t(totalBlocks) * blockWords, 0u);

		core::ParallelFor(size_t(totalBlocks), [&](size_t begin, size_t end) {
			std::array<float, kMaxShCoeffsPerChannel * 3 * kShBlockSplats> blockValues{};
			const size_t                                                   usedValues = size_t(numRows) * kShBlockSplats;
			for (size_t block = begin; block < end; ++block)
			{
				std::fill(blockValues.begin(), blockValues.begin() + usedValues, 0.0f);
				const uint32_t blockFirst = static_cast<uint32_t>(block) * kShBlockSplats;
				const uint32_t laneCount  = std::min(kShBlockSplats, static_cast<uint32_t>(count) - blockFirst);
				for (uint32_t lane = 0; lane < laneCount; ++lane)
				{
					const uint32_t          global     = blockFirst + lane;
					const uint32_t          mesh       = packed.positions[global].opacityMesh >> 16;
					const engine::SplatSoA &splats     = *models[mesh].splats;
					const uint32_t          perSplat   = splats.shCoeffsPerSplat;
					const uint32_t          perChannel = perSplat / 3u;
					const uint32_t          copyCoeffs = std::min(numCoeffs, perChannel);
					if (copyCoeffs == 0)
					{
						continue;
					}
					const uint32_t src  = packed.sourceIndices[global];
					const size_t   base = size_t(src) * perSplat;
					for (uint32_t coeff = 0; coeff < copyCoeffs; ++coeff)
					{
						for (uint32_t channel = 0; channel < 3; ++channel)
						{
							blockValues[size_t(coeff * 3u + channel) * kShBlockSplats + lane] = splats.fRest[base + size_t(channel) * perChannel + coeff];
						}
					}
				}
				PackShRestMxInt8Block(std::span(blockValues.data(), usedValues), shDegree, std::span(packed.shRest).subspan(block * blockWords, blockWords));
			}
		});
	}
	return packed;
}

PackedSplats PackSplats(const engine::SplatSoA &splats, const math::mat4 &model)
{
	const SplatModel one{&splats, model};
	return PackSplats(std::span(&one, 1));
}

void ConvertAxes(engine::SplatSoA &splats)
{
	// Mirrors the z axis. rot_1 and rot_2 are the quaternion's x and y.
	for (uint32_t i = 0; i < splats.numSplats; ++i)
	{
		splats.posZ[i] = -splats.posZ[i];
		splats.rotY[i] = -splats.rotY[i];
		splats.rotZ[i] = -splats.rotZ[i];
	}
}

Result<std::shared_ptr<engine::SplatSoA>> LoadSplats(const std::filesystem::path &path)
{
	const auto fail = [&](std::string_view reason) {
		// path.string() throws on Windows for a name outside the ANSI code page; u8string() does not
		const std::u8string utf8 = path.u8string();
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("cannot load {}: {}", std::string(utf8.begin(), utf8.end()), reason)});
	};

	std::shared_ptr<engine::SplatSoA> splats;
	try
	{
		engine::SplatLoader loader;
		splats = loader.Load(path).get();
	}
	catch (const std::exception &exception)
	{
		return fail(exception.what());
	}
	ConvertAxes(*splats);
	return splats;
}

Result<SplatScene> SplatScene::Create(Device &device, const engine::SplatSoA &splats, const math::mat4 &model)
{
	const SplatModel one{&splats, model};
	return Create(device, std::span(&one, 1));
}

Result<SplatScene> SplatScene::Create(Device &device, std::span<const SplatModel> models)
{
	if (models.size() > kMaxModels)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("splat scene: {} models exceed the limit of {}", models.size(), kMaxModels)});
	}

	uint64_t count    = 0;
	uint32_t shDegree = 0;
	for (const SplatModel &model : models)
	{
		if (model.splats->empty())
		{
			return std::unexpected(Error{ErrorCategory::Unsupported, "splat scene: there are no splats"});
		}
		count += model.splats->numSplats;
		shDegree = std::max(shDegree, std::min(model.splats->shDegree, 3u));
	}
	const uint32_t limit = SplatPrecompute::MaxSplats(device, shDegree);
	if (count > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("splat scene: {} splats exceed the device's limit of {} at SH degree {}", count, limit, shDegree)});
	}

	PackedSplats packed = PackSplats(models);

	SplatScene scene;
	scene.m_inputs.count    = static_cast<uint32_t>(count);
	scene.m_inputs.shDegree = packed.shDegree;
	scene.m_modelMatrices   = packed.modelMatrices;
	scene.m_sourceIndices   = std::move(packed.sourceIndices);
	scene.m_positions.resize(count);
	uint32_t first = 0;
	for (uint32_t i = 0; i < models.size(); ++i)
	{
		scene.m_firstSplat.push_back(first);
		scene.SetMatrix(i, *models[i].splats, models[i].matrix);
		first += models[i].splats->numSplats;
	}

	struct Upload
	{
		Addr                      &address;
		std::span<const std::byte> bytes;
		const char                *label;
	};
	const std::array uploads{
	    Upload{scene.m_inputs.positions, std::as_bytes(std::span(packed.positions)), "splat positions"},
	    Upload{scene.m_inputs.quatScale, std::as_bytes(std::span(packed.quatScale)), "splat quat-scale"},
	    Upload{scene.m_inputs.colors, std::as_bytes(std::span(packed.colors)), "splat colours"},
	    Upload{scene.m_inputs.shRest, std::as_bytes(std::span(packed.shRest)), "splat SH"},
	};
	for (size_t i = 0; i < uploads.size(); ++i)
	{
		// Without SH coefficients there is no SH buffer, and its address stays null
		if (uploads[i].bytes.empty())
		{
			continue;
		}
		Result<Buffer> buffer = device.createBuffer({.size = uploads[i].bytes.size(), .label = uploads[i].label}, uploads[i].bytes);
		if (!buffer)
		{
			scene.Destroy(device);
			return std::unexpected(buffer.error());
		}
		scene.m_buffers[i] = *buffer;
		uploads[i].address = device.address(*buffer);
		scene.m_gpuBytes += uploads[i].bytes.size();
	}
	return scene;
}

SplatInputs SplatScene::Inputs(CommandList &list) const
{
	SplatInputs inputs = m_inputs;
	if (!m_modelMatrices.empty())
	{
		inputs.modelMatrices = list.uploadFrameData(std::as_bytes(std::span(m_modelMatrices)));
	}
	return inputs;
}

void SplatScene::SetMatrix(uint32_t model, const engine::SplatSoA &splats, const math::mat4 &matrix)
{
	std::memcpy(&m_modelMatrices[size_t(model) * 16], &matrix[0][0], 16 * sizeof(float));
	const uint32_t first = m_firstSplat[model];
	for (uint32_t i = 0; i < splats.numSplats; ++i)
	{
		const uint32_t   src = m_sourceIndices[first + i];
		const math::vec3 world(matrix * math::vec4(splats.posX[src], splats.posY[src], splats.posZ[src], 1.0f));
		const bool       finite = std::isfinite(world.x) && std::isfinite(world.y) && std::isfinite(world.z);
		m_positions[first + i]  = finite ? world : math::vec3(0.0f);
	}
}

void SplatScene::Destroy(Device &device)
{
	for (Buffer &buffer : m_buffers)
	{
		if (buffer.bits != 0)
		{
			device.destroy(buffer);
			buffer = {};
		}
	}
	m_gpuBytes = 0;
}

}        // namespace msplat::rojo
