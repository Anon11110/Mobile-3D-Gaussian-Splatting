#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace msplat::rojo
{

// IEEE-754 binary16 conversion helpers matching GLSL/Slang packHalf2x16 and unpackHalf2x16ToFloat.
inline uint16_t FloatToHalfNearest(float value)
{
	const uint32_t bits = std::bit_cast<uint32_t>(value);
	const uint32_t sign = (bits >> 16) & 0x8000u;
	const uint32_t abs  = bits & 0x7FFFFFFFu;
	if (abs >= 0x47800000u)
	{
		return static_cast<uint16_t>(sign | (abs > 0x7F800000u ? 0x7E00u : 0x7BFFu));
	}
	if (abs < 0x38800000u)
	{
		if (abs < 0x33000000u)
		{
			return static_cast<uint16_t>(sign);
		}
		const uint32_t exp     = abs >> 23;
		const uint32_t mant    = (abs & 0x7FFFFFu) | 0x800000u;
		const uint32_t shift   = 126u - exp;
		const uint32_t halfBit = 1u << (shift - 1u);
		const uint32_t frac    = mant & ((1u << shift) - 1u);
		uint32_t       res     = mant >> shift;
		if (frac > halfBit || (frac == halfBit && (res & 1u) != 0u))
		{
			++res;
		}
		return static_cast<uint16_t>(sign | res);
	}
	const uint32_t hExp = (abs >> 23) - 112u;
	const uint32_t mant = abs & 0x7FFFFFu;
	uint32_t       res  = (hExp << 10) | (mant >> 13);
	const uint32_t rem  = mant & 0x1FFFu;
	if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u))
	{
		++res;
	}
	if (res >= 0x7C00u)
	{
		res = 0x7BFFu;
	}
	return static_cast<uint16_t>(sign | res);
}

inline float HalfToFloat(uint16_t half)
{
	const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
	const uint32_t exp  = (half >> 10) & 0x1Fu;
	const uint32_t mant = half & 0x3FFu;
	if (exp == 0u)
	{
		if (mant == 0u)
		{
			return std::bit_cast<float>(sign);
		}
		const float value = static_cast<float>(mant) * (1.0f / 16777216.0f);
		return sign != 0u ? -value : value;
	}
	if (exp == 31u)
	{
		return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
	}
	return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint32_t PackHalf2x16(float a, float b)
{
	return static_cast<uint32_t>(FloatToHalfNearest(a)) | (static_cast<uint32_t>(FloatToHalfNearest(b)) << 16);
}

inline std::array<float, 2> UnpackHalf2x16(uint32_t packed)
{
	return {HalfToFloat(static_cast<uint16_t>(packed & 0xFFFFu)), HalfToFloat(static_cast<uint16_t>(packed >> 16))};
}

// Mirrors RasterSplat in shaders/slang/SplatTypes.slang.
struct RasterSplat
{
	float    centerClip[4];
	uint32_t ndcBasis12[2];
	uint32_t colorRGBA[2];

	std::array<float, 2> UnpackBasis1() const
	{
		return UnpackHalf2x16(ndcBasis12[0]);
	}
	std::array<float, 2> UnpackBasis2() const
	{
		return UnpackHalf2x16(ndcBasis12[1]);
	}
	std::array<float, 4> UnpackColor() const
	{
		const std::array<float, 2> rg = UnpackHalf2x16(colorRGBA[0]);
		const std::array<float, 2> ba = UnpackHalf2x16(colorRGBA[1]);
		return {rg[0], rg[1], ba[0], ba[1]};
	}

	static RasterSplat Make(std::array<float, 4> centerClip, std::array<float, 2> basis1, std::array<float, 2> basis2, std::array<float, 4> color)
	{
		return {.centerClip = {centerClip[0], centerClip[1], centerClip[2], centerClip[3]},
		        .ndcBasis12 = {PackHalf2x16(basis1[0], basis1[1]), PackHalf2x16(basis2[0], basis2[1])},
		        .colorRGBA  = {PackHalf2x16(color[0], color[1]), PackHalf2x16(color[2], color[3])}};
	}
};
static_assert(sizeof(RasterSplat) == 32);
static_assert(offsetof(RasterSplat, ndcBasis12) == 16);
static_assert(offsetof(RasterSplat, colorRGBA) == 24);
static_assert(std::is_trivially_copyable_v<RasterSplat>);
static_assert(std::is_standard_layout_v<RasterSplat>);

}        // namespace msplat::rojo
