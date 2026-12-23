#pragma once

#include <cstddef>

namespace msplat::rojo
{

// Mirrors RasterSplat in shaders/slang/SplatTypes.slang.
struct RasterSplat
{
	float centerClip[4];
	float ndcBasis1[2];
	float ndcBasis2[2];
	float color[4];
};
static_assert(sizeof(RasterSplat) == 48);
static_assert(offsetof(RasterSplat, color) == 32);

}        // namespace msplat::rojo
