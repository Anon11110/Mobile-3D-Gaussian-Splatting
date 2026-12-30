#include "compute_raster.h"
#include "splat_precompute.h"
#include "test_support.h"

#include <cmath>

// Wave P0 contract check — Track P1 adds full foveation, PPW knobs, 3-pass sort, RGBA8 output, and GPU counter tests.
ROJO_TEST(ppw_compute_contract)
{
	msplat::rojo::SplatFrame frame{};
	ROJO_ASSERT(std::abs(frame.ellipseTightness - 1.0f) < 1e-6f);
	ROJO_ASSERT(std::abs(frame.transmittanceStop - (1.0f / 255.0f)) < 1e-6f);
	ROJO_ASSERT(frame.foveaInnerRadius == 0.0f && frame.foveaOuterRadius == 0.0f);
	ROJO_ASSERT(frame.foveationFlags == 0u);

	msplat::rojo::ComputeRasterStats stats{};
	ROJO_ASSERT(!stats.valid);
	ROJO_ASSERT_EQ(msplat::rojo::ComputeRaster::DepthBits(1800u, 32u), 21u);
	ROJO_ASSERT_EQ(msplat::rojo::ComputeRaster::DepthBits(1800u, 24u), 13u);
	ROJO_ASSERT_EQ(msplat::rojo::ComputeRaster::DepthBits(4080u, 24u), 12u);
	return true;
}
