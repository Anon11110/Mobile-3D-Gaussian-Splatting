#include "depth_occluder.h"
#include "test_support.h"

#include <cmath>

// Wave P0 contract check — Track P2 adds Hi-Z linear max-depth, AR depth occlusion, and TBDR TransmittanceRaster tests.
ROJO_TEST(ppw_tbdr_depth_unproject_contract)
{
	// Standard right-handed [0, 1] perspective projection (near=0.1, far=100.0)
	const float        nearZ = 0.1f;
	const float        farZ  = 100.0f;
	msplat::math::mat4 proj(0.0f);
	proj[0][0] = 1.0f;
	proj[1][1] = 1.0f;
	proj[2][2] = -farZ / (farZ - nearZ);
	proj[2][3] = -1.0f;
	proj[3][2] = -(farZ * nearZ) / (farZ - nearZ);
	proj[3][3] = 0.0f;

	const auto u         = msplat::rojo::DepthOccluder::DepthUnproject(proj);
	auto       unproject = [&](float ndcZ) { return (u[0] - ndcZ * u[1]) / (u[2] - ndcZ * u[3]); };
	ROJO_ASSERT(std::abs(unproject(0.0f) - nearZ) < 1e-5f);
	ROJO_ASSERT(std::abs(unproject(1.0f) - farZ) < 1e-3f);
	return true;
}
