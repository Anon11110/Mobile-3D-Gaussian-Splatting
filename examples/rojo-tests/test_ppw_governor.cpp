#include "mobile_ppw.h"
#include "test_support.h"

#include <cstring>

// Wave P0 contract check — Track P3 adds hysteresis governor, thermal throttling, DRAM/mJ energy, and flat-surfel tests.
ROJO_TEST(ppw_governor_contract)
{
	ROJO_ASSERT(std::strcmp(msplat::rojo::MobilePpwPresetName(msplat::rojo::MobilePpwPreset::Ultra), "Ultra") == 0);
	ROJO_ASSERT(std::strcmp(msplat::rojo::MobilePpwPresetName(msplat::rojo::MobilePpwPreset::MaxPpw), "Max-PPW") == 0);
	ROJO_ASSERT(std::strcmp(msplat::profiling::ThermalStateName(msplat::profiling::ThermalState::Nominal), "Nominal") == 0);

	const auto balanced = msplat::rojo::TuningForPreset(msplat::rojo::MobilePpwPreset::Balanced);
	ROJO_ASSERT(balanced.foveationEnabled);
	ROJO_ASSERT(balanced.foveaInnerRadius > 0.0f && balanced.foveaOuterRadius > balanced.foveaInnerRadius);
	ROJO_ASSERT(balanced.ellipseTightness < 1.0f && balanced.ellipseTightness > 0.0f);
	return true;
}
