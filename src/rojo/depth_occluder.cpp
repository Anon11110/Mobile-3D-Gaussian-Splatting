#include "depth_occluder.h"

namespace msplat::rojo
{

using namespace rojoRHI;

// Wave P0 stub — Track P2 implements procedural AR occluder mesh, depth-only prepass, 32x16 Hi-Z reduction, and shade pass.
Result<DepthOccluder> DepthOccluder::Create(Device &, Format)
{
	return DepthOccluder{};
}

void DepthOccluder::Destroy(Device &device)
{
	DestroyTarget(device);
}

void DepthOccluder::DestroyTarget(Device &)
{
	m_extent      = {};
	m_targetBytes = 0;
}

Result<void> DepthOccluder::Resize(Device &, Extent2D extent)
{
	m_extent = extent;
	return {};
}

void DepthOccluder::RecordDepthAndHiZ(Device &, CommandList &, const math::mat4 &, const math::mat4 &, float)
{
}

void DepthOccluder::TransitionDepthForShading(CommandList &)
{
}

void DepthOccluder::RecordOpaqueShade(Device &, CommandList &, const math::mat4 &, const math::mat4 &, float)
{
}

ComputeRasterDepthInput DepthOccluder::DepthInput(const math::mat4 &projection) const
{
	ComputeRasterDepthInput input{};
	const auto              unproject = DepthUnproject(projection);
	for (uint32_t i = 0; i < 4; ++i)
	{
		input.depthUnproject[i] = unproject[i];
	}
	input.depthTexture = m_depthTexture;
	input.depthView    = m_depthView;
	input.tileMaxDepth = m_tileMaxDepth;
	input.enabled      = m_depthTexture.bits != 0 && m_tileMaxDepth.bits != 0;
	return input;
}

}        // namespace msplat::rojo
