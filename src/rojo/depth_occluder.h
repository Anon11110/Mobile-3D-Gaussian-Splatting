#pragma once

#include "compute_raster.h"
#include <array>
#include <cstdint>
#include <msplat/core/math/math.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// Hybrid AR opaque-mesh depth prepass, 32x16 super-tile Hi-Z linear max-depth reduction, and zero-overdraw
// opaque shading pass feeding ComputeRaster early splat culling and per-pixel depth termination.
class DepthOccluder
{
  public:
	static rojoRHI::Result<DepthOccluder> Create(rojoRHI::Device &device, rojoRHI::Format colorFormat);
	void                                  Destroy(rojoRHI::Device &device);

	rojoRHI::Result<void> Resize(rojoRHI::Device &device, rojoRHI::Extent2D extent);

	// Projection-agnostic unproject coefficients {P[3][2], P[3][3], P[2][2], P[2][3]} so any perspective or
	// reverse-Z depth buffer maps exact NDC depth d to linear view depth z = (u[0] - d * u[1]) / (u[2] - d * u[3]).
	static std::array<float, 4> DepthUnproject(const math::mat4 &projection)
	{
		return {projection[3][2], projection[3][3], projection[2][2], projection[2][3]};
	}

	// Pass 1 (outside render pass): depth-only opaque prepass into D32Float + 32x16 Hi-Z tileMaxLinearDepth compute.
	// Leaves depthTexture in Layout::DepthStencilRead and tileMaxDepth readable by ComputeRaster::Preprocess.
	void RecordDepthAndHiZ(rojoRHI::Device &device, rojoRHI::CommandList &list, const math::mat4 &view,
	                       const math::mat4 &projection, float timeSeconds = 0.0f);

	// Transitions depthTexture from ComputeShader DepthStencilRead back to DepthStencilWrite for the unified color pass.
	void TransitionDepthForShading(rojoRHI::CommandList &list);

	// Inside the unified color+depth render pass: shades the procedural AR occluder with CompareOp::Equal (0 overdraw).
	void RecordOpaqueShade(rojoRHI::Device &device, rojoRHI::CommandList &list, const math::mat4 &view,
	                       const math::mat4 &projection, float timeSeconds = 0.0f);

	ComputeRasterDepthInput DepthInput(const math::mat4 &projection) const;

	rojoRHI::Texture DepthTexture() const
	{
		return m_depthTexture;
	}
	rojoRHI::ViewIndex DepthView() const
	{
		return m_depthView;
	}
	rojoRHI::Buffer TileMaxDepth() const
	{
		return m_tileMaxDepth;
	}
	uint64_t GpuMemoryBytes() const
	{
		return m_meshBytes + m_targetBytes;
	}
	bool Ready() const
	{
		return m_extent.width != 0 && m_extent.height != 0;
	}

  private:
	void DestroyTarget(rojoRHI::Device &device);

	rojoRHI::Pipeline  m_depthPipeline;
	rojoRHI::Pipeline  m_shadePipeline;
	rojoRHI::Pipeline  m_hizPipeline;
	rojoRHI::Buffer    m_vertexBuffer;
	rojoRHI::Buffer    m_indexBuffer;
	uint32_t           m_indexCount = 0;
	rojoRHI::Extent2D  m_extent{};
	rojoRHI::Texture   m_depthTexture;
	rojoRHI::ViewIndex m_depthView{};
	rojoRHI::Buffer    m_tileMaxDepth;
	uint64_t           m_meshBytes   = 0;
	uint64_t           m_targetBytes = 0;
};

}        // namespace msplat::rojo
