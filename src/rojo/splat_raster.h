#pragma once

#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// Draws visible splats as alpha-blended elliptical quads into one colour attachment.
class SplatRaster
{
  public:
	static rojoRHI::Result<SplatRaster> Create(rojoRHI::Device &device, rojoRHI::Format colorFormat);
	void                                Destroy(rojoRHI::Device &device);

	// Records one indirect draw. Call inside a render pass, after setting its viewport and scissor.
	// `sortedIndices`: uint indices into the RasterSplat records in `rasterSplats`, farthest first.
	// `drawArgs`: one DrawIndexedIndirectArgs with indexCount 4 and one instance per splat, in a buffer with
	// BufferUsage::IndirectArgs.
	// Clip space is RojoRHI's (+y up) and centerClip passes through unchanged, so the projection decides which
	// way up the picture is.
	//
	// Before the pass, the caller makes the indices and records visible to VertexShader shader reads and the
	// draw arguments to IndirectArgs. Blending reads the attachment, so the attachment's barrier covers colour
	// reads and writes. The caller also orders the next writes of the three buffers, such as the next frame's,
	// after these reads. The pass declares its shader reads to the validation tracker.
	void Draw(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Buffer sortedIndices, rojoRHI::Buffer rasterSplats, rojoRHI::Buffer drawArgs);

	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}

  private:
	rojoRHI::Pipeline m_pipeline;
	rojoRHI::Buffer   m_quadIndices;
	uint64_t          m_gpuBytes = 0;
};

}        // namespace msplat::rojo
