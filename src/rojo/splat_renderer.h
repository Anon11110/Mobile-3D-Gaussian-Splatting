#pragma once

#include "radix_sorter.h"
#include "splat_precompute.h"
#include "splat_raster.h"
#include <cstdint>
#include <msplat/core/math/math.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// The frame settings of the current renderer for a target of `extent` pixels. The other arguments are
// app::Camera's GetViewMatrix(), GetProjectionMatrix() and GetPosition(). The projection is used as it is:
// with a negative projection[1][1], as the camera's is, world +y points down in the image.
SplatFrame MakeSplatFrame(const math::mat4 &view, const math::mat4 &projection, const math::vec3 &cameraPos, rojoRHI::Extent2D extent);

// Records the splats of a frame: precompute, sort and draw, with the barriers between them.
class SplatRenderer
{
  public:
	static rojoRHI::Result<SplatRenderer> Create(rojoRHI::Device &device, uint32_t maxSplats, rojoRHI::Format colorFormat);
	void                                  Destroy(rojoRHI::Device &device);

	// Culls, projects and sorts. Call on a graphics list, outside a render pass. inputs.count is at most
	// maxSplats and SplatPrecompute::MaxSplats(device, inputs.shDegree). The caller makes the inputs visible
	// to compute shader reads. The call orders itself after earlier frames on the queue, including their draws
	// and their copies out of the buffers below.
	void Prepare(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame);

	// Draws what the last Prepare found. Call once Prepare is recorded, inside a render pass, after setting its
	// viewport and scissor. The caller's barrier for the attachment covers colour reads and writes.
	void Draw(rojoRHI::Device &device, rojoRHI::CommandList &list);

	// What Prepare wrote, for reading back: the number of visible splats, their RasterSplat indices farthest
	// first, and the RasterSplat records. All are last written by compute shaders, and the caller adds the
	// barrier to its own reads.
	rojoRHI::Buffer VisibleCount() const
	{
		return m_sorter.Count();
	}
	rojoRHI::Buffer SortedValues() const
	{
		return m_sorter.SortedValues();
	}
	rojoRHI::Buffer RasterSplats() const
	{
		return m_precompute.RasterSplats();
	}

  private:
	SplatPrecompute m_precompute;
	RadixSorter     m_sorter;
	SplatRaster     m_raster;
};

}        // namespace msplat::rojo
