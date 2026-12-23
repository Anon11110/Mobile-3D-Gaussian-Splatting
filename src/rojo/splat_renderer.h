#pragma once

#include "compute_raster.h"
#include "radix_sorter.h"
#include "splat_precompute.h"
#include "splat_raster.h"
#include "transmittance_raster.h"
#include <cstdint>
#include <msplat/core/math/math.h>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// The frame settings of the current renderer for a target of `extent` pixels. The other arguments are
// app::Camera's GetViewMatrix(), GetProjectionMatrix() and GetPosition(). The projection is used as it is:
// with a negative projection[1][1], as the camera's is, world +y points down in the image.
SplatFrame MakeSplatFrame(const math::mat4 &view, const math::mat4 &projection, const math::vec3 &cameraPos, rojoRHI::Extent2D extent);

// How the sorted splats become pixels.
enum class SplatTechnique
{
	Hardware,                    // Alpha-blended quads, farthest first
	TransmittanceCulling,        // Nearest first in chunks, skipping saturated pixels
	ComputeRaster,               // Tile by tile in compute shaders, nearest first
};

struct SplatSettings
{
	SplatTechnique        technique = SplatTechnique::Hardware;
	TransmittanceSettings transmittance;        // Read by TransmittanceCulling
};

// Records the splats of a frame: precompute, sort and draw, with the barriers between them. ComputeRaster has
// passes of its own, and runs neither the precompute nor the sort of the other two.
class SplatRenderer
{
  public:
	static rojoRHI::Result<SplatRenderer> Create(rojoRHI::Device &device, uint32_t maxSplats, rojoRHI::Format colorFormat);
	void                                  Destroy(rojoRHI::Device &device);

	// Makes what the technique of `settings` draws with for a target of `extent` pixels, neither side 0. Nothing
	// for Hardware. Call once before each device frame, with no frame open, and then give Prepare the same
	// settings. This is the step that can fail: textures, views or buffers could not be created. Nothing is left
	// half made then, a later call may succeed, and Rasterize and Draw must wait for one that does.
	rojoRHI::Result<void> Resize(rojoRHI::Device &device, rojoRHI::Extent2D extent, const SplatSettings &settings = {});

	// Culls, projects and sorts. `settings` holds for this frame's Rasterize and Draw too. For ComputeRaster it
	// only keeps the arguments, and Rasterize records everything.
	// Call on a graphics list, outside a render pass. inputs.count is at most
	// maxSplats and SplatPrecompute::MaxSplats(device, inputs.shDegree). The caller makes the inputs visible
	// to compute shader reads. The call orders itself after earlier frames on the queue, including their draws
	// and their copies out of the buffers below.
	void Prepare(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame,
	             const SplatSettings &settings = {});

	// Records what the technique draws outside the caller's pass, at the size given to Resize. Nothing for
	// Hardware. Call between Prepare and Draw, outside a render pass. For ComputeRaster, frame.viewport is that
	// size, and it is called at most once per device frame.
	void Rasterize(rojoRHI::Device &device, rojoRHI::CommandList &list);

	// Draws what the last Prepare found, over the attachment's contents. Call once Prepare is recorded, and
	// Rasterize for another technique than Hardware, inside a render pass, after setting its viewport and
	// scissor to the whole attachment. The caller's barrier for the attachment covers colour reads and writes.
	void Draw(rojoRHI::Device &device, rojoRHI::CommandList &list);

	// The compute raster pass, for its capacity and for reading back.
	const rojo::ComputeRaster &Compute() const
	{
		return m_compute;
	}

	// What Prepare wrote for Hardware and TransmittanceCulling, for reading back: the number of visible splats,
	// their RasterSplat indices farthest first, and the RasterSplat records. All are last written by compute
	// shaders, and the caller adds the barrier to its own reads.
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
	SplatPrecompute     m_precompute;
	RadixSorter         m_sorter;
	SplatRaster         m_raster;
	TransmittanceRaster m_transmittance;
	rojo::ComputeRaster m_compute;
	SplatSettings       m_settings;        // Of the last Prepare
	SplatInputs         m_inputs{};        // Of the last Prepare for ComputeRaster
	SplatFrame          m_frame{};
};

}        // namespace msplat::rojo
