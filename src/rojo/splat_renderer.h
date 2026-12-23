#pragma once

#include "compute_raster.h"
#include "cpu_sort.h"
#include "radix_sorter.h"
#include "splat_precompute.h"
#include "splat_raster.h"
#include "transmittance_raster.h"
#include <cstdint>
#include <msplat/core/math/math.h>
#include <optional>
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

// Where the splats of Hardware and TransmittanceCulling are sorted. ComputeRaster sorts by itself.
enum class SortDevice
{
	Gpu,        // Radix sort in compute shaders, over the visible splats
	Cpu         // On a worker thread, over all splats
};

struct SplatSettings
{
	SplatTechnique             technique = SplatTechnique::Hardware;
	TransmittanceSettings      transmittance;        // Read by TransmittanceCulling
	SortDevice                 sort        = SortDevice::Gpu;
	RadixSorter::SortMethod    sortMethod  = RadixSorter::SortMethod::Prescan;            // Of the GPU sort
	RadixSorter::ShaderVariant sortVariant = RadixSorter::ShaderVariant::Portable;        // Of the GPU sort
	// The CPU sort is asynchronous, and a frame may draw the order of an earlier camera. With this, every frame
	// waits for the order of its own.
	bool waitForSort = false;
};

// Records the splats of a frame: precompute, sort and draw, with the barriers between them. ComputeRaster has
// passes of its own, and runs neither the precompute nor the sort of the other two.
class SplatRenderer
{
  public:
	static rojoRHI::Result<SplatRenderer> Create(rojoRHI::Device &device, uint32_t maxSplats, rojoRHI::Format colorFormat);
	void                                  Destroy(rojoRHI::Device &device);

	// Makes what the technique and the sort of `settings` need for a target of `extent` pixels, neither side 0.
	// Call once before each device frame, with no frame open, and then give Prepare the same settings. This is
	// the step that can fail: textures, views, buffers or pipelines could not be created. Nothing is left half
	// made then, a later call may succeed, and Prepare, Rasterize and Draw must wait for one that does. A GPU
	// sorter that could not be replaced stays as it was.
	// The CPU sort needs `positions`, those of the splats Prepare will be given, in their order. They are kept
	// from the first call that chooses the CPU, and stay alive until Destroy. Their values may change between
	// frames, as SplatScene::SetMatrix changes them; their number may not.
	rojoRHI::Result<void> Resize(rojoRHI::Device &device, rojoRHI::Extent2D extent, const SplatSettings &settings = {},
	                             const SplatPositions *positions = nullptr);

	// Culls, projects and sorts. `settings` holds for this frame's Rasterize and Draw too. For ComputeRaster it
	// only keeps the arguments, and Rasterize records everything.
	// With the CPU sort, the sort is only asked for and its order copied, at most once per device frame.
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

	// The CPU sort's times, if the last Prepare used it.
	std::optional<CpuSortTimes> CpuTimes() const
	{
		if (m_settings.technique == SplatTechnique::ComputeRaster || m_settings.sort != SortDevice::Cpu)
		{
			return std::nullopt;
		}
		return m_cpu.Times();
	}

	// The compute raster pass, for its capacity and for reading back.
	const rojo::ComputeRaster &Compute() const
	{
		return m_compute;
	}

	// What Prepare wrote for Hardware and TransmittanceCulling, for reading back: the number of splats to draw,
	// their RasterSplat indices farthest first, and the RasterSplat records. With the GPU sort these are the
	// visible splats. With the CPU sort they are all splats, record i is that of splat i, and a culled splat's
	// record draws nothing. All are last written by compute shaders, except the CPU sort's indices, which are
	// already visible to copy reads; the caller adds the barrier to its own reads.
	rojoRHI::Buffer VisibleCount() const
	{
		return m_sorter.Count();
	}
	rojoRHI::Buffer SortedValues() const
	{
		return m_settings.sort == SortDevice::Cpu ? m_cpu.Order() : m_sorter.SortedValues();
	}
	rojoRHI::Buffer RasterSplats() const
	{
		return m_precompute.RasterSplats();
	}

  private:
	SplatPrecompute            m_precompute;
	RadixSorter                m_sorter;
	CpuSort                    m_cpu;        // Not made before the CPU sort is first chosen
	SplatRaster                m_raster;
	TransmittanceRaster        m_transmittance;
	rojo::ComputeRaster        m_compute;
	uint32_t                   m_maxSplats   = 0;
	RadixSorter::SortMethod    m_sortMethod  = RadixSorter::SortMethod::Prescan;            // Of m_sorter
	RadixSorter::ShaderVariant m_sortVariant = RadixSorter::ShaderVariant::Portable;        // Of m_sorter
	SplatSettings              m_settings;                                                  // Of the last Prepare
	SplatInputs                m_inputs{};                                                  // Of the last Prepare for ComputeRaster
	SplatFrame                 m_frame{};
};

}        // namespace msplat::rojo
