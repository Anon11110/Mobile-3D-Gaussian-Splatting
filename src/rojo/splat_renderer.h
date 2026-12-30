#pragma once

#include "compute_raster.h"
#include "cpu_sort.h"
#include "mobile_ppw.h"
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

// The frame settings for a target of `extent` pixels. The other arguments are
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
	// Precompute and sort on the compute queue, while the graphics queue draws what the frame before found. For
	// Hardware and TransmittanceCulling with the GPU sort; it has no effect otherwise.
	bool asyncCompute = false;
	// Adaptive SH degree LOD threshold in pixels for all techniques (0 disables, full SH).
	float shLodPixels = 0.0f;
	// Mobile PPW inference controls (ComputeRaster & TransmittanceCulling)
	float           ellipseTightness   = 1.0f;
	float           transmittanceStop  = 1.0f / 255.0f;
	float           alphaCullThreshold = 1.0f / 255.0f;
	bool            foveationEnabled   = false;
	float           foveaInnerRadius   = 0.55f;
	float           foveaOuterRadius   = 0.85f;
	float           foveaCenter[2]     = {0.5f, 0.5f};
	bool            foveationVis       = false;
	bool            hdrComputeOutput   = false;        // False = SDR RGBA8Unorm (4 B/px), True = HDR RGBA16Float (8 B/px)
	bool            demoOccluder       = false;        // Enable procedural AR opaque-mesh depth occluder
	bool            tbdrSinglePass     = true;         // Use single-pass AttachmentRead+Transient TransmittanceRaster when supported
	MobilePpwPreset ppwPreset          = MobilePpwPreset::Ultra;
	float           targetFrameMs      = 8.33f;        // Closed-loop Auto-Budget target frame time (ms)

	bool UsesComputeQueue() const
	{
		return asyncCompute && technique != SplatTechnique::ComputeRaster && sort == SortDevice::Gpu;
	}
};

// Live GPU buffer and texture memory allocated across SplatRenderer's passes (bytes).
struct GpuMemoryStats
{
	uint64_t precomputeBytes    = 0;
	uint64_t sortBytes          = 0;
	uint64_t rasterBytes        = 0;        // SplatRaster + TransmittanceRaster (including accumulation/stencil targets)
	uint64_t computeRasterBytes = 0;        // ComputeRaster buffers, internal sorter, tile schedule, and output texture
	uint64_t cpuSortBytes       = 0;        // CpuSort upload ring and order buffer (0 until CPU sort is used)

	uint64_t Total() const
	{
		return precomputeBytes + sortBytes + rasterBytes + computeRasterBytes + cpuSortBytes;
	}
};

// Records the splats of a frame: precompute, sort and draw, with the barriers between them. ComputeRaster has
// passes of its own, and runs neither the precompute nor the sort of the other two.
//
// With asyncCompute, a frame draws what the frame before found, camera and model placements included, and
// Prepare submits its own precompute and sort to the compute queue. So a frame is Resize, beginFrame, Prepare,
// Rasterize and Draw, the submission of the caller's list, and JoinCompute, then endFrame. A frame that cannot
// draw what the one before found runs both on the caller's list and draws its own: the first one, and one after
// another technique, target size, sort or set of splats, after DropLastResult, or after a new GPU sorter.
class SplatRenderer
{
  public:
	// Fails with ErrorCategory::Unsupported, before it creates anything, on a device whose compute groups are
	// smaller than CheckGroupSize asks for.
	static rojoRHI::Result<SplatRenderer> Create(rojoRHI::Device &device, uint32_t maxSplats, rojoRHI::Format colorFormat);

	// The compute passes use groups of 256x1x1 and 16x16x1 threads. Android guarantees only 128 in a group.
	static rojoRHI::Result<void> CheckGroupSize(const rojoRHI::Limits &limits);
	void                         Destroy(rojoRHI::Device &device);

	// Makes what the technique and the sort of `settings` need for a target of `extent` pixels, neither side 0.
	// Call once before each device frame, with no frame open, and then give Prepare the same settings. This is
	// the step that can fail: textures, views, buffers or pipelines could not be created. Nothing is left half
	// made then, a later call may succeed, and Prepare, Rasterize and Draw must wait for one that does. A GPU
	// sorter that could not be replaced stays as it was.
	// The first call that chooses asyncCompute, where it has an effect, also makes a second set of what the draw
	// reads.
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
	// With asyncCompute, call it at most once per device frame. The compute queue reads the inputs, so they are
	// visible to it: written by the CPU, or before an earlier frame's JoinCompute.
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

	// Call once the list given to Prepare is submitted, after presenting, and before endFrame. It makes the
	// later work of the graphics queue wait for what Prepare submitted to the compute queue. Nothing happens
	// without asyncCompute.
	void JoinCompute(rojoRHI::Device &device);

	// The next Prepare does not draw what the last one found. For a device frame that draws nothing.
	void DropLastResult()
	{
		m_last.reset();
	}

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
	ComputeRasterStats LatestComputeStats() const
	{
		return m_compute.LatestStats();
	}
	// Optional opaque-mesh depth + Hi-Z input for ComputeRaster::Rasterize (must stay alive through Rasterize).
	void SetDepthInput(const ComputeRasterDepthInput *depth)
	{
		m_depthInput = depth;
	}
	// True when TransmittanceCulling can run its entire chunked pass + composite in 1 TBDR RenderPass directly
	// into the swapchain target (using Capabilities::colorAttachmentRead + Transient attachments).
	bool CanDrawTbdrSinglePass() const;
	// Records the single-pass TBDR TransmittanceCulling pass directly into `target` (outside a render pass).
	void DrawTbdrSinglePass(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Texture target, rojoRHI::Extent2D extent);

	// Exact GPU buffer and texture bytes currently allocated by this renderer across all passes.
	GpuMemoryStats GpuMemoryUsage() const;

	// What the last Prepare found for Draw, for Hardware and TransmittanceCulling, for reading back: the number of
	// splats to draw, their RasterSplat indices farthest first, and the RasterSplat records. With the GPU sort these
	// are the visible splats. With the CPU sort they are all splats, record i is that of splat i, and a culled
	// splat's record draws nothing. All are last written by compute shaders, except the CPU sort's indices, which
	// are already visible to copy reads; the caller adds the barrier to its own reads.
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
	// What Prepare found, and what has to be the same for the next frame to draw it
	struct LastResult
	{
		SplatTechnique technique;
		float          viewport[2];
		rojoRHI::Addr  positions;
		uint32_t       count;
	};

	bool                  LastResultFits(const SplatInputs &inputs, const SplatFrame &frame) const;
	void                  SetSlot(uint32_t slot);
	rojoRHI::Result<void> AddSecondSlot(rojoRHI::Device &device);
	// Precompute and sort, on the caller's list or on a compute list
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, bool computeQueue);

	SplatPrecompute                m_precompute;
	RadixSorter                    m_sorter;
	CpuSort                        m_cpu;        // Not made before the CPU sort is first chosen
	SplatRaster                    m_raster;
	TransmittanceRaster            m_transmittance;
	rojo::ComputeRaster            m_compute;
	uint32_t                       m_maxSplats   = 0;
	RadixSorter::SortMethod        m_sortMethod  = RadixSorter::SortMethod::Prescan;            // Of m_sorter
	RadixSorter::ShaderVariant     m_sortVariant = RadixSorter::ShaderVariant::Portable;        // Of m_sorter
	SplatSettings                  m_settings;                                                  // Of the last Prepare
	SplatInputs                    m_inputs{};                                                  // Of the last Prepare for ComputeRaster
	SplatFrame                     m_frame{};
	const ComputeRasterDepthInput *m_depthInput       = nullptr;
	bool                           m_hdrComputeOutput = false;

	// For asyncCompute. The fences exist once there is a second slot.
	rojoRHI::Fence            m_computeDone;         // Signalled by the compute queue
	rojoRHI::Fence            m_graphicsDone;        // Signalled by JoinCompute
	uint64_t                  m_computeValue  = 0;
	uint64_t                  m_graphicsValue = 0;
	std::optional<LastResult> m_last;        // In slot m_latest
	uint32_t                  m_latest = 0;
	bool                      m_join   = false;        // The last Prepare wants a JoinCompute
};

}        // namespace msplat::rojo
