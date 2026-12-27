#pragma once

#include "radix_sorter.h"
#include "splat_precompute.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// Mirrors Gaussian2D in shaders/slang/ComputeRaster.slang and ComputeRasterTile.slang: one splat in pixels,
// y down, pre-packed to 16-bit halves except the position.
struct Gaussian2D
{
	float    screenPos[2];
	uint32_t factorXY;              // packHalf2x16(l11, l21) of the Cholesky factor of the inverse 2x2 covariance
	uint32_t factorZOpacity;        // packHalf2x16(l22, opacity)
	uint32_t colorRG;               // packHalf2x16(r, g)
	uint32_t colorBA;               // packHalf2x16(b, 1.0)
};
static_assert(sizeof(Gaussian2D) == 24);
static_assert(offsetof(Gaussian2D, factorXY) == 8);
static_assert(offsetof(Gaussian2D, colorRG) == 16);

// What the preprocess pass writes: the projected splats, and one instance per tile that a splat's box
// touches. All buffers need BufferUsage::ShaderWrite.
struct TileInstances
{
	rojoRHI::Buffer gaussians;        // A Gaussian2D per splat
	rojoRHI::Buffer pairs;            // uint2(depth key, instance index) per instance
	rojoRHI::Buffer tiles;            // uint per instance: its tile, row by row from the top left
	rojoRHI::Buffer splats;           // uint per instance: its splat
	// One uint: the instances of the frame, which can exceed `capacity`. Splats stop adding to it at
	// ComputeRaster::kMaxTileInstances.
	rojoRHI::Buffer counter;
	uint32_t        capacity = 0;        // Instances from this one on are dropped
};

// The room for tile instances: at first `tilesPerSplat` for every splat. A frame that needs more loses the
// instances beyond the room, and a later frame makes twice what that one needed, up to the limit.
struct ComputeRasterSettings
{
	uint32_t tilesPerSplat    = 16;
	uint32_t maxTileInstances = UINT32_MAX;        // A limit below the device's own
};

// Draws splats with compute shaders: one instance per 16x16 tile a splat touches, sorted by depth and then by
// tile, and one thread group per tile that blends its instances nearest first into a texture.
// Both sorts are always the portable prescan, whatever sort method and shader variant are set, and there are no
// transmittance statistics.
class ComputeRaster
{
  public:
	static constexpr uint32_t kTileSize = 16;
	// The most tile instances of a frame on any device. Splats stop adding to the counter from there on, so that
	// it cannot wrap. The same number as INSTANCE_LIMIT in shaders/slang/ComputeRaster.slang.
	static constexpr uint32_t kMaxTileInstances = 1u << 30;

	// Creates the pipelines. `targetFormat` is that of Composite's target; `maxSplats` is as for SplatPrecompute.
	static rojoRHI::Result<ComputeRaster> Create(rojoRHI::Device &device, rojoRHI::Format targetFormat, uint32_t maxSplats,
	                                             const ComputeRasterSettings &settings = {});
	void                                  Destroy(rojoRHI::Device &device);

	// The most tile instances a device with these limits allows: what one dispatch covers and what the sorter
	// takes, up to kMaxTileInstances.
	static uint32_t MaxTileInstances(const rojoRHI::Limits &limits);

	// The passes of the sort by tile. A tile's index has 16 bits up to 65,536 tiles.
	static constexpr uint32_t TileSortPasses(uint32_t tileCount)
	{
		return tileCount <= 0x10000 ? 2 : 4;
	}

	// Makes the buffers on the first call, the textures for `extent`, neither side 0, and more room for tile
	// instances when an earlier frame ran out. Call at most once per device frame, before Rasterize, either
	// before or after Device::beginFrame: the count it reads is that of the Rasterize four calls earlier, so
	// that the GPU has finished writing it. On failure nothing is left half made, and Rasterize must wait for a
	// call that succeeds.
	rojoRHI::Result<void> Resize(rojoRHI::Device &device, rojoRHI::Extent2D extent);

	// Records the pass that projects the splats and makes their tile instances, for a target of `extent` pixels,
	// on a list outside a render pass. It zeroes the counter first. The caller orders earlier uses of the
	// outputs before this list's copy and compute work, and makes the inputs visible to compute shader reads.
	// All outputs end last written by compute shaders.
	void Preprocess(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame,
	                rojoRHI::Extent2D extent, const TileInstances &outputs);

	// Records the whole frame up to the output texture, outside a render pass, after Resize. frame.viewport is
	// the extent given to Resize; inputs are as for SplatPrecompute::Record. It orders itself after earlier
	// frames on the queue, and leaves the texture readable by Composite.
	void Rasterize(rojoRHI::Device &device, rojoRHI::CommandList &list, const SplatInputs &inputs, const SplatFrame &frame);

	// Puts what Rasterize drew over the contents of the colour attachment, keeping its alpha. Call once after
	// Rasterize, inside a render pass with that one attachment, of the size given to Resize, and with the
	// viewport and scissor covering it. The caller's barrier for the attachment covers colour reads and writes.
	void Composite(rojoRHI::Device &device, rojoRHI::CommandList &list);

	// The room for tile instances; 0 before the first Resize.
	uint32_t Capacity() const
	{
		return m_capacity;
	}

	// For reading back what the last Rasterize wrote. The buffers are last written by compute shaders, and are
	// replaced when Resize makes more room. `pairs` is the sorter's scratch space by then.
	TileInstances Instances() const
	{
		return {m_gaussians, m_sorter.Pairs(), m_tiles, m_splats, m_counter, m_capacity};
	}
	// The buffer the next Resize reads: the counter of an earlier frame.
	rojoRHI::Buffer CountReadback() const
	{
		return m_readbacks[m_readback];
	}
	// int2(first, end) per tile into SortedInstances; (-1, -1) for a tile without instances.
	rojoRHI::Buffer TileRanges() const
	{
		return m_tileRanges;
	}
	// The instances, tile by tile, each tile's nearest first.
	rojoRHI::Buffer SortedInstances() const
	{
		return m_sorter.SortedValues();
	}

  private:
	// Frames whose counts are on their way back. Before beginFrame, Resize is sure only of the frames that the
	// last beginFrame waited for, so with the most frames in flight, three, the newest of those is four back.
	static constexpr uint32_t kReadbacks = 4;

	rojoRHI::Result<void> CreateResources(rojoRHI::Device &device, rojoRHI::Format targetFormat);
	rojoRHI::Result<void> CreateSplatBuffers(rojoRHI::Device &device);
	rojoRHI::Result<void> SetCapacity(rojoRHI::Device &device, uint32_t capacity);
	rojoRHI::Result<void> ResizeTarget(rojoRHI::Device &device, rojoRHI::Extent2D extent);
	void                  DestroyTarget(rojoRHI::Device &device);

	uint32_t              m_maxSplats = 0;
	ComputeRasterSettings m_settings;

	std::array<rojoRHI::Pipeline, 4> m_preprocess;        // One per SH degree
	rojoRHI::Pipeline                m_writeInstanceArgs;
	rojoRHI::Pipeline                m_rekey;
	rojoRHI::Pipeline                m_identifyRanges;
	rojoRHI::Pipeline                m_rasterize;
	rojoRHI::Pipeline                m_composite;

	// Made by the first Resize
	rojoRHI::Buffer                         m_gaussians;
	rojoRHI::Buffer                         m_counter;
	rojoRHI::Buffer                         m_groups;        // rojoRHI::DispatchIndirectArgs over those instances
	std::array<rojoRHI::Buffer, kReadbacks> m_readbacks;
	uint32_t                                m_readback = 0;        // The one the next Rasterize writes

	// Sized by the room for instances
	RadixSorter     m_sorter;
	rojoRHI::Buffer m_tiles;
	rojoRHI::Buffer m_splats;
	uint32_t        m_capacity = 0;

	// Sized by the target
	rojoRHI::Extent2D  m_extent{};
	rojoRHI::Buffer    m_tileRanges;
	rojoRHI::Texture   m_output;
	rojoRHI::ViewIndex m_storageView{};
	rojoRHI::ViewIndex m_sampledView{};
};

}        // namespace msplat::rojo
