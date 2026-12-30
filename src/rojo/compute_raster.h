#pragma once

#include "radix_sorter.h"
#include "splat_precompute.h"
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <rojoRHI/RHI.h>
#include <span>

namespace msplat::rojo
{

// Mirrors Gaussian2D in shaders/slang/ComputeRaster.slang and ComputeRasterTileFp{16,32}.slang: one splat in
// pixels, y down, pre-packed to 16-bit halves except the position.
struct Gaussian2D
{
	float    screenPos[2];
	uint32_t factorXY;              // packHalf2x16(l11, l21) * sqrt(0.5 * log2(e))
	uint32_t factorZOpacity;        // packHalf2x16(l22 * sqrt(0.5 * log2(e)), log2(opacity))
	uint32_t colorRG;               // packHalf2x16(r, g)
	uint32_t colorBA;               // packHalf2x16(b, -1.0)
};
static_assert(sizeof(Gaussian2D) == 24);
static_assert(offsetof(Gaussian2D, factorXY) == 8);
static_assert(offsetof(Gaussian2D, colorRG) == 16);

// What the preprocess pass writes: the projected splats, and one packed instance per 32x16 super-tile that a
// splat's bounds touch. pair.y packs the 4-bit 16x8 sub-tile overlap mask in bits [31:28] and splatIndex in
// bits [27:0]. All buffers need BufferUsage::ShaderWrite.
struct TileInstances
{
	rojoRHI::Buffer gaussians;        // A Gaussian2D per splat
	rojoRHI::Buffer pairs;            // uint2((tile << depthBits) | quantizedDepth, (subMask << 28) | splatIndex)
	// One uint: the instances of the frame, which can exceed `capacity`. Splats stop adding to it at
	// ComputeRaster::kMaxTileInstances.
	rojoRHI::Buffer counter;
	uint32_t        capacity = 0;        // Instances from this one on are dropped
};

// The room for tile instances: at first `tilesPerSplat` for every splat. A frame that needs more loses the
// instances beyond the room, and a later frame makes twice what that one needed, up to the limit.
struct ComputeRasterSettings
{
	uint32_t tilesPerSplat    = 6;
	uint32_t maxTileInstances = UINT32_MAX;        // A limit below the device's own
	bool     forceFp32        = false;             // Force the portable FP32 tile rasterizer even when float16 is available
};

// Draws splats with compute shaders: one packed (superTile, quantizedDepth, subTileMask | splatIndex) instance
// per 32x16 super-tile a splat touches, sorted in a single radix pass, and one 128-thread group per super-tile
// (4x 32-lane SIMD-groups, each owning one 16x8 sub-tile via 2x2 coarsening and skipping empty pairs via the
// 4-bit sub-tile mask) that blends its instances nearest first into a texture (using dual-Gaussian half2
// evaluation when Capabilities::float16 is supported, or FP32 fallback otherwise).
class ComputeRaster
{
  public:
	static constexpr uint32_t kTileWidth        = 32;
	static constexpr uint32_t kTileHeight       = 16;
	static constexpr uint32_t kSubTileWidth     = 16;
	static constexpr uint32_t kSubTileHeight    = 8;
	static constexpr uint32_t kSplatIndexBits   = 28;
	static constexpr uint32_t kMaxSplats        = 1u << kSplatIndexBits;
	static constexpr uint32_t kSplatIndexMask   = kMaxSplats - 1u;
	static constexpr uint32_t kSubTileMaskShift = kSplatIndexBits;
	// The most tile instances of a frame on any device. Splats stop adding to the counter from there on, so that
	// it cannot wrap. The same number as INSTANCE_LIMIT in shaders/slang/ComputeRaster.slang.
	static constexpr uint32_t kMaxTileInstances = 1u << 30;
	// Scale of the monotonic depth mapping q = z / (z + kDepthScale).
	static constexpr float kDepthScale = 10.0f;

	// Creates the pipelines. `targetFormat` is that of Composite's target; `maxSplats` is at most MaxSplats(device).
	static rojoRHI::Result<ComputeRaster> Create(rojoRHI::Device &device, rojoRHI::Format targetFormat, uint32_t maxSplats,
	                                             const ComputeRasterSettings &settings = {});
	void                                  Destroy(rojoRHI::Device &device);

	// The most splats a ComputeRaster accepts on `device`: bounded by SplatPrecompute's limit and the 28-bit
	// splat index stored alongside the 4-bit sub-tile mask in pair.y.
	static uint32_t MaxSplats(const rojoRHI::Device &device);

	// The most tile instances a device with these limits allows: what one dispatch covers and what the sorter
	// takes, up to kMaxTileInstances.
	static uint32_t MaxTileInstances(const rojoRHI::Limits &limits);

	// Bit allocation of the 32-bit packed sort key: high `TileBits` hold the tile index, low `DepthBits` hold
	// the quantized depth.
	static constexpr uint32_t TileBits(uint32_t tileCount)
	{
		return tileCount <= 1 ? 1u : static_cast<uint32_t>(std::bit_width(tileCount - 1u));
	}
	static constexpr uint32_t DepthBits(uint32_t tileCount)
	{
		return 32u - TileBits(tileCount);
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

	// Whether this instance selected the native FP16 dual-Gaussian tile rasterizer.
	bool UsesFp16() const
	{
		return m_useFp16;
	}

	// The room for tile instances; 0 before the first Resize.
	uint32_t Capacity() const
	{
		return m_capacity;
	}
	// Total GPU buffer and texture bytes currently allocated (0 before the first Resize or after Destroy).
	uint64_t GpuMemoryBytes() const
	{
		return m_splatBytes + m_sorter.GpuMemoryBytes() + m_targetBytes;
	}

	// For reading back what the last Rasterize wrote. The buffers are last written by compute shaders, and are
	// replaced when Resize makes more room. `pairs` holds the sorted pairs after Rasterize.
	TileInstances Instances() const
	{
		return {m_gaussians, m_sorter.Pairs(), m_counter, m_capacity};
	}
	// The buffer the next Resize reads: the counter of an earlier frame.
	rojoRHI::Buffer CountReadback() const
	{
		return m_readbacks[m_readback];
	}
	// int2(first, end) per tile into SortedPairs; (-1, -1) for a tile without instances.
	rojoRHI::Buffer TileRanges() const
	{
		return m_tileRanges;
	}
	// The sorted uint2((tile << depthBits) | quantizedDepth, splatIndex) pairs, tile by tile, nearest first.
	rojoRHI::Buffer SortedPairs() const
	{
		return m_sorter.SortedPairs();
	}
	// Heavy-first active tile indices written by TileSchedule (length is word 3 of TileArgs()).
	rojoRHI::Buffer TileOrder() const
	{
		return m_tileOrder;
	}
	// uint4(groupsX, groupsY, 1, activeTileCount) written by TileSchedule (first 12 B are DispatchIndirectArgs).
	rojoRHI::Buffer TileArgs() const
	{
		return m_tileArgs;
	}
	// Output texture (RGBA16Float, premultiplied RGB + accumulated opacity 1 - T in alpha) written by Rasterize.
	rojoRHI::Texture OutputTexture() const
	{
		return m_output;
	}
	rojoRHI::ViewIndex OutputSampledView() const
	{
		return m_sampledView;
	}
	// Embedded TileSchedule shader library (tileHistogram, tileScanReverse, tileScatter), shared with other passes
	// (such as msplat-train) without duplicating shaders or risking symbol collisions.
	static std::span<const std::byte> TileScheduleLibrary();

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
	bool                  m_useFp16 = false;

	std::array<rojoRHI::Pipeline, 4> m_preprocess;        // One per SH degree
	rojoRHI::Pipeline                m_writeInstanceArgs;
	rojoRHI::Pipeline                m_identifyRanges;
	rojoRHI::Pipeline                m_tileHistogram;
	rojoRHI::Pipeline                m_tileScanReverse;
	rojoRHI::Pipeline                m_tileScatter;
	rojoRHI::Pipeline                m_rasterize;
	rojoRHI::Pipeline                m_composite;

	// Made by the first Resize
	rojoRHI::Buffer                         m_gaussians;
	rojoRHI::Buffer                         m_counter;
	rojoRHI::Buffer                         m_groups;              // rojoRHI::DispatchIndirectArgs over those instances
	rojoRHI::Buffer                         m_scheduleHist;        // uint[256] log-linear tile-count histogram / offsets
	rojoRHI::Buffer                         m_tileArgs;            // uint4(groupsX, groupsY, 1, activeTileCount)
	std::array<rojoRHI::Buffer, kReadbacks> m_readbacks;
	uint32_t                                m_readback = 0;        // The one the next Rasterize writes

	// Sized by the room for instances
	RadixSorter m_sorter;
	uint32_t    m_capacity = 0;

	// Sized by the target
	rojoRHI::Extent2D  m_extent{};
	rojoRHI::Buffer    m_tileRanges;
	rojoRHI::Buffer    m_tileOrder;        // uint[tileCount]: heavy-first active tile indices
	rojoRHI::Texture   m_output;
	rojoRHI::ViewIndex m_storageView{};
	rojoRHI::ViewIndex m_sampledView{};
	uint64_t           m_splatBytes  = 0;
	uint64_t           m_targetBytes = 0;
};

}        // namespace msplat::rojo
