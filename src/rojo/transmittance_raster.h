#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <rojoRHI/RHI.h>
#include <span>

namespace msplat::rojo
{

// The range of the saturation threshold. Above 1, every pixel counts as saturated.
inline constexpr float kMinSaturationThreshold = 0.001f;
inline constexpr float kMaxSaturationThreshold = 1.001f;

struct TransmittanceSettings
{
	uint32_t chunkCount          = 4;            // 1 to TransmittanceRaster::kMaxChunks; other values are clamped
	float    saturationThreshold = 0.01f;        // A pixel with less transmittance than this takes no later chunk
};

// Draws visible splats nearest first, in chunks, into an accumulation texture: colour is blended under what
// is there and alpha holds the transmittance left. After each chunk but the last, the stencil marks the
// saturated pixels, and later chunks skip them.
// On devices reporting Capabilities::colorAttachmentRead (Metal 4, Vulkan local-read), DrawTbdrSinglePass
// collapses the entire chunk loop, saturation marking, and final composite into one tile-local render pass
// using Transient + AttachmentRead attachments with StoreOp::DontCare.
class TransmittanceRaster
{
  public:
	static constexpr uint32_t kMaxChunks = 8;

	// `targetFormat` is that of Composite's target, and of the accumulation texture.
	static rojoRHI::Result<TransmittanceRaster> Create(rojoRHI::Device &device, rojoRHI::Format targetFormat);
	void                                        Destroy(rojoRHI::Device &device);

	// Makes the textures for targets of `extent` pixels, neither side 0. Nothing happens when they already
	// have that size and cover the requested path. When `tbdrOnly` is true on a colorAttachmentRead device,
	// only the Transient TBDR attachments are allocated upfront; multi-pass fallback textures are created
	// lazily if Rasterize() is called.
	rojoRHI::Result<void> Resize(rojoRHI::Device &device, rojoRHI::Extent2D extent, bool tbdrOnly = false);

	// A second DrawArgs, so that one can be read while the next is written. SetSlot picks the one that
	// WriteDrawArgs, Rasterize, DrawTbdrSinglePass and DrawArgs use; it is 0 until then. When AddSlot fails,
	// nothing is added.
	rojoRHI::Result<void> AddSlot(rojoRHI::Device &device);
	void                  RemoveSlot(rojoRHI::Device &device);
	void                  SetSlot(uint32_t slot)
	{
		m_slot = slot;
	}

	// Records the compute pass that splits the visible splats into one draw per chunk, outside a render pass.
	// `count`: one uint, the number of visible splats. The caller makes it visible to compute shader reads,
	// orders this write after earlier reads of DrawArgs, and makes DrawArgs visible to IndirectArgs and to
	// VertexShader shader reads before Rasterize or DrawTbdrSinglePass.
	void WriteDrawArgs(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Buffer count, uint32_t chunkCount);

	// Records the chunks and the stencil passes between them, outside a render pass, after Resize and
	// WriteDrawArgs. `sortedIndices`, `rasterSplats` and `count` are as for SplatRaster::Draw: indices
	// farthest first. The caller makes all three visible to VertexShader shader reads.
	// The accumulation texture ends readable by Composite.
	void Rasterize(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Buffer sortedIndices, rojoRHI::Buffer rasterSplats,
	               rojoRHI::Buffer count, float saturationThreshold);

	// Puts what Rasterize drew over the contents of the colour attachment, keeping its alpha. Call once after
	// Rasterize, inside a render pass with that one attachment, of the size given to Resize, and with the
	// viewport and scissor covering it. The caller's barrier for the attachment covers colour reads and writes.
	void Composite(rojoRHI::Device &device, rojoRHI::CommandList &list);

	// True when the device supports Capabilities::colorAttachmentRead and TBDR single-pass resources are ready.
	bool CanDrawTbdrSinglePass() const;

	// Records all chunks, saturation stencil marking (via rojoRHI::readColorAttachment<1>()), and final composite
	// into `target` in one single tile-local render pass outside any open render pass. Both intermediate Transient
	// attachments use StoreOp::DontCare. Leaves `target` in Layout::ColorAttachment after color attachment writes.
	void DrawTbdrSinglePass(rojoRHI::Device &device, rojoRHI::CommandList &list, rojoRHI::Texture target, rojoRHI::Extent2D extent,
	                        rojoRHI::Buffer sortedIndices, rojoRHI::Buffer rasterSplats, rojoRHI::Buffer count,
	                        float saturationThreshold, const std::array<float, 4> &clear = {0.0f, 0.0f, 0.0f, 1.0f});

	// kMaxChunks DrawIndexedIndirectArgs, of which WriteDrawArgs writes one per chunk. firstInstance is the
	// number of splats nearer than the chunk's.
	rojoRHI::Buffer DrawArgs() const
	{
		return m_drawArgs[m_slot];
	}
	// Total GPU buffer and texture bytes currently allocated.
	uint64_t GpuMemoryBytes() const
	{
		return m_quadBytes + m_drawArgsBytes[0] + m_drawArgsBytes[1] + m_textureBytes;
	}

  private:
	rojoRHI::Result<void> CreateResources(rojoRHI::Device &device, rojoRHI::Format targetFormat);
	rojoRHI::Result<void> CreateDrawArgs(rojoRHI::Device &device, uint32_t slot);
	rojoRHI::Result<void> EnsureMultiPassTextures(rojoRHI::Device &device, rojoRHI::Extent2D extent);
	void                  DestroyTextures(rojoRHI::Device &device);
	void                  UpdateTextureBytes(rojoRHI::Device &device);

	rojoRHI::Format                m_format        = rojoRHI::Format::Undefined;
	bool                           m_tbdrSupported = false;
	rojoRHI::Pipeline              m_writeDrawArgs;
	rojoRHI::Pipeline              m_splats;
	rojoRHI::Pipeline              m_markSaturated;
	rojoRHI::Pipeline              m_composite;
	rojoRHI::Pipeline              m_tbdrSplats;
	rojoRHI::Pipeline              m_tbdrMarkSaturated;
	rojoRHI::Pipeline              m_tbdrComposite;
	rojoRHI::Buffer                m_quadIndices;
	std::array<rojoRHI::Buffer, 2> m_drawArgs;        // Per slot
	rojoRHI::Extent2D              m_extent{};
	rojoRHI::Texture               m_accumulation;
	rojoRHI::ViewIndex             m_accumulationView{};
	bool                           m_hasAccumulationView = false;
	rojoRHI::Texture               m_depthStencil;
	rojoRHI::Texture               m_tbdrAccumulation;        // Transient | RenderTarget | AttachmentRead
	rojoRHI::Texture               m_tbdrDepthStencil;        // Transient | DepthStencil
	std::array<uint32_t, 2>        m_chunkCount{1, 1};        // Per slot, as last given to WriteDrawArgs
	uint32_t                       m_slot          = 0;
	uint64_t                       m_quadBytes     = 0;
	std::array<uint64_t, 2>        m_drawArgsBytes = {};
	uint64_t                       m_textureBytes  = 0;
};

// Embedded msplat-rojo shader libraries shared with renderer/tests (avoids duplicating shader entries).
std::span<const std::byte> TransmittanceFullscreenLibrary();
std::span<const std::byte> ComputeCompositeShaderLibrary();
std::span<const std::byte> DepthHiZShaderLibrary();

}        // namespace msplat::rojo
