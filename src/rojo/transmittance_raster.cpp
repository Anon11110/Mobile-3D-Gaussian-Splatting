#include "transmittance_raster.h"
#include "RojoShaders.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <initializer_list>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// Matches ChunkArgsRoot in shaders/slang/TransmittanceRaster.slang.
struct alignas(16) ChunkArgsRoot
{
	Addr     count;
	Addr     drawArgs;
	uint32_t chunkCount;
	uint32_t pad[3];
};
static_assert(sizeof(ChunkArgsRoot) == 32);
static_assert(offsetof(ChunkArgsRoot, chunkCount) == 16);

// Matches ChunkSplatRoot in shaders/slang/TransmittanceRaster.slang and TbdrChunkSplatRoot in TransmittanceRasterTbdr.slang.
struct alignas(16) ChunkSplatRoot
{
	Addr     sortedIndices;
	Addr     splats;
	Addr     count;
	Addr     drawArgs;
	uint32_t chunk;
	uint32_t pad[3];
};
static_assert(sizeof(ChunkSplatRoot) == 48);
static_assert(offsetof(ChunkSplatRoot, chunk) == 32);

// Matches AccumulationRoot in shaders/slang/TransmittanceRaster.slang.
struct alignas(16) AccumulationRoot
{
	uint32_t accumulation;
	float    saturationThreshold;
	uint32_t pad[2];
};
static_assert(sizeof(AccumulationRoot) == 16);

// Matches TbdrSaturationRoot in shaders/slang/TransmittanceRasterTbdr.slang.
struct alignas(16) TbdrSaturationRoot
{
	float    saturationThreshold;
	uint32_t pad[3];
};
static_assert(sizeof(TbdrSaturationRoot) == 16);

// One quad as a triangle strip.
constexpr std::array<uint32_t, 4> kQuadIndices{0, 1, 2, 3};

constexpr Format  kDepthStencilFormat = Format::D32FloatS8;        // Only the stencil is used
constexpr uint8_t kSaturated          = 1;

uint64_t FormatBytesPerPixel(Format format)
{
	switch (format)
	{
		case Format::R8Unorm:
		case Format::R8Uint:
			return 1;
		case Format::R16Float:
		case Format::R16Uint:
		case Format::R16Unorm:
		case Format::RG8Unorm:
		case Format::D16Unorm:
			return 2;
		case Format::RGBA16Float:
		case Format::RGBA16Uint:
		case Format::RGBA16Unorm:
		case Format::RG32Float:
		case Format::RG32Uint:
		case Format::D32FloatS8:
			return 8;
		case Format::RGBA32Float:
		case Format::RGBA32Uint:
			return 16;
		default:
			return 4;
	}
}

// Splat chunks draw where the stencil is not kSaturated, and leave it as it is.
constexpr StencilFaceState kSkipSaturated{.compare = CompareOp::NotEqual};
// The stencil pass writes kSaturated where its fragment survives.
constexpr StencilFaceState kMarkSaturated{.pass = StencilOp::Replace, .compare = CompareOp::Always};

}        // namespace

Result<TransmittanceRaster> TransmittanceRaster::Create(Device &device, Format targetFormat)
{
	TransmittanceRaster raster;
	Result<void>        created = raster.CreateResources(device, targetFormat);
	if (!created)
	{
		raster.Destroy(device);
		return std::unexpected(created.error());
	}
	return raster;
}

Result<void> TransmittanceRaster::CreateResources(Device &device, Format targetFormat)
{
	m_format        = targetFormat;
	m_tbdrSupported = device.capabilities().colorAttachmentRead;

	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kTransmittanceRasterLibrary, "transmittance raster");
	if (!library)
	{
		return std::unexpected(library.error());
	}
	const auto keep = [](Pipeline &pipeline, const Result<Pipeline> &created) -> Result<void> {
		if (!created)
		{
			return std::unexpected(created.error());
		}
		pipeline = *created;
		return {};
	};

	// Under what is there: colour adds through the transmittance in the destination's alpha, and the alpha
	// keeps what the splat lets through.
	const BlendState underBlend{.enable   = true,
	                            .srcColor = BlendFactor::DstAlpha,
	                            .dstColor = BlendFactor::One,
	                            .srcAlpha = BlendFactor::Zero,
	                            .dstAlpha = BlendFactor::OneMinusSrcAlpha};
	// Over the target: the accumulated colour plus the target's, through the transmittance.
	const BlendState overBlend{.enable   = true,
	                           .srcColor = BlendFactor::One,
	                           .dstColor = BlendFactor::SrcAlpha,
	                           .srcAlpha = BlendFactor::Zero,
	                           .dstAlpha = BlendFactor::One};

	const std::array under{ColorTarget{.format = targetFormat, .blend = underBlend}};
	const std::array over{ColorTarget{.format = targetFormat, .blend = overBlend}};

	Result<void> result = keep(m_writeDrawArgs, device.createPipeline(ComputePipelineDesc{.compute = {*library, "writeChunkArgs"}, .label = "chunk draw arguments"}));
	if (result)
	{
		result = keep(m_splats, device.createPipeline(GraphicsPipelineDesc{.vertex       = {*library, "chunkVertex"},
		                                                                   .fragment     = {*library, "chunkFragment"},
		                                                                   .raster       = {.cull = CullMode::None},
		                                                                   .depthStencil = {.stencilTest = true, .stencilWriteMask = 0, .front = kSkipSaturated, .back = kSkipSaturated},
		                                                                   .colors       = under,
		                                                                   .depthFormat  = kDepthStencilFormat,
		                                                                   .label        = "splat chunk"}));
	}
	if (result)
	{
		result = keep(m_markSaturated, device.createPipeline(GraphicsPipelineDesc{.vertex       = {*library, "fullscreenVertex"},
		                                                                          .fragment     = {*library, "markSaturatedFragment"},
		                                                                          .raster       = {.cull = CullMode::None},
		                                                                          .depthStencil = {.stencilTest = true, .front = kMarkSaturated, .back = kMarkSaturated},
		                                                                          .depthFormat  = kDepthStencilFormat,
		                                                                          .label        = "mark saturated"}));
	}
	if (result)
	{
		result = keep(m_composite, device.createPipeline(GraphicsPipelineDesc{.vertex   = {*library, "fullscreenVertex"},
		                                                                      .fragment = {*library, "compositeFragment"},
		                                                                      .raster   = {.cull = CullMode::None},
		                                                                      .colors   = over,
		                                                                      .label    = "composite"}));
	}
	device.destroy(*library);
	if (!result)
	{
		return result;
	}

	// Only load/create TBDR single-pass pipelines when the device reports colorAttachmentRead (VU-rojo-pipeline-0035).
	if (m_tbdrSupported)
	{
		Result<ShaderLibrary> tbdrLibrary = device.loadShaderLibrary(embedded::kTransmittanceRasterTbdrLibrary, "transmittance raster tbdr");
		if (!tbdrLibrary)
		{
			return std::unexpected(tbdrLibrary.error());
		}

		// Attachment 0 = output/swapchain, Attachment 1 = transient accumulation (readInPass).
		const std::array tbdrSplatColors{
		    ColorTarget{.format = targetFormat, .writeMask = ColorWriteMask::None},
		    ColorTarget{.format = targetFormat, .blend = underBlend}};
		const std::array tbdrMarkColors{
		    ColorTarget{.format = targetFormat, .writeMask = ColorWriteMask::None},
		    ColorTarget{.format = targetFormat, .writeMask = ColorWriteMask::None}};
		const std::array tbdrCompositeColors{
		    ColorTarget{.format = targetFormat, .blend = overBlend},
		    ColorTarget{.format = targetFormat, .writeMask = ColorWriteMask::None}};

		result = keep(m_tbdrSplats, device.createPipeline(GraphicsPipelineDesc{.vertex       = {*tbdrLibrary, "tbdrChunkVertex"},
		                                                                       .fragment     = {*tbdrLibrary, "tbdrChunkFragment"},
		                                                                       .raster       = {.cull = CullMode::None},
		                                                                       .depthStencil = {.stencilTest = true, .stencilWriteMask = 0, .front = kSkipSaturated, .back = kSkipSaturated},
		                                                                       .colors       = tbdrSplatColors,
		                                                                       .depthFormat  = kDepthStencilFormat,
		                                                                       .label        = "tbdr splat chunk"}));
		if (result)
		{
			result = keep(m_tbdrMarkSaturated, device.createPipeline(GraphicsPipelineDesc{.vertex       = {*tbdrLibrary, "tbdrFullscreenVertex"},
			                                                                              .fragment     = {*tbdrLibrary, "tbdrMarkSaturatedFragment"},
			                                                                              .raster       = {.cull = CullMode::None},
			                                                                              .depthStencil = {.stencilTest = true, .front = kMarkSaturated, .back = kMarkSaturated},
			                                                                              .colors       = tbdrMarkColors,
			                                                                              .depthFormat  = kDepthStencilFormat,
			                                                                              .label        = "tbdr mark saturated"}));
		}
		if (result)
		{
			result = keep(m_tbdrComposite, device.createPipeline(GraphicsPipelineDesc{.vertex      = {*tbdrLibrary, "tbdrFullscreenVertex"},
			                                                                          .fragment    = {*tbdrLibrary, "tbdrCompositeFragment"},
			                                                                          .raster      = {.cull = CullMode::None},
			                                                                          .colors      = tbdrCompositeColors,
			                                                                          .depthFormat = kDepthStencilFormat,
			                                                                          .label       = "tbdr composite"}));
		}
		device.destroy(*tbdrLibrary);
		if (!result)
		{
			return result;
		}
	}

	Result<Buffer> quadIndices = device.createBuffer({.size = sizeof(kQuadIndices), .usage = BufferUsage::Index, .label = "chunk quad indices"},
	                                                 std::as_bytes(std::span(kQuadIndices)));
	if (!quadIndices)
	{
		return std::unexpected(quadIndices.error());
	}
	m_quadIndices = *quadIndices;
	m_quadBytes   = sizeof(kQuadIndices);

	return CreateDrawArgs(device, 0);
}

Result<void> TransmittanceRaster::CreateDrawArgs(Device &device, uint32_t slot)
{
	const uint64_t size     = kMaxChunks * sizeof(DrawIndexedIndirectArgs);
	Result<Buffer> drawArgs = device.createBuffer({.size = size, .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "chunk draw arguments"});
	if (!drawArgs)
	{
		return std::unexpected(drawArgs.error());
	}
	m_drawArgs[slot]      = *drawArgs;
	m_drawArgsBytes[slot] = size;
	return {};
}

Result<void> TransmittanceRaster::AddSlot(Device &device)
{
	if (m_drawArgs[1].bits != 0)
	{
		return {};
	}
	return CreateDrawArgs(device, 1);
}

void TransmittanceRaster::RemoveSlot(Device &device)
{
	if (m_drawArgs[1].bits != 0)
	{
		device.destroy(m_drawArgs[1]);
		m_drawArgs[1] = {};
	}
	m_drawArgsBytes[1] = 0;
	m_slot             = 0;
}

void TransmittanceRaster::Destroy(Device &device)
{
	DestroyTextures(device);
	// A pass that failed part way through Create holds null handles, which must not be destroyed
	const auto destroy = [&](auto &handle) {
		if (handle.bits != 0)
		{
			device.destroy(handle);
			handle = {};
		}
	};
	for (Pipeline *pipeline : {&m_writeDrawArgs, &m_splats, &m_markSaturated, &m_composite,
	                           &m_tbdrSplats, &m_tbdrMarkSaturated, &m_tbdrComposite})
	{
		destroy(*pipeline);
	}
	destroy(m_quadIndices);
	RemoveSlot(device);
	destroy(m_drawArgs[0]);
	m_quadBytes     = 0;
	m_drawArgsBytes = {};
}

void TransmittanceRaster::DestroyTextures(Device &device)
{
	if (m_hasAccumulationView)
	{
		device.destroy(m_accumulationView);
		m_hasAccumulationView = false;
	}
	m_accumulationView = {};
	for (Texture texture : {m_accumulation, m_depthStencil, m_tbdrAccumulation, m_tbdrDepthStencil})
	{
		if (texture.bits != 0)
		{
			device.destroy(texture);
		}
	}
	m_accumulation     = {};
	m_depthStencil     = {};
	m_tbdrAccumulation = {};
	m_tbdrDepthStencil = {};
	m_extent           = {};
	m_textureBytes     = 0;
}

void TransmittanceRaster::UpdateTextureBytes(Device &device)
{
	const uint64_t pairBytes = uint64_t(m_extent.width) * m_extent.height * (FormatBytesPerPixel(m_format) + FormatBytesPerPixel(kDepthStencilFormat));
	uint64_t       total     = 0;
	if (m_accumulation.bits != 0 || m_depthStencil.bits != 0)
	{
		total += pairBytes;
	}
	if ((m_tbdrAccumulation.bits != 0 || m_tbdrDepthStencil.bits != 0) && !device.capabilities().memorylessAttachments)
	{
		total += pairBytes;
	}
	m_textureBytes = total;
}

Result<void> TransmittanceRaster::EnsureMultiPassTextures(Device &device, Extent2D extent)
{
	if (m_accumulation.bits != 0 && m_depthStencil.bits != 0)
	{
		return {};
	}
	Result<Texture> accumulation = device.createTexture({.format = m_format, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget | TextureUsage::Sampled, .label = "accumulation"});
	if (!accumulation)
	{
		return std::unexpected(accumulation.error());
	}
	Result<Texture> depthStencil = device.createTexture({.format = kDepthStencilFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::DepthStencil, .label = "saturation stencil"});
	if (!depthStencil)
	{
		device.destroy(*accumulation);
		return std::unexpected(depthStencil.error());
	}
	Result<ViewIndex> view = device.createView(*accumulation, {});
	if (!view)
	{
		device.destroy(*depthStencil);
		device.destroy(*accumulation);
		return std::unexpected(view.error());
	}
	m_accumulation        = *accumulation;
	m_depthStencil        = *depthStencil;
	m_accumulationView    = *view;
	m_hasAccumulationView = true;
	return {};
}

Result<void> TransmittanceRaster::Resize(Device &device, Extent2D extent, bool tbdrOnly)
{
	const bool wantMultiPass = !tbdrOnly || !m_tbdrSupported;
	if (extent.width == m_extent.width && extent.height == m_extent.height &&
	    (!wantMultiPass || m_accumulation.bits != 0) &&
	    (!m_tbdrSupported || m_tbdrAccumulation.bits != 0))
	{
		return {};
	}

	if (extent.width != m_extent.width || extent.height != m_extent.height)
	{
		DestroyTextures(device);
	}

	if (m_tbdrSupported && m_tbdrAccumulation.bits == 0)
	{
		Result<Texture> tbdrAccum = device.createTexture({.format = m_format,
		                                                  .extent = {extent.width, extent.height, 1},
		                                                  .usage  = TextureUsage::RenderTarget | TextureUsage::AttachmentRead | TextureUsage::Transient,
		                                                  .label  = "tbdr accumulation"});
		if (!tbdrAccum)
		{
			DestroyTextures(device);
			return std::unexpected(tbdrAccum.error());
		}
		m_tbdrAccumulation = *tbdrAccum;

		Result<Texture> tbdrDepth = device.createTexture({.format = kDepthStencilFormat,
		                                                  .extent = {extent.width, extent.height, 1},
		                                                  .usage  = TextureUsage::DepthStencil | TextureUsage::Transient,
		                                                  .label  = "tbdr saturation stencil"});
		if (!tbdrDepth)
		{
			DestroyTextures(device);
			return std::unexpected(tbdrDepth.error());
		}
		m_tbdrDepthStencil = *tbdrDepth;
	}

	if (wantMultiPass)
	{
		Result<void> multi = EnsureMultiPassTextures(device, extent);
		if (!multi)
		{
			DestroyTextures(device);
			return multi;
		}
	}

	// Set last: a size means that all requested textures exist.
	m_extent = extent;
	UpdateTextureBytes(device);
	return {};
}

bool TransmittanceRaster::CanDrawTbdrSinglePass() const
{
	return m_tbdrSupported && m_tbdrSplats.bits != 0 && m_tbdrAccumulation.bits != 0 && m_tbdrDepthStencil.bits != 0;
}

void TransmittanceRaster::WriteDrawArgs(Device &device, CommandList &list, Buffer count, uint32_t chunkCount)
{
	const uint32_t chunks = std::clamp(chunkCount, 1u, kMaxChunks);
	m_chunkCount[m_slot]  = chunks;

	list.setPipeline(m_writeDrawArgs);
	list.pushRoot(ChunkArgsRoot{.count = device.address(count), .drawArgs = device.address(DrawArgs()), .chunkCount = chunks});
	const std::array accesses{
	    ResourceAccess{.buffer = count, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = DrawArgs(), .stage = Stage::ComputeShader, .access = Access::ShaderWrite}};
	list.declareAccess(accesses);
	list.dispatch(1, 1, 1);
}

void TransmittanceRaster::Rasterize(Device &device, CommandList &list, Buffer sortedIndices, Buffer rasterSplats, Buffer count, float saturationThreshold)
{
	assert(m_extent.width != 0 && m_extent.height != 0);
	if (m_accumulation.bits == 0 || m_depthStencil.bits == 0)
	{
		const Result<void> created = EnsureMultiPassTextures(device, m_extent);
		assert(created.has_value());
		if (!created)
		{
			return;
		}
		UpdateTextureBytes(device);
	}

	const Rect2D   area{0, 0, m_extent.width, m_extent.height};
	const Viewport viewport{.width = static_cast<float>(m_extent.width), .height = static_cast<float>(m_extent.height)};

	// Both textures are cleared, so their contents are dropped. The last frame's composite read the colour and
	// its passes wrote the stencil.
	const std::array start{
	    TextureBarrier{.texture = m_accumulation, .srcStage = Stage::ColorAttachment | Stage::FragmentShader, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment},
	    TextureBarrier{.texture = m_depthStencil, .srcStage = Stage::DepthStencil, .dstStage = Stage::DepthStencil, .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::DepthStencilWrite}};
	list.barrier({}, {}, start);

	// Between a pass that stored the stencil and one that loads it
	const TextureBarrier stencilToNextPass{.texture = m_depthStencil, .srcStage = Stage::DepthStencil, .srcAccess = Access::DepthStencilWrite, .dstStage = Stage::DepthStencil, .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite, .oldLayout = Layout::DepthStencilWrite, .newLayout = Layout::DepthStencilWrite};
	const TextureBarrier colorToRead{.texture = m_accumulation, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::FragmentShader, .dstAccess = Access::ShaderRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::ShaderRead};
	const TextureBarrier readToColor{.texture = m_accumulation, .srcStage = Stage::FragmentShader, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::ShaderRead, .newLayout = Layout::ColorAttachment};

	// The vertex shader reaches these through addresses, which the validation tracker cannot see. It sees the
	// index and indirect argument reads and the attachments by itself.
	const std::array splatReads{
	    ResourceAccess{.buffer = sortedIndices, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = rasterSplats, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = count, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = DrawArgs(), .stage = Stage::VertexShader, .access = Access::ShaderRead}};
	const std::array accumulationRead{ResourceAccess{.texture = m_accumulation, .stage = Stage::FragmentShader, .access = Access::ShaderRead}};

	ChunkSplatRoot root{.sortedIndices = device.address(sortedIndices), .splats = device.address(rasterSplats), .count = device.address(count), .drawArgs = device.address(DrawArgs())};

	for (uint32_t chunk = 0; chunk < m_chunkCount[m_slot]; ++chunk)
	{
		const bool first = chunk == 0;
		const bool last  = chunk + 1 == m_chunkCount[m_slot];

		const std::array colors{ColorAttachment{.texture = m_accumulation, .load = first ? LoadOp::Clear : LoadOp::Load, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
		list.beginRenderPass({.colors = colors,
		                      .depth  = {.texture = m_depthStencil, .load = LoadOp::DontCare, .store = StoreOp::DontCare, .stencilLoad = first ? LoadOp::Clear : LoadOp::Load, .stencilStore = last ? StoreOp::DontCare : StoreOp::Store, .clearStencil = 0},
		                      .area   = area,
		                      .label  = "splat chunk"});
		list.setViewport(viewport);
		list.setScissor(area);
		list.setPipeline(m_splats);
		list.setPrimitiveTopology(PrimitiveTopology::TriangleStrip);
		list.setStencilReference(kSaturated);
		root.chunk = chunk;
		list.pushRoot(root);
		list.declareAccess(splatReads);
		list.drawIndexedIndirect(m_quadIndices, IndexType::UInt32, device.address(DrawArgs(), chunk * sizeof(DrawIndexedIndirectArgs)), 1);
		list.endRenderPass();

		if (last)
		{
			break;
		}

		list.barrier({}, {}, std::array{colorToRead, stencilToNextPass});

		// No colour attachment, so that the shader can read the accumulation texture
		list.beginRenderPass({.depth = {.texture = m_depthStencil, .load = LoadOp::DontCare, .store = StoreOp::DontCare, .stencilLoad = LoadOp::Load, .stencilStore = StoreOp::Store},
		                      .area  = area,
		                      .label = "mark saturated"});
		list.setViewport(viewport);
		list.setScissor(area);
		list.setPipeline(m_markSaturated);
		list.setStencilReference(kSaturated);
		list.pushRoot(AccumulationRoot{.accumulation = static_cast<uint32_t>(m_accumulationView), .saturationThreshold = saturationThreshold});
		list.declareAccess(accumulationRead);
		list.draw(3);
		list.endRenderPass();

		list.barrier({}, {}, std::array{readToColor, stencilToNextPass});
	}

	list.barrier({}, {}, std::array{colorToRead});
}

void TransmittanceRaster::Composite(Device &, CommandList &list)
{
	assert(m_extent.width != 0 && m_extent.height != 0);

	list.setPipeline(m_composite);
	list.pushRoot(AccumulationRoot{.accumulation = static_cast<uint32_t>(m_accumulationView)});
	const std::array accumulationRead{ResourceAccess{.texture = m_accumulation, .stage = Stage::FragmentShader, .access = Access::ShaderRead}};
	list.declareAccess(accumulationRead);
	list.draw(3);
}

void TransmittanceRaster::DrawTbdrSinglePass(Device &device, CommandList &list, Texture target, Extent2D extent,
                                             Buffer sortedIndices, Buffer rasterSplats, Buffer count,
                                             float saturationThreshold, const std::array<float, 4> &clear)
{
	assert(CanDrawTbdrSinglePass());
	assert(extent.width == m_extent.width && extent.height == m_extent.height);

	const Rect2D   area{0, 0, extent.width, extent.height};
	const Viewport viewport{.width = static_cast<float>(extent.width), .height = static_cast<float>(extent.height)};

	const std::array start{
	    TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment},
	    TextureBarrier{.texture = m_tbdrAccumulation, .srcStage = Stage::ColorAttachment | Stage::FragmentShader, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::AttachmentRead},
	    TextureBarrier{.texture = m_tbdrDepthStencil, .srcStage = Stage::DepthStencil, .dstStage = Stage::DepthStencil, .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::DepthStencilWrite}};
	list.barrier({}, {}, start);

	const std::array colors{
	    ColorAttachment{.texture = target, .load = LoadOp::Clear, .store = StoreOp::Store, .clear = {clear[0], clear[1], clear[2], clear[3]}},
	    ColorAttachment{.texture = m_tbdrAccumulation, .load = LoadOp::Clear, .store = StoreOp::DontCare, .clear = {0.0f, 0.0f, 0.0f, 1.0f}, .readInPass = true}};
	list.beginRenderPass({.colors = colors,
	                      .depth  = {.texture = m_tbdrDepthStencil, .load = LoadOp::DontCare, .store = StoreOp::DontCare, .stencilLoad = LoadOp::Clear, .stencilStore = StoreOp::DontCare, .clearStencil = 0},
	                      .area   = area,
	                      .label  = "transmittance tbdr"});
	list.setViewport(viewport);
	list.setScissor(area);

	const std::array splatReads{
	    ResourceAccess{.buffer = sortedIndices, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = rasterSplats, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = count, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = DrawArgs(), .stage = Stage::VertexShader, .access = Access::ShaderRead}};
	ChunkSplatRoot root{.sortedIndices = device.address(sortedIndices), .splats = device.address(rasterSplats), .count = device.address(count), .drawArgs = device.address(DrawArgs())};

	for (uint32_t chunk = 0; chunk < m_chunkCount[m_slot]; ++chunk)
	{
		const bool last = chunk + 1 == m_chunkCount[m_slot];
		list.setPipeline(m_tbdrSplats);
		list.setPrimitiveTopology(PrimitiveTopology::TriangleStrip);
		list.setStencilReference(kSaturated);
		root.chunk = chunk;
		list.pushRoot(root);
		list.declareAccess(splatReads);
		list.drawIndexedIndirect(m_quadIndices, IndexType::UInt32, device.address(DrawArgs(), chunk * sizeof(DrawIndexedIndirectArgs)), 1);

		if (last)
		{
			break;
		}

		// Sync tile-local writes on attachment 1 -> markSaturated fragment read, then read -> next chunk write.
		list.colorReadBarrier();
		list.setPipeline(m_tbdrMarkSaturated);
		list.setPrimitiveTopology(PrimitiveTopology::TriangleList);
		list.setStencilReference(kSaturated);
		list.pushRoot(TbdrSaturationRoot{.saturationThreshold = saturationThreshold});
		list.draw(3);
		list.colorReadBarrier();
	}

	// Sync final chunk writes on attachment 1 -> composite fragment read directly into attachment 0.
	list.colorReadBarrier();
	list.setPipeline(m_tbdrComposite);
	list.setPrimitiveTopology(PrimitiveTopology::TriangleList);
	list.draw(3);
	list.endRenderPass();
}

std::span<const std::byte> TransmittanceFullscreenLibrary()
{
	return embedded::kTransmittanceRasterLibrary;
}

std::span<const std::byte> ComputeCompositeShaderLibrary()
{
	return embedded::kComputeRasterCompositeLibrary;
}

}        // namespace msplat::rojo
