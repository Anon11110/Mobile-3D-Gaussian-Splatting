#include "splat_raster.h"
#include "RojoShaders.h"

#include <array>
#include <cstdint>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// Matches SplatRasterRoot in shaders/slang/SplatRaster.slang.
struct alignas(16) SplatRasterRoot
{
	Addr sortedIndices;
	Addr splats;
};
static_assert(sizeof(SplatRasterRoot) == 16);
static_assert(offsetof(SplatRasterRoot, splats) == 8);

// One quad as a triangle strip.
constexpr std::array<uint32_t, 4> kQuadIndices{0, 1, 2, 3};

}        // namespace

Result<SplatRaster> SplatRaster::Create(Device &device, Format colorFormat)
{
	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kSplatRasterLibrary, "splat raster");
	if (!library)
	{
		return std::unexpected(library.error());
	}

	// Back-to-front "over" blending for colour; alpha accumulates.
	const std::array colors{ColorTarget{.format = colorFormat,
	                                    .blend  = {.enable   = true,
	                                               .srcColor = BlendFactor::SrcAlpha,
	                                               .dstColor = BlendFactor::OneMinusSrcAlpha,
	                                               .srcAlpha = BlendFactor::One,
	                                               .dstAlpha = BlendFactor::One}}};

	Result<Pipeline> pipeline = device.createPipeline(GraphicsPipelineDesc{.vertex   = {*library, "splatVertex"},
	                                                                       .fragment = {*library, "splatFragment"},
	                                                                       .raster   = {.cull = CullMode::None},
	                                                                       .colors   = colors,
	                                                                       .label    = "splat raster"});
	device.destroy(*library);
	if (!pipeline)
	{
		return std::unexpected(pipeline.error());
	}

	Result<Buffer> quadIndices = device.createBuffer({.size = sizeof(kQuadIndices), .usage = BufferUsage::Index, .label = "splat quad indices"},
	                                                 std::as_bytes(std::span(kQuadIndices)));
	if (!quadIndices)
	{
		device.destroy(*pipeline);
		return std::unexpected(quadIndices.error());
	}

	SplatRaster raster;
	raster.m_pipeline    = *pipeline;
	raster.m_quadIndices = *quadIndices;
	raster.m_gpuBytes    = sizeof(kQuadIndices);
	return raster;
}

void SplatRaster::Destroy(Device &device)
{
	if (m_quadIndices.bits != 0)
	{
		device.destroy(m_quadIndices);
		m_quadIndices = {};
	}
	if (m_pipeline.bits != 0)
	{
		device.destroy(m_pipeline);
		m_pipeline = {};
	}
	m_gpuBytes = 0;
}

void SplatRaster::Draw(Device &device, CommandList &list, Buffer sortedIndices, Buffer rasterSplats, Buffer drawArgs)
{
	list.setPipeline(m_pipeline);
	// Binding a pipeline resets the topology to a list.
	list.setPrimitiveTopology(PrimitiveTopology::TriangleStrip);
	list.pushRoot(SplatRasterRoot{.sortedIndices = device.address(sortedIndices), .splats = device.address(rasterSplats)});
	// The vertex shader reaches these through addresses, which the validation tracker cannot see. It sees the
	// index and indirect argument reads by itself.
	const std::array reads{
	    ResourceAccess{.buffer = sortedIndices, .stage = Stage::VertexShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = rasterSplats, .stage = Stage::VertexShader, .access = Access::ShaderRead}};
	list.declareAccess(reads);
	list.drawIndexedIndirect(m_quadIndices, IndexType::UInt32, device.address(drawArgs), 1);
}

}        // namespace msplat::rojo
