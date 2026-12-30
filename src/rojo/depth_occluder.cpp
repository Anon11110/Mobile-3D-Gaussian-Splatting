#include "depth_occluder.h"
#include "RojoShaders.h"
#include "transmittance_raster.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

constexpr float kPi = 3.14159265358979323846f;

// Matches OpaqueMeshVertex in shaders/slang/OpaqueMesh.slang.
struct alignas(16) OpaqueMeshVertex
{
	float posNormX[4];        // xyz = local position, w = normal.x
	float normYZUv[4];        // xy = normal.yz, z = material (0 slate, 1 metal), w = height accent
};
static_assert(sizeof(OpaqueMeshVertex) == 32);

// Matches OpaqueMeshRoot in shaders/slang/OpaqueMesh.slang.
struct alignas(16) OpaqueMeshRootAligned
{
	Addr     vertices;
	uint32_t pad0 = 0;
	uint32_t pad1 = 0;
	float    mvp0[4];
	float    mvp1[4];
	float    mvp2[4];
	float    mvp3[4];
	float    model0[4];
	float    model1[4];
	float    model2[4];
	float    baseColor[4];
	float    lightDir[4];
	float    cameraPos[4];
};
static_assert(sizeof(OpaqueMeshRootAligned) == 176);
static_assert(offsetof(OpaqueMeshRootAligned, mvp0) == 16);
static_assert(offsetof(OpaqueMeshRootAligned, model0) == 80);
static_assert(offsetof(OpaqueMeshRootAligned, baseColor) == 128);
static_assert(offsetof(OpaqueMeshRootAligned, cameraPos) == 160);

// Matches DepthHiZRoot in shaders/slang/DepthHiZ.slang.
struct alignas(16) DepthHiZRoot
{
	Addr     tileMaxDepth;
	uint32_t padAddr[2] = {};
	float    depthUnproject[4];
	uint32_t size[2];
	uint32_t tilesX;
	uint32_t tilesY;
	uint32_t depthView;
	uint32_t pad[3] = {};
};
static_assert(sizeof(DepthHiZRoot) == 64);
static_assert(offsetof(DepthHiZRoot, depthUnproject) == 16);
static_assert(offsetof(DepthHiZRoot, size) == 32);
static_assert(offsetof(DepthHiZRoot, depthView) == 48);

constexpr uint32_t kTileWidth  = ComputeRaster::kTileWidth;
constexpr uint32_t kTileHeight = ComputeRaster::kTileHeight;

uint32_t TilesX(uint32_t width)
{
	return (width + kTileWidth - 1) / kTileWidth;
}

uint32_t TilesY(uint32_t height)
{
	return (height + kTileHeight - 1) / kTileHeight;
}

OpaqueMeshVertex MakeVertex(math::vec3 p, math::vec3 n, float matId, float accent)
{
	const float len = math::Length(n);
	if (len > 1e-6f)
	{
		n /= len;
	}
	else
	{
		n = {0.0f, 1.0f, 0.0f};
	}
	return {
	    .posNormX = {p.x, p.y, p.z, n.x},
	    .normYZUv = {n.y, n.z, matId, accent},
	};
}

void AppendQuad(std::vector<OpaqueMeshVertex> &verts, std::vector<uint32_t> &indices,
                const OpaqueMeshVertex &v0, const OpaqueMeshVertex &v1,
                const OpaqueMeshVertex &v2, const OpaqueMeshVertex &v3)
{
	const uint32_t base = static_cast<uint32_t>(verts.size());
	verts.push_back(v0);
	verts.push_back(v1);
	verts.push_back(v2);
	verts.push_back(v3);
	indices.push_back(base + 0);
	indices.push_back(base + 1);
	indices.push_back(base + 2);
	indices.push_back(base + 0);
	indices.push_back(base + 2);
	indices.push_back(base + 3);
}

// Builds a solid cylinder band with optional cap disc at yTop / yBottom.
void AppendCylinder(std::vector<OpaqueMeshVertex> &verts, std::vector<uint32_t> &indices,
                    float radiusBottom, float radiusTop, float yBottom, float yTop,
                    uint32_t segments, float matId, float accentBottom, float accentTop,
                    bool capBottom, bool capTop)
{
	const float slope = (radiusBottom - radiusTop) / std::max(yTop - yBottom, 1e-4f);
	for (uint32_t i = 0; i < segments; ++i)
	{
		const float a0 = (2.0f * kPi * float(i)) / float(segments);
		const float a1 = (2.0f * kPi * float(i + 1)) / float(segments);
		const float c0 = std::cos(a0), s0 = std::sin(a0);
		const float c1 = std::cos(a1), s1 = std::sin(a1);

		const math::vec3 n0(c0, slope, s0);
		const math::vec3 n1(c1, slope, s1);

		AppendQuad(verts, indices,
		           MakeVertex({radiusBottom * c0, yBottom, radiusBottom * s0}, n0, matId, accentBottom),
		           MakeVertex({radiusBottom * c1, yBottom, radiusBottom * s1}, n1, matId, accentBottom),
		           MakeVertex({radiusTop * c1, yTop, radiusTop * s1}, n1, matId, accentTop),
		           MakeVertex({radiusTop * c0, yTop, radiusTop * s0}, n0, matId, accentTop));
	}

	if (capTop)
	{
		const uint32_t center = static_cast<uint32_t>(verts.size());
		verts.push_back(MakeVertex({0.0f, yTop, 0.0f}, {0.0f, 1.0f, 0.0f}, matId, accentTop));
		for (uint32_t i = 0; i <= segments; ++i)
		{
			const float a = (2.0f * kPi * float(i % segments)) / float(segments);
			verts.push_back(MakeVertex({radiusTop * std::cos(a), yTop, radiusTop * std::sin(a)}, {0.0f, 1.0f, 0.0f}, matId, accentTop));
		}
		for (uint32_t i = 0; i < segments; ++i)
		{
			indices.push_back(center);
			indices.push_back(center + 1 + i);
			indices.push_back(center + 2 + i);
		}
	}
	if (capBottom)
	{
		const uint32_t center = static_cast<uint32_t>(verts.size());
		verts.push_back(MakeVertex({0.0f, yBottom, 0.0f}, {0.0f, -1.0f, 0.0f}, matId, accentBottom));
		for (uint32_t i = 0; i <= segments; ++i)
		{
			const float a = (2.0f * kPi * float(i % segments)) / float(segments);
			verts.push_back(MakeVertex({radiusBottom * std::cos(a), yBottom, radiusBottom * std::sin(a)}, {0.0f, -1.0f, 0.0f}, matId, accentBottom));
		}
		for (uint32_t i = 0; i < segments; ++i)
		{
			indices.push_back(center);
			indices.push_back(center + 2 + i);
			indices.push_back(center + 1 + i);
		}
	}
}

// Sweeps a half-arch in the XY plane centered at (0, centerY, 0).
void AppendArch(std::vector<OpaqueMeshVertex> &verts, std::vector<uint32_t> &indices,
                float majorRadius, float minorRadius, float centerY,
                uint32_t arcSegments, uint32_t tubeSegments, float matId)
{
	const uint32_t ringStride = tubeSegments + 1;
	const uint32_t base       = static_cast<uint32_t>(verts.size());

	for (uint32_t i = 0; i <= arcSegments; ++i)
	{
		const float      u  = float(i) / float(arcSegments);
		const float      th = kPi * u;        // 0 (+X) -> PI (-X) over +Y
		const math::vec3 dir(std::cos(th), std::sin(th), 0.0f);
		const math::vec3 center = math::vec3(0.0f, centerY, 0.0f) + dir * majorRadius;
		const float      accent = 0.25f + 0.75f * std::sin(th);

		for (uint32_t j = 0; j <= tubeSegments; ++j)
		{
			const float      phi = (2.0f * kPi * float(j)) / float(tubeSegments);
			const math::vec3 n   = dir * std::cos(phi) + math::vec3(0.0f, 0.0f, std::sin(phi));
			verts.push_back(MakeVertex(center + n * minorRadius, n, matId, accent));
		}
	}

	for (uint32_t i = 0; i < arcSegments; ++i)
	{
		for (uint32_t j = 0; j < tubeSegments; ++j)
		{
			const uint32_t a = base + i * ringStride + j;
			const uint32_t b = a + ringStride;
			indices.push_back(a);
			indices.push_back(b);
			indices.push_back(b + 1);
			indices.push_back(a);
			indices.push_back(b + 1);
			indices.push_back(a + 1);
		}
	}
}

void AppendSphere(std::vector<OpaqueMeshVertex> &verts, std::vector<uint32_t> &indices,
                  math::vec3 center, float radius, uint32_t slices, uint32_t stacks, float matId)
{
	const uint32_t ringStride = slices + 1;
	const uint32_t base       = static_cast<uint32_t>(verts.size());

	for (uint32_t y = 0; y <= stacks; ++y)
	{
		const float v   = float(y) / float(stacks);
		const float phi = kPi * v;
		const float sp  = std::sin(phi);
		const float cp  = std::cos(phi);
		for (uint32_t x = 0; x <= slices; ++x)
		{
			const float      u  = float(x) / float(slices);
			const float      th = 2.0f * kPi * u;
			const math::vec3 n(sp * std::cos(th), cp, sp * std::sin(th));
			verts.push_back(MakeVertex(center + n * radius, n, matId, 1.0f - v));
		}
	}

	for (uint32_t y = 0; y < stacks; ++y)
	{
		for (uint32_t x = 0; x < slices; ++x)
		{
			const uint32_t a = base + y * ringStride + x;
			const uint32_t b = a + ringStride;
			indices.push_back(a);
			indices.push_back(b);
			indices.push_back(a + 1);
			indices.push_back(a + 1);
			indices.push_back(b);
			indices.push_back(b + 1);
		}
	}
}

// Builds a sleek studio AR occluder centered at the origin (~1.3m tall) so splats pass both in front of and behind it.
void BuildOccluderGeometry(std::vector<OpaqueMeshVertex> &verts, std::vector<uint32_t> &indices)
{
	// 1. Stepped dark anodized slate pedestal (y in [-0.72, -0.34]).
	AppendCylinder(verts, indices, 0.72f, 0.72f, -0.72f, -0.60f, 40, 0.0f, 0.10f, 0.38f, true, true);
	AppendCylinder(verts, indices, 0.72f, 0.56f, -0.60f, -0.48f, 40, 0.0f, 0.38f, 0.62f, false, false);
	AppendCylinder(verts, indices, 0.56f, 0.56f, -0.48f, -0.34f, 40, 0.0f, 0.55f, 0.90f, false, true);

	// 2. Sculptural half-arch framing the center opening (standing on pedestal top at y = -0.34).
	AppendArch(verts, indices, 0.44f, 0.085f, -0.34f, 36, 18, 0.0f);

	// 3. Suspended brushed metallic sphere centered inside the arch.
	AppendSphere(verts, indices, {0.0f, 0.06f, 0.0f}, 0.24f, 36, 22, 1.0f);
}

math::mat4 ModelMatrix(float timeSeconds, float upSign)
{
	const float yaw = 0.32f + 0.18f * std::sin(timeSeconds * 0.45f);
	const float c   = std::cos(yaw);
	const float s   = std::sin(yaw);
	const float bob = 0.025f * std::sin(timeSeconds * 1.3f);

	math::mat4 m(1.0f);
	m[0][0] = c;
	m[0][2] = -s;
	m[1][1] = upSign;
	m[2][0] = s;
	m[2][2] = c;
	m[3][1] = upSign * bob;
	return m;
}

OpaqueMeshRootAligned MakeOpaqueRoot(Device &device, Buffer vertexBuffer, const math::mat4 &view,
                                     const math::mat4 &projection, float timeSeconds)
{
	// Orient local +Y upward on screen across both standard +Y-up views and Y-flipped/-Y-up COLMAP views.
	// Row 1 of column-major view is camUp; its Y component times projection[1][1] gives clip-Y of world +Y.
	const float      upSign = (projection[1][1] * view[1][1] < 0.0f) ? -1.0f : 1.0f;
	const math::mat4 model  = ModelMatrix(timeSeconds, upSign);
	const math::mat4 mvp    = projection * view * model;

	// Camera world position for a rigid orthonormal view matrix: -R^T * t.
	const math::vec3 t(view[3][0], view[3][1], view[3][2]);
	const math::vec3 camPos(
	    -(view[0][0] * t.x + view[0][1] * t.y + view[0][2] * t.z),
	    -(view[1][0] * t.x + view[1][1] * t.y + view[1][2] * t.z),
	    -(view[2][0] * t.x + view[2][1] * t.y + view[2][2] * t.z));

	OpaqueMeshRootAligned root{};
	root.vertices = device.address(vertexBuffer);
	for (int i = 0; i < 4; ++i)
	{
		root.mvp0[i] = mvp[0][i];
		root.mvp1[i] = mvp[1][i];
		root.mvp2[i] = mvp[2][i];
		root.mvp3[i] = mvp[3][i];
	}
	// Rows of the affine model matrix (column-major glm -> row r is model[0..3][r]).
	for (int c = 0; c < 4; ++c)
	{
		root.model0[c] = model[c][0];
		root.model1[c] = model[c][1];
		root.model2[c] = model[c][2];
	}
	root.baseColor[0] = 0.24f;
	root.baseColor[1] = 0.28f;
	root.baseColor[2] = 0.34f;
	root.baseColor[3] = 1.0f;
	root.lightDir[0]  = 0.55f;
	root.lightDir[1]  = 0.78f;
	root.lightDir[2]  = 0.42f;
	root.lightDir[3]  = 0.0f;
	root.cameraPos[0] = camPos.x;
	root.cameraPos[1] = camPos.y;
	root.cameraPos[2] = camPos.z;
	root.cameraPos[3] = timeSeconds;
	return root;
}

template <class Handle>
void DestroyIfMade(Device &device, Handle &handle)
{
	if (handle.bits != 0)
	{
		device.destroy(handle);
		handle = {};
	}
}

}        // namespace

Result<DepthOccluder> DepthOccluder::Create(Device &device, Format colorFormat)
{
	DepthOccluder occluder;

	Result<ShaderLibrary> meshLib = device.loadShaderLibrary(embedded::kOpaqueMeshLibrary, "opaque mesh");
	if (!meshLib)
	{
		return std::unexpected(meshLib.error());
	}
	Result<ShaderLibrary> hizLib = device.loadShaderLibrary(embedded::kDepthHiZLibrary, "depth hi-z");
	if (!hizLib)
	{
		device.destroy(*meshLib);
		return std::unexpected(hizLib.error());
	}

	const auto keep = [](Pipeline &dst, const Result<Pipeline> &created) -> Result<void> {
		if (!created)
		{
			return std::unexpected(created.error());
		}
		dst = *created;
		return {};
	};

	// Depth-only prepass pipeline (0 color attachments, writes D32Float).
	Result<void> result = keep(occluder.m_depthPipeline,
	                           device.createPipeline(GraphicsPipelineDesc{
	                               .vertex       = {*meshLib, "opaqueVertex"},
	                               .raster       = {.cull = CullMode::None},
	                               .depthStencil = {.depthTest = true, .depthWrite = true, .depthCompare = CompareOp::Less},
	                               .depthFormat  = Format::D32Float,
	                               .label        = "occluder depth prepass"}));

	// Zero-overdraw shading pipeline (depthWrite=false, CompareOp::LessEqual handles projection Y-flip & FP invariance).
	if (result)
	{
		const std::array colors{ColorTarget{.format = colorFormat}};
		result = keep(occluder.m_shadePipeline,
		              device.createPipeline(GraphicsPipelineDesc{
		                  .vertex       = {*meshLib, "opaqueVertex"},
		                  .fragment     = {*meshLib, "opaqueFragment"},
		                  .raster       = {.cull = CullMode::None},
		                  .depthStencil = {.depthTest = true, .depthWrite = false, .depthCompare = CompareOp::LessOrEqual},
		                  .colors       = colors,
		                  .depthFormat  = Format::D32Float,
		                  .label        = "occluder opaque shade"}));
	}

	if (result)
	{
		result = keep(occluder.m_hizPipeline,
		              device.createPipeline(ComputePipelineDesc{
		                  .compute = {*hizLib, "reduceTileMaxDepth"},
		                  .label   = "depth hi-z max reduction"}));
	}

	device.destroy(*hizLib);
	device.destroy(*meshLib);

	if (!result)
	{
		occluder.Destroy(device);
		return std::unexpected(result.error());
	}

	std::vector<OpaqueMeshVertex> vertices;
	std::vector<uint32_t>         indices;
	BuildOccluderGeometry(vertices, indices);
	occluder.m_indexCount = static_cast<uint32_t>(indices.size());

	const std::span vertexSpan(vertices);
	const std::span indexSpan(indices);

	Result<Buffer> vb = device.createBuffer({.size = vertexSpan.size_bytes(), .usage = BufferUsage::None, .label = "occluder vertices"},
	                                        std::as_bytes(vertexSpan));
	if (!vb)
	{
		occluder.Destroy(device);
		return std::unexpected(vb.error());
	}
	occluder.m_vertexBuffer = *vb;

	Result<Buffer> ib = device.createBuffer({.size = indexSpan.size_bytes(), .usage = BufferUsage::Index, .label = "occluder indices"},
	                                        std::as_bytes(indexSpan));
	if (!ib)
	{
		occluder.Destroy(device);
		return std::unexpected(ib.error());
	}
	occluder.m_indexBuffer = *ib;
	occluder.m_meshBytes   = vertexSpan.size_bytes() + indexSpan.size_bytes();
	return occluder;
}

void DepthOccluder::Destroy(Device &device)
{
	DestroyTarget(device);
	DestroyIfMade(device, m_depthPipeline);
	DestroyIfMade(device, m_shadePipeline);
	DestroyIfMade(device, m_hizPipeline);
	DestroyIfMade(device, m_vertexBuffer);
	DestroyIfMade(device, m_indexBuffer);
	m_indexCount = 0;
	m_meshBytes  = 0;
}

void DepthOccluder::DestroyTarget(Device &device)
{
	if (m_extent.width != 0)
	{
		device.destroy(m_depthView);
	}
	m_depthView = {};
	DestroyIfMade(device, m_depthTexture);
	DestroyIfMade(device, m_tileMaxDepth);
	m_extent      = {};
	m_targetBytes = 0;
}

Result<void> DepthOccluder::Resize(Device &device, Extent2D extent)
{
	if (extent.width == 0 || extent.height == 0)
	{
		DestroyTarget(device);
		return {};
	}
	if (extent.width == m_extent.width && extent.height == m_extent.height)
	{
		return {};
	}
	DestroyTarget(device);

	Result<Texture> depth = device.createTexture({.format = Format::D32Float,
	                                              .extent = {extent.width, extent.height, 1},
	                                              .usage  = TextureUsage::DepthStencil | TextureUsage::Sampled,
	                                              .label  = "occluder depth"});
	if (!depth)
	{
		return std::unexpected(depth.error());
	}
	m_depthTexture = *depth;

	Result<ViewIndex> view = device.createView(m_depthTexture, {.aspect = TextureAspect::Depth});
	if (!view)
	{
		DestroyTarget(device);
		return std::unexpected(view.error());
	}
	m_depthView = *view;

	const uint64_t tileCount = uint64_t(TilesX(extent.width)) * TilesY(extent.height);
	const uint64_t hizBytes  = tileCount * sizeof(float);
	Result<Buffer> hiz       = device.createBuffer({.size = hizBytes, .usage = BufferUsage::ShaderWrite, .label = "occluder hi-z max depth"});
	if (!hiz)
	{
		// Keep m_extent non-zero momentarily only for DestroyTarget to destroy m_depthView cleanly.
		device.destroy(m_depthView);
		m_depthView = {};
		DestroyIfMade(device, m_depthTexture);
		return std::unexpected(hiz.error());
	}
	m_tileMaxDepth = *hiz;
	m_targetBytes  = uint64_t(extent.width) * extent.height * 4 + hizBytes;
	m_extent       = extent;
	return {};
}

void DepthOccluder::RecordDepthAndHiZ(Device &device, CommandList &list, const math::mat4 &view,
                                      const math::mat4 &projection, float timeSeconds)
{
	if (!Ready())
	{
		return;
	}
	const Rect2D   area{0, 0, m_extent.width, m_extent.height};
	const Viewport viewport{.width = static_cast<float>(m_extent.width), .height = static_cast<float>(m_extent.height)};
	const uint32_t tilesX = TilesX(m_extent.width);
	const uint32_t tilesY = TilesY(m_extent.height);

	list.beginScope("occluder depth+hi-z");

	// Pass 1: Depth-only opaque prepass (0 color attachments).
	const std::array toDepthWrite{
	    TextureBarrier{.texture   = m_depthTexture,
		               .srcStage  = Stage::DepthStencil | Stage::ComputeShader,
		               .dstStage  = Stage::DepthStencil,
		               .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite,
		               .oldLayout = Layout::Undefined,
		               .newLayout = Layout::DepthStencilWrite}};
	list.barrier({}, {}, toDepthWrite);

	list.beginRenderPass({.depth = {.texture = m_depthTexture, .load = LoadOp::Clear, .store = StoreOp::Store, .clearDepth = 1.0f},
	                      .area  = area,
	                      .label = "occluder depth prepass"});
	list.setViewport(viewport);
	list.setScissor(area);
	list.setPipeline(m_depthPipeline);
	list.setPrimitiveTopology(PrimitiveTopology::TriangleList);
	list.pushRoot(MakeOpaqueRoot(device, m_vertexBuffer, view, projection, timeSeconds));
	const std::array vertRead{ResourceAccess{.buffer = m_vertexBuffer, .stage = Stage::VertexShader, .access = Access::ShaderRead}};
	list.declareAccess(vertRead);
	list.drawIndexed(m_indexBuffer, IndexType::UInt32, m_indexCount);
	list.endRenderPass();

	// Transition depth to DepthStencilRead for Hi-Z reduction & ComputeRasterTile sampling.
	const std::array toDepthRead{
	    TextureBarrier{.texture   = m_depthTexture,
		               .srcStage  = Stage::DepthStencil,
		               .srcAccess = Access::DepthStencilWrite,
		               .dstStage  = Stage::ComputeShader,
		               .dstAccess = Access::ShaderRead,
		               .oldLayout = Layout::DepthStencilWrite,
		               .newLayout = Layout::DepthStencilRead}};
	const std::array hizStart{
	    GlobalBarrier{.srcStage  = Stage::ComputeShader,
		              .srcAccess = Access::ShaderRead | Access::ShaderWrite,
		              .dstStage  = Stage::ComputeShader,
		              .dstAccess = Access::ShaderWrite}};
	list.barrier(hizStart, {}, toDepthRead);

	const auto   unproject = DepthUnproject(projection);
	DepthHiZRoot hizRoot{
	    .tileMaxDepth   = device.address(m_tileMaxDepth),
	    .depthUnproject = {unproject[0], unproject[1], unproject[2], unproject[3]},
	    .size           = {m_extent.width, m_extent.height},
	    .tilesX         = tilesX,
	    .tilesY         = tilesY,
	    .depthView      = static_cast<uint32_t>(m_depthView)};

	list.setPipeline(m_hizPipeline);
	list.pushRoot(hizRoot);
	const std::array hizAccess{
	    ResourceAccess{.texture = m_depthTexture, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = m_tileMaxDepth, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}};
	list.declareAccess(hizAccess);
	list.dispatch(tilesX, tilesY, 1);

	const std::array hizDone{
	    GlobalBarrier{.srcStage  = Stage::ComputeShader,
		              .srcAccess = Access::ShaderWrite,
		              .dstStage  = Stage::ComputeShader,
		              .dstAccess = Access::ShaderRead}};
	list.barrier(hizDone);
	list.endScope();
}

void DepthOccluder::TransitionDepthForShading(CommandList &list)
{
	if (!Ready())
	{
		return;
	}
	const std::array toDepthWrite{
	    TextureBarrier{.texture   = m_depthTexture,
		               .srcStage  = Stage::ComputeShader,
		               .srcAccess = Access::ShaderRead,
		               .dstStage  = Stage::DepthStencil,
		               .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite,
		               .oldLayout = Layout::DepthStencilRead,
		               .newLayout = Layout::DepthStencilWrite}};
	list.barrier({}, {}, toDepthWrite);
}

void DepthOccluder::RecordOpaqueShade(Device &device, CommandList &list, const math::mat4 &view,
                                      const math::mat4 &projection, float timeSeconds)
{
	if (!Ready())
	{
		return;
	}
	list.setPipeline(m_shadePipeline);
	list.setPrimitiveTopology(PrimitiveTopology::TriangleList);
	list.pushRoot(MakeOpaqueRoot(device, m_vertexBuffer, view, projection, timeSeconds));
	const std::array vertRead{ResourceAccess{.buffer = m_vertexBuffer, .stage = Stage::VertexShader, .access = Access::ShaderRead}};
	list.declareAccess(vertRead);
	list.drawIndexed(m_indexBuffer, IndexType::UInt32, m_indexCount);
}

ComputeRasterDepthInput DepthOccluder::DepthInput(const math::mat4 &projection) const
{
	ComputeRasterDepthInput input{};
	const auto              unproject = DepthUnproject(projection);
	for (uint32_t i = 0; i < 4; ++i)
	{
		input.depthUnproject[i] = unproject[i];
	}
	input.depthTexture = m_depthTexture;
	input.depthView    = m_depthView;
	input.tileMaxDepth = m_tileMaxDepth;
	input.enabled      = m_depthTexture.bits != 0 && m_tileMaxDepth.bits != 0;
	return input;
}

std::span<const std::byte> DepthHiZShaderLibrary()
{
	return embedded::kDepthHiZLibrary;
}

}        // namespace msplat::rojo
