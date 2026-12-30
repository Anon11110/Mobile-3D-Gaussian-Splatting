#include "depth_occluder.h"
#include "frame.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "splat_types.h"
#include "test_support.h"
#include "transmittance_raster.h"
#include "view.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using namespace msplat::rojo::renderer;
using msplat::rojo::ComputeRaster;
using msplat::rojo::DepthOccluder;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using msplat::rojo::TransmittanceRaster;

namespace
{

constexpr uint32_t kSize     = 64;
constexpr uint32_t kRowPitch = kSize * 4;

using Color = std::array<float, 4>;
using Image = std::vector<uint8_t>;

RasterSplat Disc(float x, float y, float radius, const Color &color)
{
	return RasterSplat::Make({x, y}, 0.5f, {radius, 0.0f}, {0.0f, radius}, color);
}

int MaxDiff(const Image &a, const Image &b)
{
	int diff = a.size() == b.size() ? 0 : 255;
	for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
	{
		diff = std::max(diff, std::abs(int(a[i]) - int(b[i])));
	}
	return diff;
}

msplat::engine::SplatSoA MakeDemoCloud(uint32_t count)
{
	constexpr float          kShC0 = 0.28209479177387814f;
	msplat::engine::SplatSoA soa;
	soa.Resize(count, 0);
	std::mt19937                          rng(42);
	std::uniform_real_distribution<float> xy(-0.85f, 0.85f);
	std::uniform_real_distribution<float> z(-0.9f, 0.9f);
	std::uniform_real_distribution<float> c(0.2f, 1.0f);
	for (uint32_t i = 0; i < count; ++i)
	{
		soa.posX[i]   = xy(rng);
		soa.posY[i]   = xy(rng);
		soa.posZ[i]   = z(rng);
		soa.scaleX[i] = soa.scaleY[i] = soa.scaleZ[i] = std::log(0.08f);
		soa.rotX[i]                                   = 1.0f;
		soa.opacity[i]                                = std::log(0.85f / 0.15f);
		soa.fDc0[i]                                   = (c(rng) - 0.5f) / kShC0;
		soa.fDc1[i]                                   = (c(rng) - 0.5f) / kShC0;
		soa.fDc2[i]                                   = (c(rng) - 0.5f) / kShC0;
	}
	return soa;
}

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

msplat::math::mat4 MakePerspective(float nearZ, float farZ)
{
	msplat::math::mat4 proj(0.0f);
	proj[0][0] = 1.0f;
	proj[1][1] = 1.0f;
	proj[2][2] = -farZ / (farZ - nearZ);
	proj[2][3] = -1.0f;
	proj[3][2] = -(farZ * nearZ) / (farZ - nearZ);
	proj[3][3] = 0.0f;
	return proj;
}

}        // namespace

ROJO_TEST(ppw_tbdr_depth_unproject_contract)
{
	const float              nearZ     = 0.1f;
	const float              farZ      = 100.0f;
	const msplat::math::mat4 proj      = MakePerspective(nearZ, farZ);
	const auto               u         = DepthOccluder::DepthUnproject(proj);
	auto                     unproject = [&](float ndcZ) { return (u[0] - ndcZ * u[1]) / (u[2] - ndcZ * u[3]); };
	ROJO_ASSERT(std::abs(unproject(0.0f) - nearZ) < 1e-5f);
	ROJO_ASSERT(std::abs(unproject(1.0f) - farZ) < 1e-3f);
	return true;
}

ROJO_TEST(TbdrTransmittanceSinglePassMatchesMultiPass)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	Result<TransmittanceRaster> raster = TransmittanceRaster::Create(device, Format::RGBA8Unorm);
	ROJO_ASSERT(raster.has_value());
	ROJO_ASSERT(raster->Resize(device, {kSize, kSize}).has_value());

	if (!device.capabilities().colorAttachmentRead)
	{
		ROJO_ASSERT(!raster->CanDrawTbdrSinglePass());
		raster->Destroy(device);
		return true;
	}
	ROJO_ASSERT(raster->CanDrawTbdrSinglePass());

	// Mix translucent overlaps and an opaque-ish foreground disc so stencil saturation marking triggers across chunks.
	const std::vector<RasterSplat> splats{
	    Disc(0.0f, 0.0f, 1.1f, {1.0f, 0.1f, 0.1f, 0.9f}),
	    Disc(-0.35f, 0.25f, 0.65f, {0.1f, 0.9f, 0.2f, 0.7f}),
	    Disc(0.35f, -0.25f, 0.65f, {0.1f, 0.2f, 1.0f, 0.8f}),
	    Disc(0.0f, 0.0f, 0.55f, {0.95f, 0.85f, 0.1f, 0.82f}),
	    Disc(-0.5f, -0.45f, 0.45f, {0.8f, 0.2f, 0.9f, 0.65f}),
	    Disc(0.45f, 0.45f, 0.50f, {0.2f, 0.9f, 0.9f, 0.75f}),
	};
	std::vector<uint32_t> indices(splats.size());
	for (uint32_t i = 0; i < splats.size(); ++i)
	{
		indices[i] = i;
	}
	const uint32_t count = static_cast<uint32_t>(splats.size());
	const Color    clear{0.12f, 0.18f, 0.26f, 1.0f};

	Buffer  splatBuf  = device.createBuffer({.size = std::span(splats).size_bytes(), .memory = Memory::Upload, .label = "tbdr splats"}, std::as_bytes(std::span(splats))).value();
	Buffer  indexBuf  = device.createBuffer({.size = std::span(indices).size_bytes(), .memory = Memory::Upload, .label = "tbdr indices"}, std::as_bytes(std::span(indices))).value();
	Buffer  countBuf  = device.createBuffer({.size = sizeof(uint32_t), .memory = Memory::Upload, .label = "tbdr count"}, std::as_bytes(std::span(&count, 1))).value();
	Texture multiTex  = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "multi"}).value();
	Texture tbdrTex   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "tbdr"}).value();
	Buffer  multiBack = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "multi back"}).value();
	Buffer  tbdrBack  = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "tbdr back"}).value();
	Fence   fence     = device.createFence(0, "tbdr done").value();

	uint64_t frame = 0;
	for (uint32_t chunks : {1u, 3u, 4u, 8u})
	{
		for (float threshold : {0.01f, 0.35f, 1.001f})
		{
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "tbdr compare");
			raster->WriteDrawArgs(device, list, countBuf, chunks);
			list.barrier(std::array{GlobalBarrier{.srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::VertexShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs}});

			// Reference multi-pass path
			raster->Rasterize(device, list, indexBuf, splatBuf, countBuf, threshold);
			const std::array toMulti{TextureBarrier{.texture = multiTex, .srcStage = Stage::ColorAttachment, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
			list.barrier({}, {}, toMulti);
			const std::array multiColors{ColorAttachment{.texture = multiTex, .load = LoadOp::Clear, .clear = {clear[0], clear[1], clear[2], clear[3]}}};
			list.beginRenderPass({.colors = multiColors, .area = {0, 0, kSize, kSize}, .label = "multi composite"});
			list.setViewport({.width = float(kSize), .height = float(kSize)});
			list.setScissor({0, 0, kSize, kSize});
			raster->Composite(device, list);
			list.endRenderPass();

			// Single-pass TBDR path (Transient + AttachmentRead + StoreOp::DontCare)
			raster->DrawTbdrSinglePass(device, list, tbdrTex, {kSize, kSize}, indexBuf, splatBuf, countBuf, threshold, clear);

			const std::array toCopy{
			    TextureBarrier{.texture = multiTex, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc},
			    TextureBarrier{.texture = tbdrTex, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
			list.barrier({}, {}, toCopy);
			list.copyTextureToBuffer(multiTex, {.extent = {kSize, kSize, 1}}, multiBack, {.rowPitch = kRowPitch});
			list.copyTextureToBuffer(tbdrTex, {.extent = {kSize, kSize, 1}}, tbdrBack, {.rowPitch = kRowPitch});

			Submit(device, list, fence, ++frame);
			device.wait({fence, frame}, UINT64_MAX);

#ifndef MSPLAT_ROJO_NULL
			Image multiImg(kRowPitch * kSize);
			Image tbdrImg(kRowPitch * kSize);
			std::memcpy(multiImg.data(), device.cpuPointer(multiBack), multiImg.size());
			std::memcpy(tbdrImg.data(), device.cpuPointer(tbdrBack), tbdrImg.size());
			const int diff = MaxDiff(multiImg, tbdrImg);
			if (diff > 2)
			{
				std::cerr << "TBDR single-pass vs multi-pass mismatch (chunks=" << chunks << ", threshold=" << threshold << "): max diff=" << diff << std::endl;
				return false;
			}
#endif
		}
	}

	device.destroy(fence);
	device.destroy(tbdrBack);
	device.destroy(multiBack);
	device.destroy(tbdrTex);
	device.destroy(multiTex);
	device.destroy(countBuf);
	device.destroy(indexBuf);
	device.destroy(splatBuf);
	raster->Destroy(device);
	return true;
}

ROJO_TEST(DepthHiZMaxLinearDepthExact)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	// 2x2 super-tiles (64x32):
	//  tile (0,0): uniform near depth (d = 0.5)
	//  tile (1,0): near depth (d = 0.5) with one far pixel (d = 0.9)
	//  tile (0,1): near depth (d = 0.2) with one background pixel (d = 1.0 -> 1e30)
	//  tile (1,1): all background (d = 1.0 -> 1e30)
	constexpr uint32_t       kW    = 64;
	constexpr uint32_t       kH    = 32;
	constexpr uint32_t       kTx   = kW / ComputeRaster::kTileWidth;
	constexpr uint32_t       kTy   = kH / ComputeRaster::kTileHeight;
	const float              nearZ = 0.1f;
	const float              farZ  = 100.0f;
	const msplat::math::mat4 proj  = MakePerspective(nearZ, farZ);
	const auto               u     = DepthOccluder::DepthUnproject(proj);
	auto                     linZ  = [&](float d) { return (u[0] - d * u[1]) / (u[2] - d * u[3]); };

	Result<ShaderLibrary> hizLib = device.loadShaderLibrary(msplat::rojo::DepthHiZShaderLibrary(), "depth hi-z test");
	ROJO_ASSERT(hizLib.has_value());
	Result<Pipeline> hizPipe = device.createPipeline(ComputePipelineDesc{.compute = {*hizLib, "reduceTileMaxDepth"}, .label = "hiz test"});
	device.destroy(*hizLib);
	ROJO_ASSERT(hizPipe.has_value());

	// Depth-write helper using fullscreenVertex (z = 0) with viewport minDepth=maxDepth=d + scissor rect.
	// Avoids relying on partial LoadOp::Clear renderArea (Metal 4 clears the entire attachment).
	Result<ShaderLibrary> fsLib = device.loadShaderLibrary(msplat::rojo::TransmittanceFullscreenLibrary(), "hiz fs");
	ROJO_ASSERT(fsLib.has_value());
	Result<Pipeline> depthFillPipe = device.createPipeline(GraphicsPipelineDesc{
	    .vertex       = {*fsLib, "fullscreenVertex"},
	    .raster       = {.cull = CullMode::None},
	    .depthStencil = {.depthTest = true, .depthWrite = true, .depthCompare = CompareOp::Always},
	    .depthFormat  = Format::D32Float,
	    .label        = "hiz depth fill"});
	device.destroy(*fsLib);
	ROJO_ASSERT(depthFillPipe.has_value());

	Texture   depthTex  = device.createTexture({.format = Format::D32Float, .extent = {kW, kH, 1}, .usage = TextureUsage::DepthStencil | TextureUsage::Sampled, .label = "hiz depth"}).value();
	ViewIndex depthView = device.createView(depthTex, {.aspect = TextureAspect::Depth}).value();
	Buffer    tileMax   = device.createBuffer({.size = kTx * kTy * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "hiz max"}).value();
	Buffer    readback  = device.createBuffer({.size = kTx * kTy * sizeof(float), .memory = Memory::Readback, .label = "hiz readback"}).value();
	Fence     fence     = device.createFence(0, "hiz done").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "hiz exact");

	// Clear entire depth image to background 1.0, then overwrite exact sub-rects via scissor + viewport depth range.
	const std::array toWrite{TextureBarrier{.texture = depthTex, .dstStage = Stage::DepthStencil, .dstAccess = Access::DepthStencilRead | Access::DepthStencilWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::DepthStencilWrite}};
	list.barrier({}, {}, toWrite);
	list.beginRenderPass({.depth = {.texture = depthTex, .load = LoadOp::Clear, .store = StoreOp::Store, .clearDepth = 1.0f}, .area = {0, 0, kW, kH}, .label = "fill patches"});
	list.setPipeline(*depthFillPipe);
	list.setPrimitiveTopology(PrimitiveTopology::TriangleList);
	auto fillRect = [&](Rect2D rect, float d) {
		list.setViewport({.width = float(kW), .height = float(kH), .minDepth = d, .maxDepth = d});
		list.setScissor(rect);
		list.draw(3);
	};
	fillRect({0, 0, 32, 16}, 0.5f);         // tile (0,0): uniform 0.5
	fillRect({32, 0, 32, 16}, 0.5f);        // tile (1,0): mostly 0.5...
	fillRect({40, 5, 1, 1}, 0.9f);          // ...with one 0.9 pixel -> max = linZ(0.9)
	fillRect({0, 16, 31, 16}, 0.2f);        // tile (0,1): mostly 0.2, last column left at 1.0 -> max = 1e30
	list.endRenderPass();

	const std::array toRead{TextureBarrier{.texture = depthTex, .srcStage = Stage::DepthStencil, .srcAccess = Access::DepthStencilWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead, .oldLayout = Layout::DepthStencilWrite, .newLayout = Layout::DepthStencilRead}};
	list.barrier({}, {}, toRead);

	DepthHiZRoot root{
	    .tileMaxDepth   = device.address(tileMax),
	    .depthUnproject = {u[0], u[1], u[2], u[3]},
	    .size           = {kW, kH},
	    .tilesX         = kTx,
	    .tilesY         = kTy,
	    .depthView      = static_cast<uint32_t>(depthView)};
	list.setPipeline(*hizPipe);
	list.pushRoot(root);
	list.declareAccess(std::array{
	    ResourceAccess{.texture = depthTex, .stage = Stage::ComputeShader, .access = Access::ShaderRead},
	    ResourceAccess{.buffer = tileMax, .stage = Stage::ComputeShader, .access = Access::ShaderWrite}});
	list.dispatch(kTx, kTy, 1);

	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(tileMax, 0, readback, 0, kTx * kTy * sizeof(float));
	SubmitAndWait(device, list, fence);

#ifndef MSPLAT_ROJO_NULL
	float results[4]{};
	std::memcpy(results, device.cpuPointer(readback), sizeof(results));
	const float exp00 = linZ(0.5f);
	const float exp10 = linZ(0.9f);
	bool        ok    = std::abs(results[0] - exp00) < 1e-4f * exp00 &&
	                    std::abs(results[1] - exp10) < 1e-4f * exp10 &&
	                    results[2] >= 1e29f &&
	                    results[3] >= 1e29f;
	if (!ok)
	{
		std::cerr << "HiZ results: [" << results[0] << ", " << results[1] << ", " << results[2] << ", " << results[3]
		          << "] expected: [" << exp00 << ", " << exp10 << ", >=1e29, >=1e29]" << std::endl;
	}
#else
	const bool ok = true;
#endif

	device.destroy(fence);
	device.destroy(readback);
	device.destroy(tileMax);
	device.destroy(depthView);
	device.destroy(depthTex);
	device.destroy(*depthFillPipe);
	device.destroy(*hizPipe);
	ROJO_ASSERT(ok);
	return true;
}

ROJO_TEST(DepthOccluderPrepassAndShadeClean)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D extent{128, 96};
	const uint32_t rowPitch = (extent.width * 4 + 255) / 256 * 256;

	SplatScene     scene     = SplatScene::Create(device, MakeDemoCloud(200)).value();
	SplatRenderer  renderer  = SplatRenderer::Create(device, scene.Count(), kColorFormat).value();
	DepthOccluder  occluder  = DepthOccluder::Create(device, kColorFormat).value();
	DepthComposite depthComp = DepthComposite::Create(device, kColorFormat).value();
	ROJO_ASSERT(occluder.Resize(device, extent).has_value());
	ROJO_ASSERT(occluder.Ready());
	ROJO_ASSERT(occluder.GpuMemoryBytes() > 0);

	SplatSettings settings{.technique = SplatTechnique::ComputeRaster, .demoOccluder = true};
	ROJO_ASSERT(renderer.Resize(device, extent, settings, &scene.Positions()).has_value());

	Options options;
	options.cameraPosition           = {0.0f, 0.0f, 3.0f};
	options.cameraTarget             = {0.0f, 0.0f, 0.0f};
	options.size                     = extent;
	const msplat::app::Camera camera = MakeCamera(options);

	Texture target   = device.createTexture({.format = kColorFormat, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "occ target"}).value();
	Buffer  readback = device.createBuffer({.size = uint64_t(rowPitch) * extent.height, .memory = Memory::Readback, .label = "occ readback"}).value();
	Fence   fence    = device.createFence(0, "occ done").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "occluder unified");
	RecordSplats(device, list, renderer, scene, camera, target, extent, settings, nullptr, &occluder, &depthComp, 0.25f);
	const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(target, {.extent = {extent.width, extent.height, 1}}, readback, {.rowPitch = rowPitch});
	SubmitAndWait(device, list, fence);

#ifndef MSPLAT_ROJO_NULL
	const auto *bytes = reinterpret_cast<const uint8_t *>(device.cpuPointer(readback));
	uint32_t    litPx = 0;
	for (uint32_t y = 0; y < extent.height; ++y)
	{
		for (uint32_t x = 0; x < extent.width; ++x)
		{
			const uint8_t *px = bytes + y * rowPitch + x * 4;
			if (px[0] > 10 || px[1] > 10 || px[2] > 10)
			{
				++litPx;
			}
		}
	}
	ROJO_ASSERT(litPx > 500);
#endif

	device.destroy(fence);
	device.destroy(readback);
	device.destroy(target);
	depthComp.Destroy(device);
	occluder.Destroy(device);
	renderer.Destroy(device);
	scene.Destroy(device);
	return true;
}
