#include "compute_raster.h"
#include "splat_precompute.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <msplat/core/math/math.h>
#include <msplat/engine/splat/splat_soa.h>
#include <optional>
#include <random>
#include <vector>

namespace
{

using msplat::engine::SplatSoA;
using msplat::rojo::ComputeRaster;
using msplat::rojo::ComputeRasterDepthInput;
using msplat::rojo::ComputeRasterSettings;
using msplat::rojo::ComputeRasterStats;
using msplat::rojo::kFoveationFlagVisOverlay;
using msplat::rojo::MakeSplatFrame;
using msplat::rojo::SplatFrame;
using msplat::rojo::SplatInputs;
using msplat::rojo::SplatScene;
using msplat::rojo::test::kComputeToCopy;
using msplat::rojo::test::Submit;
using msplat::rojo::test::SubmitAndWait;
using msplat::rojo::test::TestDevice;
using msplat::rojo::test::Transfer;
using namespace rojoRHI;

constexpr float kShC0 = 0.28209479177387814f;

uint32_t TilesX(uint32_t width)
{
	return (width + ComputeRaster::kTileWidth - 1u) / ComputeRaster::kTileWidth;
}

uint32_t TilesY(uint32_t height)
{
	return (height + ComputeRaster::kTileHeight - 1u) / ComputeRaster::kTileHeight;
}

msplat::math::mat4 MakePerspective(Extent2D extent, float nearZ = 0.1f, float farZ = 100.0f)
{
	const float        aspect = static_cast<float>(extent.width) / static_cast<float>(extent.height);
	glm::mat4          p      = glm::perspectiveRH_ZO(glm::radians(60.0f), aspect, nearZ, farZ);
	msplat::math::mat4 out;
	std::memcpy(&out[0][0], &p[0][0], sizeof(out));
	return out;
}

SplatFrame MakeCameraFrame(Extent2D extent, const msplat::math::mat4 &proj)
{
	const msplat::math::mat4 view = msplat::math::Identity();
	SplatFrame               f    = MakeSplatFrame(view, proj, msplat::math::vec3(0.0f, 0.0f, 0.0f), extent);
	f.enableSplatFilter           = 0;
	f.maxSplatRadius              = 2048.0f;
	return f;
}

// Places a round Gaussian centered at pixel (px, py) at linear view depth `depth` with pixel sigma `sigmaPx`.
struct SplatBuilder
{
	struct Entry
	{
		float pos[3];
		float scale[3];
		float rgb[3];
		float alpha;
		bool  withSh;
	};
	std::vector<Entry> entries;

	void AddAtPixel(const SplatFrame &frame, float px, float py, float depth, float sigmaPx,
	                std::array<float, 3> rgb, float alpha, bool withSh = false)
	{
		// screenPos.x = (ndc.x * 0.5 + 0.5) * width, screenPos.y = (-ndc.y * 0.5 + 0.5) * height
		const float ndcX = (px / frame.viewport[0]) * 2.0f - 1.0f;
		const float ndcY = 1.0f - (py / frame.viewport[1]) * 2.0f;
		// With view = Identity: viewPos = (x, y, -depth), clip.x = P00 * x, clip.w = depth => x = ndcX * depth / P00
		const float p00    = frame.projection[0];
		const float p11    = frame.projection[5];
		const float x      = ndcX * depth / p00;
		const float y      = ndcY * depth / p11;
		const float sigmaW = sigmaPx * depth / std::abs(frame.focal[0]);
		entries.push_back({{x, y, -depth}, {sigmaW, sigmaW, sigmaW}, {rgb[0], rgb[1], rgb[2]}, alpha, withSh});
	}

	SplatSoA Build(uint32_t shCoeffs = 0) const
	{
		SplatSoA soa;
		soa.Resize(static_cast<uint32_t>(entries.size()), shCoeffs);
		for (uint32_t i = 0; i < entries.size(); ++i)
		{
			const Entry &e = entries[i];
			soa.posX[i]    = e.pos[0];
			soa.posY[i]    = e.pos[1];
			soa.posZ[i]    = e.pos[2];
			soa.scaleX[i]  = std::log(std::max(e.scale[0], 1e-6f));
			soa.scaleY[i]  = std::log(std::max(e.scale[1], 1e-6f));
			soa.scaleZ[i]  = std::log(std::max(e.scale[2], 1e-6f));
			soa.rotX[i]    = 1.0f;        // rot_0 = w
			soa.rotY[i]    = 0.0f;
			soa.rotZ[i]    = 0.0f;
			soa.rotW[i]    = 0.0f;
			const float a  = std::clamp(e.alpha, 1e-4f, 0.9999f);
			soa.opacity[i] = std::log(a / (1.0f - a));
			soa.fDc0[i]    = (e.rgb[0] - 0.5f) / kShC0;
			soa.fDc1[i]    = (e.rgb[1] - 0.5f) / kShC0;
			soa.fDc2[i]    = (e.rgb[2] - 0.5f) / kShC0;
			if (shCoeffs > 0 && e.withSh)
			{
				for (uint32_t c = 0; c < shCoeffs; ++c)
				{
					soa.fRest[size_t(i) * shCoeffs + c] = (c % 2 == 0) ? 0.12f : -0.08f;
				}
			}
		}
		return soa;
	}
};

struct RenderResult
{
	std::vector<uint8_t> pixels;        // RGBA8 composited image
	uint32_t             counter = 0;
	ComputeRasterStats   stats{};
};

std::optional<RenderResult> RenderFrames(Device &device, const SplatScene &scene, Extent2D extent,
                                         const SplatFrame &frame, const ComputeRasterSettings &settings,
                                         uint32_t frameCount = 1, ClearColor clear = {0.0f, 0.0f, 0.0f, 1.0f},
                                         const ComputeRasterDepthInput *depth = nullptr)
{
	Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, std::max(scene.Count(), 1u), settings);
	if (!raster)
	{
		std::cerr << "Create failed: " << raster.error().message << std::endl;
		return std::nullopt;
	}

	const uint32_t rowPitch = (extent.width * 4u + 255u) / 256u * 256u;
	const Texture  target   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "ppw target"}).value();
	const Buffer   pixels   = device.createBuffer({.size = uint64_t(rowPitch) * extent.height, .memory = Memory::Readback, .label = "ppw pixels"}).value();
	const Fence    fence    = device.createFence(0, "ppw fence").value();

	RenderResult out{};
	uint64_t     fenceVal = 0;
	{
		Transfer transfer(device);
		for (uint32_t f = 0; f < frameCount; ++f)
		{
			if (!raster->Resize(device, extent))
			{
				raster->Destroy(device);
				device.destroy(fence);
				device.destroy(pixels);
				device.destroy(target);
				return std::nullopt;
			}
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "ppw compute");
			raster->Rasterize(device, list, scene.Inputs(list), frame, depth);

			const std::array toTarget{TextureBarrier{.texture   = target,
			                                         .dstStage  = Stage::ColorAttachment,
			                                         .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite,
			                                         .oldLayout = Layout::Undefined,
			                                         .newLayout = Layout::ColorAttachment}};
			list.barrier({}, {}, toTarget);
			const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = clear}};
			list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "ppw composite"});
			list.setViewport({.width = float(extent.width), .height = float(extent.height)});
			list.setScissor({0, 0, extent.width, extent.height});
			raster->Composite(device, list);
			list.endRenderPass();

			const bool isLast = (f + 1u == frameCount);
			Buffer     counterRb{};
			if (isLast)
			{
				const std::array toCopy{TextureBarrier{.texture   = target,
				                                       .srcStage  = Stage::ColorAttachment,
				                                       .srcAccess = Access::ColorAttachmentWrite,
				                                       .dstStage  = Stage::Copy,
				                                       .dstAccess = Access::CopyRead,
				                                       .oldLayout = Layout::ColorAttachment,
				                                       .newLayout = Layout::CopySrc}};
				list.barrier(std::array{kComputeToCopy}, {}, toCopy);
				list.copyTextureToBuffer(target, {.extent = {extent.width, extent.height, 1}}, pixels, {.rowPitch = rowPitch});
				counterRb = transfer.Readback(list, raster->Instances().counter, sizeof(uint32_t));
			}
			Submit(device, list, fence, ++fenceVal);
			device.wait({fence, fenceVal}, UINT64_MAX);

			if (isLast)
			{
				out.counter = transfer.Read<uint32_t>(counterRb, 1)[0];
				out.pixels.resize(size_t(extent.width) * extent.height * 4u);
				for (uint32_t row = 0; row < extent.height; ++row)
				{
					std::memcpy(out.pixels.data() + size_t(row) * extent.width * 4u,
					            device.cpuPointer(pixels) + size_t(row) * rowPitch,
					            size_t(extent.width) * 4u);
				}
			}
		}
		// One final Resize after the last frame to latch the async stats ring.
		if (raster->Resize(device, extent))
		{
			out.stats = raster->LatestStats();
		}
	}

	device.destroy(fence);
	device.destroy(pixels);
	device.destroy(target);
	raster->Destroy(device);
	return out;
}

uint32_t ComputeTileRateRef(Extent2D extent, const SplatFrame &frame, uint32_t tileX, uint32_t tileY)
{
	if (!(frame.foveaOuterRadius > 0.0f))
	{
		return 0u;
	}
	const float w   = static_cast<float>(extent.width);
	const float h   = static_cast<float>(extent.height);
	const float tcX = static_cast<float>(tileX * ComputeRaster::kTileWidth) + 0.5f * static_cast<float>(ComputeRaster::kTileWidth);
	const float tcY = static_cast<float>(tileY * ComputeRaster::kTileHeight) + 0.5f * static_cast<float>(ComputeRaster::kTileHeight);
	const float gx  = frame.foveaCenter[0] * w;
	const float gy  = frame.foveaCenter[1] * h;
	const float rx  = (tcX - gx) / (1.15f * h);
	const float ry  = (tcY - gy) / h;
	const float r   = std::sqrt(rx * rx + ry * ry) * 2.0f;
	if (r <= frame.foveaInnerRadius)
	{
		return 0u;
	}
	if (r <= frame.foveaOuterRadius)
	{
		return 1u;
	}
	return 2u;
}

float LinearDepthToNdc(const msplat::math::mat4 &proj, float linearZ)
{
	// clip.z = P[2][2] * (-linearZ) + P[3][2], clip.w = P[2][3] * (-linearZ) + P[3][3]
	const float vz = -linearZ;
	const float cz = proj[2][2] * vz + proj[3][2];
	const float cw = proj[2][3] * vz + proj[3][3];
	return cz / cw;
}

}        // namespace

// Wave P0 contract check.
ROJO_TEST(ppw_compute_contract)
{
	SplatFrame frame{};
	ROJO_ASSERT(std::abs(frame.ellipseTightness - 1.0f) < 1e-6f);
	ROJO_ASSERT(std::abs(frame.transmittanceStop - (1.0f / 255.0f)) < 1e-6f);
	ROJO_ASSERT(frame.foveaInnerRadius == 0.0f && frame.foveaOuterRadius == 0.0f);
	ROJO_ASSERT(frame.foveationFlags == 0u);

	ComputeRasterStats stats{};
	ROJO_ASSERT(!stats.valid);
	ROJO_ASSERT_EQ(ComputeRaster::DepthBits(1800u, 32u), 21u);
	ROJO_ASSERT_EQ(ComputeRaster::DepthBits(1800u, 24u), 13u);
	ROJO_ASSERT_EQ(ComputeRaster::DepthBits(4080u, 24u), 12u);
	return true;
}

// SDR RGBA8Unorm default vs opt-in HDR RGBA16Float, and clear-free empty tile overwriting across consecutive frames.
ROJO_TEST(ComputePpwSdrAndHdrOutputAndClearFree)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{128, 64};
	const msplat::math::mat4 proj  = MakePerspective(extent);
	const SplatFrame         frame = MakeCameraFrame(extent, proj);

	SplatBuilder builder;
	builder.AddAtPixel(frame, 16.0f, 8.0f, 4.0f, 4.0f, {0.9f, 0.2f, 0.1f}, 0.95f);
	const SplatSoA soa   = builder.Build();
	SplatScene     scene = SplatScene::Create(device, soa).value();

	Result<ComputeRaster> sdr = ComputeRaster::Create(device, Format::RGBA8Unorm, scene.Count(), {.hdrOutput = false});
	Result<ComputeRaster> hdr = ComputeRaster::Create(device, Format::RGBA8Unorm, scene.Count(), {.hdrOutput = true});
	ROJO_ASSERT(sdr.has_value() && hdr.has_value());
	ROJO_ASSERT(sdr->OutputFormat() == Format::RGBA8Unorm);
	ROJO_ASSERT(hdr->OutputFormat() == Format::RGBA16Float);
	ROJO_ASSERT(sdr->Resize(device, extent).has_value());
	ROJO_ASSERT(hdr->Resize(device, extent).has_value());
	ROJO_ASSERT(hdr->GpuMemoryBytes() == sdr->GpuMemoryBytes() + uint64_t(extent.width) * extent.height * 4u);

	// Frame 1 renders a splat in tile (0,0); Frame 2 looks away (0 active tiles) on the SAME ComputeRaster.
	// Without clearTexture, empty tiles MUST still overwrite stale m_output pixels with (0,0,0,0) so the clear color shows cleanly!
	SplatFrame away = frame;
	away.view[10]   = -1.0f;        // Flip Z so the splat is behind the camera

	const uint32_t   rowPitch = (extent.width * 4u + 255u) / 256u * 256u;
	const Texture    target   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "cf target"}).value();
	const Buffer     pixels   = device.createBuffer({.size = uint64_t(rowPitch) * extent.height, .memory = Memory::Readback, .label = "cf pixels"}).value();
	const Fence      fence    = device.createFence(0, "cf fence").value();
	const ClearColor bg{0.25f, 0.50f, 0.75f, 1.0f};
	uint64_t         fv = 0;

	for (const SplatFrame &cur : {frame, away})
	{
		ROJO_ASSERT(sdr->Resize(device, extent).has_value());
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "clear free");
		sdr->Rasterize(device, list, scene.Inputs(list), cur);
		const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
		list.barrier({}, {}, toTarget);
		const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = bg}};
		list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "cf comp"});
		list.setViewport({.width = float(extent.width), .height = float(extent.height)});
		list.setScissor({0, 0, extent.width, extent.height});
		sdr->Composite(device, list);
		list.endRenderPass();
		const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(target, {.extent = {extent.width, extent.height, 1}}, pixels, {.rowPitch = rowPitch});
		Submit(device, list, fence, ++fv);
		device.wait({fence, fv}, UINT64_MAX);
	}

#ifndef MSPLAT_ROJO_NULL
	// After the empty second frame, EVERY pixel (including tile (0,0) which had the red splat on frame 1) must match bg!
	const std::byte *ptr = device.cpuPointer(pixels);
	const uint8_t    bgR = static_cast<uint8_t>(std::lround(bg.r * 255.0f));
	const uint8_t    bgG = static_cast<uint8_t>(std::lround(bg.g * 255.0f));
	const uint8_t    bgB = static_cast<uint8_t>(std::lround(bg.b * 255.0f));
	for (uint32_t y = 0; y < extent.height; ++y)
	{
		const auto *row = reinterpret_cast<const uint8_t *>(ptr + size_t(y) * rowPitch);
		for (uint32_t x = 0; x < extent.width; ++x)
		{
			ROJO_ASSERT(std::abs(int(row[x * 4 + 0]) - int(bgR)) <= 1);
			ROJO_ASSERT(std::abs(int(row[x * 4 + 1]) - int(bgG)) <= 1);
			ROJO_ASSERT(std::abs(int(row[x * 4 + 2]) - int(bgB)) <= 1);
		}
	}
#endif

	device.destroy(fence);
	device.destroy(pixels);
	device.destroy(target);
	hdr->Destroy(device);
	sdr->Destroy(device);
	scene.Destroy(device);
	return true;
}

// Foveated 32x16 super-tile rasterizer: bit-exact inner fovea (0 diff vs non-foveated), exact 2x1 / 2x2 block
// replication, Fp16 vs Fp32 parity across all 3 shading rates, and foveation debug visualization overlay.
ROJO_TEST(ComputePpwFoveationCenterBitExactAndFp16Fp32Parity)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{320, 192};        // 10 x 12 = 120 super-tiles
	const msplat::math::mat4 proj = MakePerspective(extent);
	const SplatFrame         base = MakeCameraFrame(extent, proj);

	SplatBuilder builder;
	std::mt19937 rng(42);
	for (uint32_t i = 0; i < 180; ++i)
	{
		const float px    = std::uniform_real_distribution<float>(8.0f, float(extent.width - 8))(rng);
		const float py    = std::uniform_real_distribution<float>(8.0f, float(extent.height - 8))(rng);
		const float depth = 3.0f + 0.02f * float(i);
		const float sigma = std::uniform_real_distribution<float>(4.0f, 12.0f)(rng);
		const float r     = std::uniform_real_distribution<float>(0.15f, 0.95f)(rng);
		const float g     = std::uniform_real_distribution<float>(0.15f, 0.95f)(rng);
		const float b     = std::uniform_real_distribution<float>(0.15f, 0.95f)(rng);
		builder.AddAtPixel(base, px, py, depth, sigma, {r, g, b}, 0.65f);
	}
	const SplatSoA soa   = builder.Build();
	SplatScene     scene = SplatScene::Create(device, soa).value();

	SplatFrame fov       = base;
	fov.foveaCenter[0]   = 0.5f;
	fov.foveaCenter[1]   = 0.5f;
	fov.foveaInnerRadius = 0.45f;
	fov.foveaOuterRadius = 0.78f;

	const auto refFp16 = RenderFrames(device, scene, extent, base, {.tilesPerSplat = 16, .forceFp32 = false});
	const auto fovFp16 = RenderFrames(device, scene, extent, fov, {.tilesPerSplat = 16, .forceFp32 = false});
	const auto refFp32 = RenderFrames(device, scene, extent, base, {.tilesPerSplat = 16, .forceFp32 = true});
	const auto fovFp32 = RenderFrames(device, scene, extent, fov, {.tilesPerSplat = 16, .forceFp32 = true});
	ROJO_ASSERT(refFp16.has_value() && fovFp16.has_value() && refFp32.has_value() && fovFp32.has_value());

	SplatFrame fovVis     = fov;
	fovVis.foveationFlags = kFoveationFlagVisOverlay;
	const auto visFp16    = RenderFrames(device, scene, extent, fovVis, {.tilesPerSplat = 16, .forceFp32 = false});
	ROJO_ASSERT(visFp16.has_value());

#ifndef MSPLAT_ROJO_NULL
	const uint32_t tilesX = TilesX(extent.width);
	const uint32_t tilesY = TilesY(extent.height);
	uint32_t       rateCounts[3]{};
	int            maxFp16Fp32Diff = 0;
	uint32_t       visDiffOuter    = 0;

	for (uint32_t ty = 0; ty < tilesY; ++ty)
	{
		for (uint32_t tx = 0; tx < tilesX; ++tx)
		{
			const uint32_t rate = ComputeTileRateRef(extent, fov, tx, ty);
			++rateCounts[rate];
			const uint32_t x0 = tx * ComputeRaster::kTileWidth;
			const uint32_t y0 = ty * ComputeRaster::kTileHeight;

			for (uint32_t dy = 0; dy < ComputeRaster::kTileHeight; ++dy)
			{
				for (uint32_t dx = 0; dx < ComputeRaster::kTileWidth; ++dx)
				{
					const size_t at = (size_t(y0 + dy) * extent.width + (x0 + dx)) * 4u;
					// 1. Inner fovea (rate == 0) MUST be bit-exact (0 diff) vs non-foveated in BOTH Fp16 and Fp32!
					if (rate == 0u)
					{
						for (size_t c = 0; c < 4u; ++c)
						{
							ROJO_ASSERT_EQ(refFp16->pixels[at + c], fovFp16->pixels[at + c]);
							ROJO_ASSERT_EQ(refFp32->pixels[at + c], fovFp32->pixels[at + c]);
						}
					}
					// 2. Fp16 vs Fp32 parity across ALL 3 shading rates (1x1, 2x1, 2x2).
					for (size_t c = 0; c < 3u; ++c)
					{
						const int diff  = std::abs(int(fovFp16->pixels[at + c]) - int(fovFp32->pixels[at + c]));
						maxFp16Fp32Diff = std::max(maxFp16Fp32Diff, diff);
					}
					// 3. Vis overlay visibly tints outside fovea.
					if (rate == 2u)
					{
						for (size_t c = 0; c < 3u; ++c)
						{
							if (std::abs(int(visFp16->pixels[at + c]) - int(fovFp16->pixels[at + c])) > 5)
							{
								++visDiffOuter;
								break;
							}
						}
					}
				}
			}

			// 4. Exact block structure on rate == 1 (horizontal pairs match) and rate == 2 (2x2 quads match).
			if (rate == 1u)
			{
				for (uint32_t dy = 0; dy < ComputeRaster::kTileHeight; ++dy)
				{
					for (uint32_t dx = 0; dx < ComputeRaster::kTileWidth; dx += 2u)
					{
						const size_t a = (size_t(y0 + dy) * extent.width + (x0 + dx)) * 4u;
						const size_t b = (size_t(y0 + dy) * extent.width + (x0 + dx + 1u)) * 4u;
						for (size_t c = 0; c < 4u; ++c)
						{
							ROJO_ASSERT_EQ(fovFp16->pixels[a + c], fovFp16->pixels[b + c]);
							ROJO_ASSERT_EQ(fovFp32->pixels[a + c], fovFp32->pixels[b + c]);
						}
					}
				}
			}
			else if (rate == 2u)
			{
				for (uint32_t dy = 0; dy < ComputeRaster::kTileHeight; dy += 2u)
				{
					for (uint32_t dx = 0; dx < ComputeRaster::kTileWidth; dx += 2u)
					{
						const size_t p00 = (size_t(y0 + dy) * extent.width + (x0 + dx)) * 4u;
						const size_t p10 = (size_t(y0 + dy) * extent.width + (x0 + dx + 1u)) * 4u;
						const size_t p01 = (size_t(y0 + dy + 1u) * extent.width + (x0 + dx)) * 4u;
						const size_t p11 = (size_t(y0 + dy + 1u) * extent.width + (x0 + dx + 1u)) * 4u;
						for (size_t c = 0; c < 4u; ++c)
						{
							ROJO_ASSERT_EQ(fovFp16->pixels[p00 + c], fovFp16->pixels[p10 + c]);
							ROJO_ASSERT_EQ(fovFp16->pixels[p00 + c], fovFp16->pixels[p01 + c]);
							ROJO_ASSERT_EQ(fovFp16->pixels[p00 + c], fovFp16->pixels[p11 + c]);
							ROJO_ASSERT_EQ(fovFp32->pixels[p00 + c], fovFp32->pixels[p10 + c]);
							ROJO_ASSERT_EQ(fovFp32->pixels[p00 + c], fovFp32->pixels[p01 + c]);
							ROJO_ASSERT_EQ(fovFp32->pixels[p00 + c], fovFp32->pixels[p11 + c]);
						}
					}
				}
			}
		}
	}

	ROJO_ASSERT(rateCounts[0] > 0 && rateCounts[1] > 0 && rateCounts[2] > 0);
	ROJO_ASSERT(maxFp16Fp32Diff <= 2);
	ROJO_ASSERT(visDiffOuter > 100);
#endif

	scene.Destroy(device);
	return true;
}

// ellipseTightness + alphaCullThreshold monotonically reduce emitted pairs, and transmittanceStop triggers early exit.
ROJO_TEST(ComputePpwKnobsMonotonicityAndPairReduction)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{256, 128};
	const msplat::math::mat4 proj  = MakePerspective(extent);
	const SplatFrame         frame = MakeCameraFrame(extent, proj);

	SplatBuilder builder;
	for (uint32_t i = 0; i < 16; ++i)
	{
		builder.AddAtPixel(frame, 48.0f + float(i % 4) * 50.0f, 24.0f + float(i / 4) * 26.0f, 4.0f + 0.05f * float(i),
		                   22.0f, {0.4f, 0.7f, 0.9f}, 0.5f);
	}
	const SplatSoA soa   = builder.Build();
	SplatScene     scene = SplatScene::Create(device, soa).value();

	SplatFrame f100         = frame;
	SplatFrame f075         = frame;
	SplatFrame f050         = frame;
	SplatFrame fAlp         = frame;
	f100.ellipseTightness   = 1.00f;
	f075.ellipseTightness   = 0.75f;
	f050.ellipseTightness   = 0.50f;
	fAlp.alphaCullThreshold = 10.0f / 255.0f;

	const auto r100 = RenderFrames(device, scene, extent, f100, {.tilesPerSplat = 64});
	const auto r075 = RenderFrames(device, scene, extent, f075, {.tilesPerSplat = 64});
	const auto r050 = RenderFrames(device, scene, extent, f050, {.tilesPerSplat = 64});
	const auto rAlp = RenderFrames(device, scene, extent, fAlp, {.tilesPerSplat = 64});
	ROJO_ASSERT(r100.has_value() && r075.has_value() && r050.has_value() && rAlp.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(r100->counter > r075->counter);
	ROJO_ASSERT(r075->counter > r050->counter);
	ROJO_ASSERT(r100->counter > rAlp->counter);
#endif
	scene.Destroy(device);

	// Verify dynamic transmittanceStop cuts off background splat early in BOTH Fp16 and Fp32.
	SplatBuilder stopBuilder;
	// Front dark splat with alpha = 0.85 leaves T = 0.15 (above 1/255, below 0.20)
	stopBuilder.AddAtPixel(frame, 128.0f, 64.0f, 3.0f, 18.0f, {0.0f, 0.0f, 0.0f}, 0.85f);
	// Back bright red splat
	stopBuilder.AddAtPixel(frame, 128.0f, 64.0f, 4.0f, 18.0f, {1.0f, 0.0f, 0.0f}, 0.95f);
	const SplatSoA stopSoa   = stopBuilder.Build();
	SplatScene     stopScene = SplatScene::Create(device, stopSoa).value();

	SplatFrame fLowStop         = frame;
	SplatFrame fHighStop        = frame;
	fLowStop.transmittanceStop  = 1.0f / 255.0f;
	fHighStop.transmittanceStop = 0.20f;

	for (bool forceFp32 : {false, true})
	{
		const auto low  = RenderFrames(device, stopScene, extent, fLowStop, {.tilesPerSplat = 64, .forceFp32 = forceFp32});
		const auto high = RenderFrames(device, stopScene, extent, fHighStop, {.tilesPerSplat = 64, .forceFp32 = forceFp32});
		ROJO_ASSERT(low.has_value() && high.has_value());
#ifndef MSPLAT_ROJO_NULL
		const size_t center = (size_t(64) * extent.width + 128u) * 4u;
		ROJO_ASSERT(low->pixels[center + 0] >= 25u);        // ~0.15 * 0.95 * 255 = 36
		ROJO_ASSERT(high->pixels[center + 0] <= 2u);        // Stopped early before red splat
#endif
	}
	stopScene.Destroy(device);
	return true;
}

// 3-pass 24-bit wave sort matches 4-pass 32-bit sort accurately up to 4096 super-tiles and auto-falls back above 4096.
ROJO_TEST(ComputePpw24Bit3PassSortAccuracy)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{640, 360};        // 20 x 23 = 460 super-tiles (<= 4096 -> 3-pass)
	const msplat::math::mat4 proj  = MakePerspective(extent);
	const SplatFrame         frame = MakeCameraFrame(extent, proj);

	// Interleaved depth-shuffled opaque layers so any sort error immediately flips the winning color!
	SplatBuilder          builder;
	std::mt19937          rng(99);
	std::vector<uint32_t> order(64);
	for (uint32_t i = 0; i < 64; ++i)
	{
		order[i] = i;
	}
	std::shuffle(order.begin(), order.end(), rng);
	for (uint32_t rank : order)
	{
		const float                depth = 2.0f + 0.15f * float(rank);
		const std::array<float, 3> rgb{float(rank % 3 == 0), float(rank % 3 == 1), float(rank % 3 == 2)};
		builder.AddAtPixel(frame, 320.0f + float(rank % 5) * 2.0f, 180.0f + float((rank / 5) % 4) * 2.0f,
		                   depth, 10.0f, rgb, 0.35f);
	}
	const SplatSoA soa   = builder.Build();
	SplatScene     scene = SplatScene::Create(device, soa).value();

	const auto sort24 = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .enable24BitSort = true}, 4);
	const auto sort32 = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .enable24BitSort = false}, 4);
	ROJO_ASSERT(sort24.has_value() && sort32.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(sort24->stats.valid && sort32->stats.valid);
	ROJO_ASSERT_EQ(3u, sort24->stats.sortPasses);
	ROJO_ASSERT_EQ(4u, sort32->stats.sortPasses);
	int maxDiff = 0;
	for (size_t i = 0; i < sort24->pixels.size(); ++i)
	{
		maxDiff = std::max(maxDiff, std::abs(int(sort24->pixels[i]) - int(sort32->pixels[i])));
	}
	ROJO_ASSERT(maxDiff <= 1);
#endif
	scene.Destroy(device);

	// Above 4096 super-tiles (2560x1440 = 80x90 = 7200 tiles), enable24BitSort MUST fall back automatically to 4-pass!
	const Extent2D           qhd{2560, 1440};
	const msplat::math::mat4 qhdProj  = MakePerspective(qhd);
	const SplatFrame         qhdFrame = MakeCameraFrame(qhd, qhdProj);
	SplatBuilder             qhdBuilder;
	qhdBuilder.AddAtPixel(qhdFrame, 1280.0f, 720.0f, 4.0f, 8.0f, {0.2f, 0.9f, 0.3f}, 0.9f);
	const SplatSoA qhdSoa   = qhdBuilder.Build();
	SplatScene     qhdScene = SplatScene::Create(device, qhdSoa).value();
	const auto     qhdRes   = RenderFrames(device, qhdScene, qhd, qhdFrame, {.tilesPerSplat = 16, .enable24BitSort = true}, 4);
	ROJO_ASSERT(qhdRes.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(qhdRes->stats.valid);
	ROJO_ASSERT_EQ(4u, qhdRes->stats.sortPasses);
	ROJO_ASSERT_EQ(7200u, qhdRes->stats.totalTiles);
	const size_t mid = (size_t(720) * qhd.width + 1280u) * 4u;
	ROJO_ASSERT(qhdRes->pixels[mid + 1] > 180u);
#endif
	qhdScene.Destroy(device);
	return true;
}

// Hi-Z tile occlusion in Preprocess + exact per-pixel depth rejection & early-break in ComputeRasterTile (Fp16 & Fp32).
ROJO_TEST(ComputePpwDepthOcclusionHiZAndPerPixel)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{128, 64};        // 4 x 4 = 16 super-tiles
	const msplat::math::mat4 proj  = MakePerspective(extent, 0.1f, 100.0f);
	const SplatFrame         frame = MakeCameraFrame(extent, proj);

	// Opaque depth wall at z = 5.0 covering columns [0..63] (tiles tx = 0, 1 completely occluded; tx = 2, 3 background).
	// Put a partial wall in tile (2, 2) columns [64..79] (left half of super-tile (2, 2) at z = 5.0, right half [80..95] at background 1.0)
	// so tileMaxDepth[tile(2, 2)] = 1e30 (passes Hi-Z!) while per-pixel depth test MUST clip pixels [64..79] and draw [80..95]!
	const float    wallZ   = 5.0f;
	const float    wallNdc = LinearDepthToNdc(proj, wallZ);
	const uint32_t tilesX  = TilesX(extent.width);
	const uint32_t tilesY  = TilesY(extent.height);
	const uint32_t tiles   = tilesX * tilesY;

	std::vector<float> depthPixels(size_t(extent.width) * extent.height, 1.0f);
	std::vector<float> tileMax(tiles, 1e30f);
	for (uint32_t y = 0; y < extent.height; ++y)
	{
		for (uint32_t x = 0; x < extent.width; ++x)
		{
			const bool leftHalfWall    = x < 64u;
			const bool partialTileWall = (x >= 64u && x < 80u && y >= 32u && y < 48u);
			if (leftHalfWall || partialTileWall)
			{
				depthPixels[size_t(y) * extent.width + x] = wallNdc;
			}
		}
	}
	for (uint32_t ty = 0; ty < tilesY; ++ty)
	{
		for (uint32_t tx = 0; tx < tilesX; ++tx)
		{
			float maxZ = 0.0f;
			for (uint32_t dy = 0; dy < ComputeRaster::kTileHeight; ++dy)
			{
				for (uint32_t dx = 0; dx < ComputeRaster::kTileWidth; ++dx)
				{
					const float d = depthPixels[size_t(ty * ComputeRaster::kTileHeight + dy) * extent.width + (tx * ComputeRaster::kTileWidth + dx)];
					maxZ          = std::max(maxZ, d >= 1.0f ? 1e30f : wallZ);
				}
			}
			tileMax[ty * tilesX + tx] = maxZ;
		}
	}

	// Upload D32Float depth texture and tileMaxDepth buffer.
	const Texture   depthTex  = device.createTexture({.format = Format::D32Float, .extent = {extent.width, extent.height, 1}, .usage = TextureUsage::DepthStencil | TextureUsage::Sampled, .label = "test depth"}).value();
	const ViewIndex depthView = device.createView(depthTex, {.aspect = TextureAspect::Depth}).value();
	const Buffer    maxBuf    = device.createBuffer({.size = tileMax.size() * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "test tileMaxDepth"}).value();
	{
		const uint32_t depthPitch = (extent.width * 4u + 255u) / 256u * 256u;
		const Buffer   depthStage = device.createBuffer({.size = uint64_t(depthPitch) * extent.height, .memory = Memory::Upload, .label = "depth stage"}).value();
		for (uint32_t y = 0; y < extent.height; ++y)
		{
			std::memcpy(device.cpuPointer(depthStage) + size_t(y) * depthPitch, depthPixels.data() + size_t(y) * extent.width, size_t(extent.width) * sizeof(float));
		}
		Transfer    transfer(device);
		const Fence fence = device.createFence(0, "depth upload").value();
		device.beginFrame();
		CommandList      list = device.acquireCommandList(QueueType::Graphics, "upload depth");
		const std::array toDst{TextureBarrier{.texture = depthTex, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::CopyDst}};
		list.barrier({}, {}, toDst);
		list.copyBufferToTexture(depthStage, {.rowPitch = depthPitch}, depthTex, {.extent = {extent.width, extent.height, 1}});
		transfer.Upload(list, std::span<const float>(tileMax), maxBuf);
		const std::array toRead{TextureBarrier{.texture = depthTex, .srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead, .oldLayout = Layout::CopyDst, .newLayout = Layout::DepthStencilRead}};
		list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead}}, {}, toRead);
		SubmitAndWait(device, list, fence);
		device.destroy(fence);
		device.destroy(depthStage);
	}

	ComputeRasterDepthInput depthInput{};
	depthInput.depthTexture      = depthTex;
	depthInput.depthView         = depthView;
	depthInput.tileMaxDepth      = maxBuf;
	depthInput.depthUnproject[0] = proj[3][2];
	depthInput.depthUnproject[1] = proj[3][3];
	depthInput.depthUnproject[2] = proj[2][2];
	depthInput.depthUnproject[3] = proj[2][3];
	depthInput.enabled           = true;

	SplatBuilder builder;
	// 0. Splat A (GREEN): in front of wall (z = 3.0 < 5.0) in tile (0, 0) -> MUST render!
	builder.AddAtPixel(frame, 16.0f, 8.0f, 3.0f, 3.0f, {0.1f, 0.95f, 0.1f}, 0.95f);
	// 1. Splat B (RED): behind wall (z = 8.0 > 5.0) in tile (1, 1) -> MUST be Hi-Z culled!
	builder.AddAtPixel(frame, 48.0f, 24.0f, 8.0f, 3.0f, {0.95f, 0.1f, 0.1f}, 0.95f);
	// 2. Splat C (BLUE): background (z = 8.0) in tile (3, 1) -> MUST render!
	builder.AddAtPixel(frame, 112.0f, 24.0f, 8.0f, 3.0f, {0.1f, 0.2f, 0.95f}, 0.95f);
	// 3. Splat D (YELLOW): behind partial wall (z = 8.0) straddling x=80 in tile (2, 2) (y=40) ->
	//    passes Hi-Z (tileMax=1e30), MUST be clipped per-pixel on x=76 and visible on x=84!
	builder.AddAtPixel(frame, 80.0f, 40.0f, 8.0f, 5.0f, {0.95f, 0.95f, 0.1f}, 0.95f);
	const SplatSoA soa   = builder.Build();
	SplatScene     scene = SplatScene::Create(device, soa).value();

	for (bool forceFp32 : {false, true})
	{
		const auto noDepth   = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .forceFp32 = forceFp32}, 1);
		const auto withDepth = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .forceFp32 = forceFp32}, 4, {0.0f, 0.0f, 0.0f, 1.0f}, &depthInput);
		ROJO_ASSERT(noDepth.has_value() && withDepth.has_value());
#ifndef MSPLAT_ROJO_NULL
		// Hi-Z culled Splat B before sort -> fewer pairs and occludedSplats == 1!
		ROJO_ASSERT(withDepth->counter < noDepth->counter);
		ROJO_ASSERT(withDepth->stats.valid);
		ROJO_ASSERT_EQ(1u, withDepth->stats.occludedSplats);
		ROJO_ASSERT_EQ(3u, withDepth->stats.visibleSplats);

		const auto px = [&](uint32_t x, uint32_t y) { return (size_t(y) * extent.width + x) * 4u; };
		// Splat A (green, z=3 < 5): rendered brightly
		ROJO_ASSERT(withDepth->pixels[px(16, 8) + 1] > 180u);
		// Splat B (red, z=8 > 5): completely culled!
		ROJO_ASSERT_EQ(0u, uint32_t(withDepth->pixels[px(48, 24) + 0]));
		// Splat C (blue, z=8, background): rendered brightly
		ROJO_ASSERT(withDepth->pixels[px(112, 24) + 2] > 180u);
		// Splat D (yellow, z=8, straddling x=80): occluded on left (x=76), visible on right (x=84)!
		ROJO_ASSERT_EQ(0u, uint32_t(withDepth->pixels[px(76, 40) + 0]));
		ROJO_ASSERT_EQ(0u, uint32_t(withDepth->pixels[px(76, 40) + 1]));
		ROJO_ASSERT(withDepth->pixels[px(84, 40) + 0] > 140u);
		ROJO_ASSERT(withDepth->pixels[px(84, 40) + 1] > 140u);
#endif
	}

	scene.Destroy(device);
	device.destroy(depthView);
	device.destroy(depthTex);
	device.destroy(maxBuf);
	return true;
}

// Asynchronous 4-frame GPU counter ring reports exact visibleSplats, shEvalSplats (with shLodPixels),
// foveatedTiles[0..2], activeTiles, activePairs, totalTiles, sortPasses, and outputBpp.
ROJO_TEST(ComputePpwGpuStatsCounterAccuracy)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	const Extent2D           extent{320, 192};        // 10 x 12 = 120 super-tiles
	const msplat::math::mat4 proj  = MakePerspective(extent);
	SplatFrame               frame = MakeCameraFrame(extent, proj);
	frame.shLodPixels              = 12.0f;        // rPix < 6.0 -> SH0 (no shRest read); >= 6.0 -> SH eval
	frame.foveaCenter[0]           = 0.5f;
	frame.foveaCenter[1]           = 0.5f;
	frame.foveaInnerRadius         = 0.45f;
	frame.foveaOuterRadius         = 0.78f;

	SplatBuilder builder;
	// 3 large splats (sigma = 8 px -> rPix > 20 px -> SH eval!) in 3 distinct zones: center (1x1), mid (2x1), corner (2x2).
	builder.AddAtPixel(frame, 160.0f, 96.0f, 4.0f, 8.0f, {0.8f, 0.3f, 0.2f}, 0.9f, true);
	builder.AddAtPixel(frame, 232.0f, 96.0f, 4.0f, 8.0f, {0.2f, 0.8f, 0.3f}, 0.9f, true);
	builder.AddAtPixel(frame, 16.0f, 16.0f, 4.0f, 8.0f, {0.2f, 0.3f, 0.8f}, 0.9f, true);
	// 4 tiny splats (sigma = 0.6 px -> rPix ~ 1.7 px < 6.0 -> downgraded to SH0, NOT counted in shEvalSplats!).
	for (uint32_t i = 0; i < 4; ++i)
	{
		builder.AddAtPixel(frame, 150.0f + 5.0f * float(i), 96.0f, 4.5f, 0.6f, {0.5f, 0.5f, 0.5f}, 0.9f, true);
	}
	// 2 culled splats behind camera (must not be counted in visibleSplats or shEvalSplats).
	builder.AddAtPixel(frame, 160.0f, 96.0f, -3.0f, 5.0f, {0.9f, 0.9f, 0.9f}, 0.9f, true);
	builder.AddAtPixel(frame, 160.0f, 96.0f, -5.0f, 5.0f, {0.9f, 0.9f, 0.9f}, 0.9f, true);

	const SplatSoA soa   = builder.Build(45);        // SH degree 3
	SplatScene     scene = SplatScene::Create(device, soa).value();

	// 1 frame is not enough for the 4-frame readback ring -> stats.valid stays false.
	const auto oneFrame = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .hdrOutput = false}, 1);
	ROJO_ASSERT(oneFrame.has_value());
	ROJO_ASSERT(!oneFrame->stats.valid);

	// 4 frames + trailing Resize latches frame 0's GPU counters into LatestStats()!
	const auto sdrRes = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .hdrOutput = false}, 4);
	const auto hdrRes = RenderFrames(device, scene, extent, frame, {.tilesPerSplat = 16, .hdrOutput = true}, 4);
	ROJO_ASSERT(sdrRes.has_value() && hdrRes.has_value());
#ifndef MSPLAT_ROJO_NULL
	const ComputeRasterStats &s = sdrRes->stats;
	ROJO_ASSERT(s.valid);
	ROJO_ASSERT_EQ(120u, s.totalTiles);
	ROJO_ASSERT_EQ(3u, s.sortPasses);
	ROJO_ASSERT_EQ(4u, s.outputBpp);
	ROJO_ASSERT_EQ(8u, hdrRes->stats.outputBpp);
	ROJO_ASSERT_EQ(7u, s.visibleSplats);
	ROJO_ASSERT_EQ(3u, s.shEvalSplats);
	ROJO_ASSERT_EQ(0u, s.occludedSplats);
	ROJO_ASSERT_EQ(sdrRes->counter, s.activePairs);
	ROJO_ASSERT(s.activeTiles > 0u);
	ROJO_ASSERT_EQ(s.activeTiles, s.foveatedTiles[0] + s.foveatedTiles[1] + s.foveatedTiles[2]);
	ROJO_ASSERT(s.foveatedTiles[0] > 0u);
	ROJO_ASSERT(s.foveatedTiles[1] > 0u);
	ROJO_ASSERT(s.foveatedTiles[2] > 0u);
#endif
	scene.Destroy(device);
	return true;
}
