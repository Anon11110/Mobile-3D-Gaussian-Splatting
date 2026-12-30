// Chunked transmittance culling: the chunk draw arguments, the accumulation and stencil passes, and the
// technique as SplatRenderer and rojo-renderer use it.

#include "capture.h"
#include "frame.h"
#include "splat_precompute.h"
#include "splat_raster.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "splat_types.h"
#include "test_support.h"
#include "transmittance_raster.h"
#include "view.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using namespace msplat::rojo::renderer;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatPrecompute;
using msplat::rojo::SplatRaster;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using msplat::rojo::TransmittanceRaster;

namespace
{

constexpr uint32_t kSize     = 64;        // 256-byte rows, the copy pitch alignment
constexpr uint32_t kRowPitch = kSize * 4;

using Color = std::array<float, 4>;
using Image = std::vector<uint8_t>;        // Four channels, row 0 at the top

// A circular splat placed in NDC.
RasterSplat Disc(float x, float y, float radius, const Color &color)
{
	return RasterSplat::Make({x, y}, 0.5f, {radius, 0.0f}, {0.0f, radius}, color);
}

// Geometric front-loaded chunk ranges matching writeChunkArgs in shaders/slang/TransmittanceRaster.slang.
std::vector<std::pair<uint32_t, uint32_t>> GeometricChunkRanges(uint32_t total, uint32_t chunks)
{
	std::vector<std::pair<uint32_t, uint32_t>> ranges;
	const uint32_t                             den   = (1u << chunks) - 1u;
	const uint32_t                             q     = total / den;
	const uint32_t                             r     = total % den;
	uint32_t                                   first = 0;
	for (uint32_t chunk = 0; chunk < chunks; ++chunk)
	{
		uint32_t end = 0;
		if (total <= chunks)
		{
			end = std::min(chunk + 1u, total);
		}
		else if (chunk + 1u == chunks)
		{
			end = total;
		}
		else
		{
			const uint32_t cum = (1u << (chunk + 1u)) - 1u;
			end                = std::max(q * cum + (r * cum) / den, std::min(first + 1u, total));
		}
		ranges.emplace_back(first, end);
		first = end;
	}
	return ranges;
}

// ---- Drawing hand-made records ----

struct Scene
{
	std::vector<RasterSplat> splats;
	std::vector<uint32_t>    farthestFirst;        // What the sorter would write
	uint32_t                 count = 0;            // Visible splats: the first `count` of farthestFirst
};

// All splats, farthest first in the order given.
Scene Ordered(std::vector<RasterSplat> splats)
{
	Scene scene{.splats = std::move(splats)};
	for (uint32_t i = 0; i < scene.splats.size(); ++i)
	{
		scene.farthestFirst.push_back(i);
	}
	scene.count = static_cast<uint32_t>(scene.splats.size());
	return scene;
}

// Draws a scene into a target cleared to `clear`: with SplatRaster when `culling` is empty, and otherwise
// with TransmittanceRaster. Returns nothing when a pass could not be created.
std::optional<Image> Render(const Color &clear, const Scene &scene, std::optional<msplat::rojo::TransmittanceSettings> culling)
{
	TestDevice test;
	if (!test.valid)
	{
		return std::nullopt;
	}
	Device &device = test.device;

	Result<SplatRaster>         hardware      = SplatRaster::Create(device, Format::RGBA8Unorm);
	Result<TransmittanceRaster> transmittance = TransmittanceRaster::Create(device, Format::RGBA8Unorm);
	if (!hardware || !transmittance)
	{
		std::cerr << "Create: " << (hardware ? transmittance.error().message : hardware.error().message) << std::endl;
		return std::nullopt;
	}
	if (culling)
	{
		Result<void> resized = transmittance->Resize(device, {kSize, kSize});
		if (!resized)
		{
			std::cerr << "Resize: " << resized.error().message << std::endl;
			return std::nullopt;
		}
	}

	const DrawIndexedIndirectArgs args{.drawId = 0, .indexCount = 4, .instanceCount = scene.count, .firstIndex = 0, .baseVertex = 0, .firstInstance = 0};
	const std::span               splats(scene.splats);
	const std::span               indices(scene.farthestFirst);

	Buffer  splatBuffer = device.createBuffer({.size = splats.size_bytes(), .memory = Memory::Upload, .label = "splats"}, std::as_bytes(splats)).value();
	Buffer  indexBuffer = device.createBuffer({.size = indices.size_bytes(), .memory = Memory::Upload, .label = "indices"}, std::as_bytes(indices)).value();
	Buffer  countBuffer = device.createBuffer({.size = sizeof(uint32_t), .memory = Memory::Upload, .label = "count"}, std::as_bytes(std::span(&scene.count, 1))).value();
	Buffer  argsBuffer  = device.createBuffer({.size = sizeof(args), .memory = Memory::Upload, .usage = BufferUsage::IndirectArgs, .label = "args"}, std::as_bytes(std::span(&args, 1))).value();
	Buffer  readback    = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "readback"}).value();
	Texture target      = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
	Fence   fence       = device.createFence(0, "done").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "splats");
	if (culling)
	{
		transmittance->WriteDrawArgs(device, list, countBuffer, culling->chunkCount);
		list.barrier(std::array{GlobalBarrier{.srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::VertexShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs}});
		transmittance->Rasterize(device, list, indexBuffer, splatBuffer, countBuffer, culling->saturationThreshold);
	}
	const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);
	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {clear[0], clear[1], clear[2], clear[3]}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, kSize, kSize}, .label = "splats"});
	list.setViewport({.width = float(kSize), .height = float(kSize)});
	list.setScissor({0, 0, kSize, kSize});
	if (culling)
	{
		transmittance->Composite(device, list);
	}
	else
	{
		hardware->Draw(device, list, indexBuffer, splatBuffer, argsBuffer);
	}
	list.endRenderPass();
	const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(target, {.extent = {kSize, kSize, 1}}, readback, {.rowPitch = kRowPitch});
	SubmitAndWait(device, list, fence);

	Image image(kRowPitch * kSize);
	std::memcpy(image.data(), device.cpuPointer(readback), image.size());

	device.destroy(fence);
	device.destroy(target);
	for (Buffer buffer : {splatBuffer, indexBuffer, countBuffer, argsBuffer, readback})
	{
		device.destroy(buffer);
	}
	transmittance->Destroy(device);
	hardware->Destroy(device);
	return image;
}

// ---- The expected picture ----

// Pixels this close to a rim (in squared radius) are not compared, nor are those whose transmittance comes
// this close to the threshold: the accumulation texture keeps 8 bits.
constexpr float kRimBand       = 0.02f;
constexpr float kThresholdBand = 0.03f;

// One rounding per blend into the accumulation texture and one for the composite.
constexpr float kTolerance = 3.0f / 255.0f;

// One pixel of the scene drawn nearest first in `chunks` chunks over `clear`, with the pixel skipped by the
// chunks after it saturates. Returns nothing for a pixel that cannot be decided.
std::optional<Color> ExpectedPixel(const Color &clear, const Scene &scene, uint32_t chunks, float threshold, uint32_t column, uint32_t row)
{
	const float x = (static_cast<float>(column) + 0.5f) / kSize * 2.0f - 1.0f;
	const float y = 1.0f - (static_cast<float>(row) + 0.5f) / kSize * 2.0f;

	const auto chunkRanges   = GeometricChunkRanges(scene.count, chunks);
	float      transmittance = 1.0f;
	Color      result{0.0f, 0.0f, 0.0f, clear[3]};
	bool       saturated = false;
	for (uint32_t chunk = 0; chunk < chunks && !saturated; ++chunk)
	{
		const auto [chunkFirst, chunkEnd] = chunkRanges[chunk];
		for (uint32_t near = chunkFirst; near < chunkEnd; ++near)
		{
			const RasterSplat &splat  = scene.splats[scene.farthestFirst[scene.count - 1 - near]];
			const auto         basis1 = splat.UnpackBasis1();
			const auto         basis2 = splat.UnpackBasis2();
			const auto         color  = splat.UnpackColor();
			const float        u      = (x - splat.centerNDC[0]) / basis1[0];
			const float        v      = (y - splat.centerNDC[1]) / basis2[1];
			const float        distSq = u * u + v * v;
			if (std::abs(distSq - 1.0f) < kRimBand)
			{
				return std::nullopt;
			}
			if (distSq > 1.0f)
			{
				continue;
			}
			const float alpha = color[3] * std::exp2(distSq * splat.negK);
			for (int channel = 0; channel < 3; ++channel)
			{
				result[channel] += transmittance * alpha * color[channel];
			}
			transmittance *= 1.0f - alpha;
		}
		if (chunk + 1 < chunks)
		{
			// Above 1, every pixel counts, and the exact 1 of a pixel that nothing covers is exact in the
			// texture too
			if (threshold <= 1.0f && transmittance != 1.0f && std::abs(transmittance - threshold) < kThresholdBand)
			{
				return std::nullopt;
			}
			saturated = transmittance < threshold;
		}
	}
	for (int channel = 0; channel < 3; ++channel)
	{
		result[channel] += clear[channel] * transmittance;
	}
	return result;
}

bool Matches(const Image &image, const Color &clear, const Scene &scene, uint32_t chunks, float threshold)
{
#ifdef MSPLAT_ROJO_NULL
	// The null backend draws nothing to compare.
	return true;
#endif
	uint32_t compared = 0;
	for (uint32_t row = 0; row < kSize; ++row)
	{
		for (uint32_t column = 0; column < kSize; ++column)
		{
			const std::optional<Color> expected = ExpectedPixel(clear, scene, chunks, threshold, column, row);
			if (!expected)
			{
				continue;
			}
			++compared;
			for (int channel = 0; channel < 4; ++channel)
			{
				const float actual = image[row * kRowPitch + column * 4 + channel] / 255.0f;
				if (std::abs(actual - (*expected)[channel]) > kTolerance)
				{
					std::cerr << "pixel (" << column << ", " << row << ") channel " << channel << ": expected " << (*expected)[channel] * 255.0f << " but got " << actual * 255.0f << std::endl;
					return false;
				}
			}
		}
	}
	return compared > kSize * kSize / 2;
}

// The largest difference of any channel of any pixel.
int Difference(const Image &a, const Image &b)
{
	int difference = a.size() == b.size() ? 0 : 255;
	for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
	{
		difference = std::max(difference, std::abs(int(a[i]) - int(b[i])));
	}
	return difference;
}

int Channel(const Image &image, uint32_t column, uint32_t row, int channel)
{
	return image[row * kRowPitch + column * 4 + channel];
}

// Overlapping splats, translucent enough that no pixel comes near the smallest threshold.
Scene TranslucentScene()
{
	return Ordered({Disc(-0.3f, 0.2f, 0.6f, {1.0f, 0.0f, 0.0f, 0.7f}),
	                Disc(0.3f, 0.2f, 0.6f, {0.0f, 1.0f, 0.0f, 0.6f}),
	                Disc(0.0f, -0.2f, 0.6f, {0.0f, 0.0f, 1.0f, 0.8f}),
	                Disc(0.0f, 0.1f, 0.4f, {1.0f, 1.0f, 0.0f, 0.5f}),
	                Disc(0.5f, -0.5f, 0.35f, {0.0f, 1.0f, 1.0f, 0.9f})});
}

// ---- The renderer ----

// Splats of a file: a centre, one scale on every axis, a colour and an opacity.
struct FileSplat
{
	msplat::math::vec3 position;
	float              sigma;
	msplat::math::vec3 color;
	float              alpha;
};

msplat::engine::SplatSoA ToSoA(const std::vector<FileSplat> &splats)
{
	constexpr float          kShC0 = 0.28209479177387814f;
	msplat::engine::SplatSoA soa;
	soa.Resize(static_cast<uint32_t>(splats.size()), 0);
	for (size_t i = 0; i < splats.size(); ++i)
	{
		const FileSplat &splat = splats[i];
		soa.posX[i]            = splat.position.x;
		soa.posY[i]            = splat.position.y;
		soa.posZ[i]            = splat.position.z;
		soa.scaleX[i] = soa.scaleY[i] = soa.scaleZ[i] = std::log(splat.sigma);
		soa.rotX[i]                                   = 1.0f;        // The file's rot_0 is the quaternion's w
		soa.opacity[i]                                = std::log(splat.alpha / (1.0f - splat.alpha));
		soa.fDc0[i]                                   = (splat.color.x - 0.5f) / kShC0;
		soa.fDc1[i]                                   = (splat.color.y - 0.5f) / kShC0;
		soa.fDc2[i]                                   = (splat.color.z - 0.5f) / kShC0;
	}
	return soa;
}

// Large splats around the origin that overlap in the middle of the picture.
std::vector<FileSplat> Cloud(uint32_t count, float alpha)
{
	std::mt19937                          random(21);
	std::uniform_real_distribution<float> coordinate(-0.6f, 0.6f);
	std::uniform_real_distribution<float> channel(0.0f, 1.0f);
	std::vector<FileSplat>                splats;
	for (uint32_t i = 0; i < count; ++i)
	{
		splats.push_back({{coordinate(random), coordinate(random), coordinate(random)}, 0.12f, {channel(random), channel(random), channel(random)}, alpha});
	}
	return splats;
}

SplatSettings Culling(uint32_t chunks, float threshold)
{
	return {.technique = SplatTechnique::TransmittanceCulling, .transmittance = {.chunkCount = chunks, .saturationThreshold = threshold}};
}

struct Frame
{
	msplat::math::vec3 camera;
	Extent2D           extent;
	SplatSettings      settings;
};

// Records each frame with RecordSplats and submits it without waiting for the one before. Returns the images,
// each extent.width * extent.height * 4 bytes.
std::vector<Image> RunFrames(Device &device, SplatRenderer &renderer, const SplatScene &scene, std::span<const Frame> frames)
{
	struct Output
	{
		Texture  target;
		Buffer   readback;
		uint32_t rowPitch;
	};
	const Fence         fence = device.createFence(0, "frames").value();
	std::vector<Output> outputs;
	for (const Frame &frame : frames)
	{
		const uint32_t rowPitch = (frame.extent.width * 4 + 255) / 256 * 256;
		outputs.push_back({device.createTexture({.format = kColorFormat, .extent = {frame.extent.width, frame.extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "frame"}).value(),
		                   device.createBuffer({.size = uint64_t(rowPitch) * frame.extent.height, .memory = Memory::Readback, .label = "frame"}).value(),
		                   rowPitch});
	}
	for (size_t f = 0; f < frames.size(); ++f)
	{
		Options options;
		options.cameraPosition           = frames[f].camera;
		options.size                     = frames[f].extent;
		const msplat::app::Camera camera = MakeCamera(options);

		renderer.Resize(device, frames[f].extent, frames[f].settings).value();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		RecordSplats(device, list, renderer, scene, camera, outputs[f].target, frames[f].extent, frames[f].settings);
		const std::array toCopy{TextureBarrier{.texture = outputs[f].target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(outputs[f].target, {.extent = {frames[f].extent.width, frames[f].extent.height, 1}}, outputs[f].readback, {.rowPitch = outputs[f].rowPitch});
		Submit(device, list, fence, f + 1);
	}
	device.wait({fence, frames.size()}, UINT64_MAX);

	std::vector<Image> images;
	for (size_t f = 0; f < frames.size(); ++f)
	{
		const uint32_t width = frames[f].extent.width, height = frames[f].extent.height;
		Image          image(size_t(width) * height * 4);
		const auto    *bytes = reinterpret_cast<const uint8_t *>(device.cpuPointer(outputs[f].readback));
		for (uint32_t row = 0; row < height; ++row)
		{
			std::memcpy(image.data() + size_t(row) * width * 4, bytes + size_t(row) * outputs[f].rowPitch, width * 4);
		}
		images.push_back(std::move(image));
		device.destroy(outputs[f].readback);
		device.destroy(outputs[f].target);
	}
	device.destroy(fence);
	return images;
}

// Each frame on its own renderer, so that nothing is left over from another.
std::vector<Image> RunAlone(Device &device, const msplat::engine::SplatSoA &splats, std::span<const Frame> frames)
{
	SplatScene         scene = SplatScene::Create(device, splats).value();
	std::vector<Image> images;
	for (const Frame &frame : frames)
	{
		SplatRenderer renderer = SplatRenderer::Create(device, scene.Count(), kColorFormat).value();
		images.push_back(RunFrames(device, renderer, scene, std::span(&frame, 1)).front());
		renderer.Destroy(device);
	}
	scene.Destroy(device);
	return images;
}

}        // namespace

// Chunk i covers the splats that follow chunk i - 1, ceil(count / chunks) of them until none is left.
ROJO_TEST(TransmittanceChunksCoverEverySplatOnce)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	Result<TransmittanceRaster> raster = TransmittanceRaster::Create(device, Format::RGBA8Unorm);
	ROJO_ASSERT(raster.has_value());
	Buffer count = device.createBuffer({.size = sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "count"}).value();
	Fence  fence = device.createFence(0, "done").value();

	// The most splats the precompute pass takes. The pass is also right for counts beyond that, up to the
	// largest a uint holds.
	const uint32_t maximum = SplatPrecompute::MaxSplats(device, 0);
	uint64_t       frame   = 0;
	bool           passed  = true;
	{
		Transfer transfer(device);
		for (uint32_t chunks : {1u, 3u, 4u, 8u})
		{
			for (uint32_t splats : {0u, 1u, chunks - 1, chunks, 2 * chunks + 1, 1000003u, maximum, UINT32_MAX})
			{
				device.beginFrame();
				CommandList list = device.acquireCommandList(QueueType::Graphics, "chunks");
				list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy | Stage::ComputeShader, .dstStage = Stage::Copy | Stage::ComputeShader, .dstAccess = Access::CopyWrite | Access::ShaderWrite}});
				list.fillBuffer(count, 0, sizeof(uint32_t), splats);
				list.barrier(std::array{kCopyToCompute});
				raster->WriteDrawArgs(device, list, count, chunks);
				list.barrier(std::array{kComputeToCopy});
				const Buffer back = transfer.Readback(list, raster->DrawArgs(), TransmittanceRaster::kMaxChunks * sizeof(DrawIndexedIndirectArgs));
				Submit(device, list, fence, ++frame);
				device.wait({fence, frame}, UINT64_MAX);
#ifndef MSPLAT_ROJO_NULL
				const auto args        = transfer.Read<DrawIndexedIndirectArgs>(back, chunks);
				const auto chunkRanges = GeometricChunkRanges(splats, chunks);
				uint64_t   covered     = 0;
				for (uint32_t i = 0; i < chunks && passed; ++i)
				{
					const uint64_t expected = chunkRanges[i].second - chunkRanges[i].first;
					passed                  = args[i].drawId == 0 && args[i].indexCount == 4 && args[i].firstIndex == 0 && args[i].baseVertex == 0 &&
					                          args[i].instanceCount == expected && (expected == 0 || args[i].firstInstance == covered);
					if (!passed)
					{
						std::cerr << splats << " splats in " << chunks << " chunks: chunk " << i << " draws " << args[i].instanceCount << " from " << args[i].firstInstance << ", expected " << expected << " from " << covered << std::endl;
					}
					covered += expected;
				}
				passed = passed && covered == splats;
#endif
				ROJO_ASSERT(passed);
			}
		}
	}
	device.destroy(fence);
	device.destroy(count);
	raster->Destroy(device);
	return true;
}

// With no pixel near the threshold, the chunks change nothing: the picture is the hardware path's.
ROJO_TEST(TransmittanceMatchesHardwareWithoutSaturation)
{
	const Color clear{0.2f, 0.4f, 0.6f, 0.8f};
	const Scene scene = TranslucentScene();

	const std::optional<Image> hardware = Render(clear, scene, std::nullopt);
	ROJO_ASSERT(hardware.has_value());
	for (uint32_t chunks : {1u, 2u, 3u, 8u})
	{
		const std::optional<Image> culled = Render(clear, scene, {{.chunkCount = chunks, .saturationThreshold = 0.001f}});
		ROJO_ASSERT(culled.has_value());
		ROJO_ASSERT(Matches(*culled, clear, scene, chunks, 0.001f));
#ifndef MSPLAT_ROJO_NULL
		// The hardware path adds the splats' alphas, which the composite does not
		for (size_t i = 0; i < culled->size(); ++i)
		{
			if (i % 4 != 3)
			{
				ROJO_ASSERT(std::abs(int((*culled)[i]) - int((*hardware)[i])) <= 3);
			}
		}
#endif
	}
	return true;
}

// Only the splats the count names are drawn, the nearest of them first.
ROJO_TEST(TransmittanceDrawsTheCountedSplats)
{
	const Color clear{0.1f, 0.2f, 0.3f, 1.0f};
	Scene       scene = TranslucentScene();
	for (uint32_t count : {0u, 1u, 3u})
	{
		scene.count                      = count;
		const std::optional<Image> image = Render(clear, scene, {{.chunkCount = 4, .saturationThreshold = 0.001f}});
		ROJO_ASSERT(image.has_value());
		ROJO_ASSERT(Matches(*image, clear, scene, 4, 0.001f));
	}
	return true;
}

// A green splat in front saturates the middle of the picture, where the red one behind must not arrive.
ROJO_TEST(TransmittanceSkipsSaturatedPixels)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	const Scene scene = Ordered({Disc(0.0f, 0.0f, 0.7f, {1.0f, 0.0f, 0.0f, 0.9f}),
	                             Disc(0.0f, 0.0f, 0.7f, {0.0f, 1.0f, 0.0f, 0.75f})});

	const std::optional<Image> one = Render(clear, scene, {{.chunkCount = 1, .saturationThreshold = 0.5f}});
	const std::optional<Image> two = Render(clear, scene, {{.chunkCount = 2, .saturationThreshold = 0.5f}});
	ROJO_ASSERT(one.has_value() && two.has_value());
	ROJO_ASSERT(Matches(*one, clear, scene, 1, 0.5f));
	ROJO_ASSERT(Matches(*two, clear, scene, 2, 0.5f));
#ifndef MSPLAT_ROJO_NULL
	// Without a stencil pass between them, red shows through the green; with one, it does not
	ROJO_ASSERT(Channel(*one, 32, 32, 0) > 45);
	ROJO_ASSERT_EQ(0, Channel(*two, 32, 32, 0));
	// Away from the middle nothing is saturated, and both arrive
	ROJO_ASSERT(Channel(*two, 32 + 16, 32, 0) > 20);
#endif
	return true;
}

// Saturation in one corner only. A stencil pass that reads the accumulation texture mirrored in x or in y
// marks pixels on another side.
ROJO_TEST(TransmittanceMarksThePixelsThatSaturated)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	// Red over everything, and nearer, green up and to the right
	const Scene scene = Ordered({Disc(0.0f, 0.0f, 1.3f, {1.0f, 0.0f, 0.0f, 0.9f}),
	                             Disc(0.45f, 0.4f, 0.55f, {0.0f, 1.0f, 0.0f, 0.75f})});

	const std::optional<Image> image = Render(clear, scene, {{.chunkCount = 2, .saturationThreshold = 0.5f}});
	ROJO_ASSERT(image.has_value());
	ROJO_ASSERT(Matches(*image, clear, scene, 2, 0.5f));
#ifndef MSPLAT_ROJO_NULL
	// The middle of the green disc, and where its mirror images are
	ROJO_ASSERT_EQ(0, Channel(*image, 46, 19, 0));
	ROJO_ASSERT(Channel(*image, 17, 19, 0) > 40);
	ROJO_ASSERT(Channel(*image, 46, 44, 0) > 40);
#endif
	return true;
}

// A splat whose second axis points the other way winds the other way round. It is drawn like any other, and
// the stencil keeps it off saturated pixels like any other.
ROJO_TEST(TransmittanceDrawsAndSkipsMirroredSplats)
{
	const Color       clear{0.0f, 0.0f, 0.0f, 1.0f};
	const RasterSplat red   = RasterSplat::Make({0.0f, 0.0f}, 0.5f, {0.7f, 0.0f}, {0.0f, -0.7f}, {1.0f, 0.0f, 0.0f, 0.9f});
	const Scene       scene = Ordered({red, Disc(0.0f, 0.0f, 0.7f, {0.0f, 1.0f, 0.0f, 0.75f})});

	const std::optional<Image> one = Render(clear, scene, {{.chunkCount = 1, .saturationThreshold = 0.5f}});
	const std::optional<Image> two = Render(clear, scene, {{.chunkCount = 2, .saturationThreshold = 0.5f}});
	ROJO_ASSERT(one.has_value() && two.has_value());
	ROJO_ASSERT(Matches(*one, clear, scene, 1, 0.5f));
	ROJO_ASSERT(Matches(*two, clear, scene, 2, 0.5f));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Channel(*one, 32, 32, 0) > 45);
	ROJO_ASSERT_EQ(0, Channel(*two, 32, 32, 0));
	ROJO_ASSERT(Channel(*two, 32 + 16, 32, 0) > 20);
#endif
	return true;
}

// The mark stays for every later chunk, and a pixel can saturate after a later chunk than the first.
ROJO_TEST(TransmittanceKeepsTheStencilThroughLaterChunks)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	// Green saturates after the first of three chunks
	const Scene early = Ordered({Disc(0.0f, 0.0f, 0.7f, {0.0f, 0.0f, 1.0f, 1.0f}),
	                             Disc(0.0f, 0.0f, 0.7f, {1.0f, 0.0f, 0.0f, 0.9f}),
	                             Disc(0.0f, 0.0f, 0.7f, {0.0f, 1.0f, 0.0f, 0.75f})});
	// Green leaves 0.4 and red 0.16, so only the second stencil pass marks the middle
	const Scene late = Ordered({Disc(0.0f, 0.0f, 0.7f, {0.0f, 0.0f, 1.0f, 1.0f}),
	                            Disc(0.0f, 0.0f, 0.7f, {1.0f, 0.0f, 0.0f, 0.6f}),
	                            Disc(0.0f, 0.0f, 0.7f, {0.0f, 1.0f, 0.0f, 0.6f})});

	const std::optional<Image> first  = Render(clear, early, {{.chunkCount = 3, .saturationThreshold = 0.5f}});
	const std::optional<Image> second = Render(clear, late, {{.chunkCount = 3, .saturationThreshold = 0.3f}});
	ROJO_ASSERT(first.has_value() && second.has_value());
	ROJO_ASSERT(Matches(*first, clear, early, 3, 0.5f));
	ROJO_ASSERT(Matches(*second, clear, late, 3, 0.3f));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(0, Channel(*first, 32, 32, 0));
	ROJO_ASSERT_EQ(0, Channel(*first, 32, 32, 2));
	ROJO_ASSERT(Channel(*second, 32, 32, 0) > 40);
	ROJO_ASSERT_EQ(0, Channel(*second, 32, 32, 2));
#endif
	return true;
}

// Above 1 every pixel counts as saturated, covered or not, so nothing after the first chunk is drawn. At
// exactly 1, a pixel that nothing covers is not saturated.
ROJO_TEST(TransmittanceThresholdReachesTheStencilPass)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	const Scene scene = Ordered({Disc(-0.5f, 0.0f, 0.4f, {1.0f, 0.0f, 0.0f, 0.9f}),
	                             Disc(0.5f, 0.0f, 0.4f, {0.0f, 1.0f, 0.0f, 0.9f})});

	for (float threshold : {0.001f, 1.0f, 1.001f})
	{
		const std::optional<Image> image = Render(clear, scene, {{.chunkCount = 2, .saturationThreshold = threshold}});
		ROJO_ASSERT(image.has_value());
		ROJO_ASSERT(Matches(*image, clear, scene, 2, threshold));
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT(Channel(*image, 47, 32, 1) > 150);
		ROJO_ASSERT_EQ(threshold > 1.0f, Channel(*image, 16, 32, 0) == 0);
#endif
	}
	return true;
}

// Chunk counts outside 1 to 8 are clamped: 0 writes the arguments of one chunk, 100 those of eight.
ROJO_TEST(TransmittanceClampsTheChunkCount)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	const Scene scene = TranslucentScene();
	for (uint32_t chunks : {0u, 100u})
	{
		const std::optional<Image> image = Render(clear, scene, {{.chunkCount = chunks, .saturationThreshold = 0.001f}});
		ROJO_ASSERT(image.has_value());
		ROJO_ASSERT(Matches(*image, clear, scene, 1, 0.001f));
	}

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	Result<TransmittanceRaster> raster = TransmittanceRaster::Create(device, Format::RGBA8Unorm);
	ROJO_ASSERT(raster.has_value());
	constexpr uint32_t kSplats   = 17;
	constexpr uint32_t kUnset    = 0xDEADBEEF;
	constexpr uint64_t kArgsSize = TransmittanceRaster::kMaxChunks * sizeof(DrawIndexedIndirectArgs);
	Buffer             count     = device.createBuffer({.size = sizeof(uint32_t), .memory = Memory::Upload, .label = "count"}, std::as_bytes(std::span(&kSplats, 1))).value();
	Fence              fence     = device.createFence(0, "done").value();
	uint64_t           frame     = 0;
	{
		Transfer transfer(device);
		for (uint32_t chunks : {0u, 100u})
		{
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "chunks");
			list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy | Stage::ComputeShader, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}});
			list.fillBuffer(raster->DrawArgs(), 0, kArgsSize, kUnset);
			list.barrier(std::array{kCopyToCompute});
			raster->WriteDrawArgs(device, list, count, chunks);
			list.barrier(std::array{kComputeToCopy});
			const Buffer back = transfer.Readback(list, raster->DrawArgs(), kArgsSize);
			Submit(device, list, fence, ++frame);
			device.wait({fence, frame}, UINT64_MAX);
#ifndef MSPLAT_ROJO_NULL
			const auto args = transfer.Read<DrawIndexedIndirectArgs>(back, TransmittanceRaster::kMaxChunks);
			if (chunks == 0)
			{
				ROJO_ASSERT_EQ(kSplats, args[0].instanceCount);
				ROJO_ASSERT_EQ(kUnset, args[1].instanceCount);
			}
			else
			{
				// Geometric front-loaded partition of 17 splats across 8 chunks
				const auto chunkRanges = GeometricChunkRanges(kSplats, TransmittanceRaster::kMaxChunks);
				for (uint32_t i = 0; i < TransmittanceRaster::kMaxChunks; ++i)
				{
					ROJO_ASSERT_EQ(chunkRanges[i].second - chunkRanges[i].first, args[i].instanceCount);
				}
			}
#endif
		}
	}
	device.destroy(fence);
	device.destroy(count);
	raster->Destroy(device);
	return true;
}

// The whole chain, through the frame that rojo-renderer records.
ROJO_TEST(TransmittanceRendererMatchesTheHardwarePath)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	const msplat::engine::SplatSoA splats = ToSoA(Cloud(6, 0.5f));
	const Extent2D                 extent{96, 64};
	const std::array               frames{Frame{{0.0f, 0.0f, 3.0f}, extent, {}},
	                                      Frame{{0.0f, 0.0f, 3.0f}, extent, Culling(1, 0.001f)},
	                                      Frame{{0.0f, 0.0f, 3.0f}, extent, Culling(4, 0.001f)}};
	const std::vector<Image>       images = RunAlone(test.device, splats, frames);
#ifndef MSPLAT_ROJO_NULL
	int lit = 0;
	for (size_t i = 0; i < images[0].size(); i += 4)
	{
		lit += images[0][i] > 20;
	}
	ROJO_ASSERT(lit > 200);
	ROJO_ASSERT(Difference(images[0], images[1]) <= 3);
	ROJO_ASSERT(Difference(images[0], images[2]) <= 3);
#endif
	return true;
}

// Frames that overlap on the GPU, with the target's size and the technique changing between them.
ROJO_TEST(TransmittanceRendererRunsOverlappingFramesThroughResize)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	const msplat::engine::SplatSoA splats = ToSoA(Cloud(300, 0.8f));
	const msplat::math::vec3       front(0.0f, 0.0f, 3.0f), side(2.0f, 0.5f, 2.0f);
	const std::array               frames{Frame{front, {64, 64}, Culling(4, 0.05f)},
	                                      Frame{side, {64, 64}, Culling(4, 0.05f)},
	                                      Frame{front, {160, 96}, Culling(3, 0.5f)},
	                                      Frame{side, {96, 48}, {}},
	                                      Frame{side, {96, 48}, Culling(2, 0.05f)},
	                                      Frame{front, {64, 64}, Culling(4, 0.05f)}};
	const std::vector<Image>       alone = RunAlone(test.device, splats, frames);

	SplatScene               scene      = SplatScene::Create(test.device, splats).value();
	SplatRenderer            renderer   = SplatRenderer::Create(test.device, scene.Count(), kColorFormat).value();
	const std::vector<Image> overlapped = RunFrames(test.device, renderer, scene, frames);
	renderer.Destroy(test.device);
	scene.Destroy(test.device);
#ifndef MSPLAT_ROJO_NULL
	// A left-over frame must not pass for the next one
	ROJO_ASSERT(alone[0] != alone[1]);
	for (size_t f = 0; f < frames.size(); ++f)
	{
		if (overlapped[f] != alone[f])
		{
			std::cerr << "frame " << f << " differs from an isolated run's by up to " << Difference(overlapped[f], alone[f]) << std::endl;
			return false;
		}
	}
#endif
	return true;
}

// Textures that cannot be made are reported before the frame starts. Nothing is left half made: the next
// size that can be made draws as before.
ROJO_TEST(TransmittanceReportsAFailedResizeBetweenFrames)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device                        &device = test.device;
	const msplat::engine::SplatSoA splats = ToSoA(Cloud(6, 0.5f));
	Frame                          frame{{0.0f, 0.0f, 3.0f}, {96, 64}, Culling(2, 0.05f)};
	// Exhausting descriptor views targets the multi-pass fallback's sampled accumulation view (TBDR transients create no view).
	frame.settings.tbdrSinglePass = false;
	SplatScene    scene           = SplatScene::Create(device, splats).value();
	SplatRenderer renderer        = SplatRenderer::Create(device, scene.Count(), kColorFormat).value();
	const Image   before          = RunFrames(device, renderer, scene, std::span(&frame, 1)).front();

	const std::vector<IndexRange> taken   = TakeViews(device);
	const Result<void>            resized = renderer.Resize(device, {64, 64}, frame.settings);
	ROJO_ASSERT(!resized.has_value());
	GiveBackViews(device, taken);

	const Image after = RunFrames(device, renderer, scene, std::span(&frame, 1)).front();
	ROJO_ASSERT(before == after);
	renderer.Destroy(device);
	scene.Destroy(device);
	return true;
}

// A capture draws with the technique of its options. A threshold above 1 leaves only the nearer half.
ROJO_TEST(TransmittanceCaptureUsesTheOptions)
{
	const std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("msplat-rojo-culled-{}.ppm", std::random_device{}());
	// Left and right of the middle, the right one nearer to the camera
	const msplat::engine::SplatSoA splats = ToSoA({{{-0.5f, 0.0f, 0.0f}, 0.08f, {1.0f, 1.0f, 1.0f}, 0.99f},
	                                               {{0.5f, 0.0f, 0.3f}, 0.08f, {1.0f, 1.0f, 1.0f}, 0.99f}});
	TestDevice                     test(2);
	ROJO_ASSERT(test.valid);
	SplatScene    scene    = SplatScene::Create(test.device, splats).value();
	SplatRenderer renderer = SplatRenderer::Create(test.device, scene.Count(), kColorFormat).value();

	Options options;
	options.size    = {96, 64};
	options.capture = path;
	options.splats  = Culling(2, 1.001f);
	ROJO_ASSERT(RunCapture(test.device, renderer, scene, options, {}).has_value());
	renderer.Destroy(test.device);
	scene.Destroy(test.device);

	std::ifstream     file(path, std::ios::binary);
	const std::string image{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
	file.close();        // Windows does not remove an open file
	std::filesystem::remove(path);
	const std::string header = "P6\n96 64\n255\n";
	ROJO_ASSERT(image.starts_with(header) && image.size() == header.size() + 96 * 64 * 3);
#ifndef MSPLAT_ROJO_NULL
	int left = 0, right = 0;
	for (int y = 0; y < 64; ++y)
	{
		for (int x = 0; x < 96; ++x)
		{
			const int red           = static_cast<uint8_t>(image[header.size() + (y * 96 + x) * 3]);
			(x < 48 ? left : right) = std::max(x < 48 ? left : right, red);
		}
	}
	ROJO_ASSERT(right > 200);
	ROJO_ASSERT_EQ(0, left);
#endif
	return true;
}
