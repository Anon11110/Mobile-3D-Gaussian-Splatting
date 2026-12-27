#include "splat_raster.h"
#include "splat_types.h"
#include "test_support.h"
#include <algorithm>
#include <cmath>
#include <optional>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatRaster;

namespace
{

constexpr uint32_t kSize     = 64;        // 256-byte rows, the copy pitch alignment
constexpr uint32_t kRowPitch = kSize * 4;

using Color = std::array<float, 4>;
using Image = std::vector<uint8_t>;        // RGBA8, row 0 at the top

// The target stores 8 bits, so each blend rounds its result by about half a step and two
// overlapping splats round twice.
constexpr float kTolerance = 1.5f / 255.0f;

// Pixels this close to a rim (in squared radius) are not compared: there, interpolation
// precision decides whether the fragment is discarded.
constexpr float kRimBand = 0.02f;

// A splat placed in NDC; `basis1` and `basis2` are canonical sqrt(8)*sigma axes.
RasterSplat MakeSplat(std::array<float, 2> centre, std::array<float, 2> basis1, std::array<float, 2> basis2, const Color &color, float depthNDC = 0.5f)
{
	return RasterSplat::Make(centre, depthNDC, basis1, basis2, color);
}

// Draws through the indirect record into a cleared target and returns its pixels.
// Returns nothing when the device or the pass under test could not be created.
std::optional<Image> Render(const Color &clear, std::span<const RasterSplat> splats, std::span<const uint32_t> indices, uint32_t instanceCount)
{
	TestDevice test;
	if (!test.valid)
	{
		return std::nullopt;
	}
	Device &device = test.device;

	Result<SplatRaster> raster = SplatRaster::Create(device, Format::RGBA8Unorm);
	if (!raster)
	{
		std::cerr << "SplatRaster::Create: " << raster.error().message << std::endl;
		return std::nullopt;
	}

	const DrawIndexedIndirectArgs args{.drawId = 0, .indexCount = 4, .instanceCount = instanceCount, .firstIndex = 0, .baseVertex = 0, .firstInstance = 0};

	Buffer  splatBuffer = device.createBuffer({.size = splats.size_bytes(), .memory = Memory::Upload, .label = "splats"}, std::as_bytes(splats)).value();
	Buffer  indexBuffer = device.createBuffer({.size = indices.size_bytes(), .memory = Memory::Upload, .label = "indices"}, std::as_bytes(indices)).value();
	Buffer  argsBuffer  = device.createBuffer({.size = sizeof(args), .memory = Memory::Upload, .usage = BufferUsage::IndirectArgs, .label = "args"}, std::as_bytes(std::span(&args, 1))).value();
	Buffer  readback    = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "readback"}).value();
	Texture target      = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
	Fence   fence       = device.createFence(0, "done").value();

	device.beginFrame();
	CommandList      list = device.acquireCommandList(QueueType::Graphics, "splats");
	const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);
	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {clear[0], clear[1], clear[2], clear[3]}}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, kSize, kSize}, .label = "splats"});
	list.setViewport({.width = float(kSize), .height = float(kSize)});
	list.setScissor({0, 0, kSize, kSize});
	raster->Draw(device, list, indexBuffer, splatBuffer, argsBuffer);
	list.endRenderPass();
	const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(target, {.extent = {kSize, kSize, 1}}, readback, {.rowPitch = kRowPitch});
	SubmitAndWait(device, list, fence);

	Image image(kRowPitch * kSize);
	std::memcpy(image.data(), device.cpuPointer(readback), image.size());

	device.destroy(fence);
	device.destroy(target);
	for (Buffer buffer : {splatBuffer, indexBuffer, argsBuffer, readback})
	{
		device.destroy(buffer);
	}
	raster->Destroy(device);
	return image;
}

// The expected colour of one pixel after blending `drawn`, in order, over the clear colour.
// Returns nothing for a pixel on the rim of any splat.
std::optional<Color> ExpectedPixel(const Color &clear, std::span<const RasterSplat> drawn, uint32_t column, uint32_t row)
{
	// The pixel centre in NDC: clip +y is up and row 0 is the top of the image.
	const float x = (static_cast<float>(column) + 0.5f) / kSize * 2.0f - 1.0f;
	const float y = 1.0f - (static_cast<float>(row) + 0.5f) / kSize * 2.0f;

	Color result = clear;
	for (const RasterSplat &splat : drawn)
	{
		const auto  a     = splat.UnpackBasis1();
		const auto  b     = splat.UnpackBasis2();
		const auto  color = splat.UnpackColor();
		const float dx    = x - splat.centerNDC[0];
		const float dy    = y - splat.centerNDC[1];
		// Solve (dx, dy) = u * basis1 + v * basis2 (shrunk bases, canonical [-1, 1] UV).
		const float det    = a[0] * b[1] - b[0] * a[1];
		const float u      = (dx * b[1] - b[0] * dy) / det;
		const float v      = (a[0] * dy - dx * a[1]) / det;
		const float distSq = u * u + v * v;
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
			result[channel] = color[channel] * alpha + result[channel] * (1.0f - alpha);
		}
		// Alpha blends with both factors One, and the target clamps the sum.
		result[3] = std::min(alpha + result[3], 1.0f);
	}
	return result;
}

// Compares every pixel with the model.
bool Matches(const Image &image, const Color &clear, std::span<const RasterSplat> drawn)
{
#ifdef MSPLAT_ROJO_NULL
	// The null backend draws nothing to compare.
	return true;
#endif
	for (uint32_t row = 0; row < kSize; ++row)
	{
		for (uint32_t column = 0; column < kSize; ++column)
		{
			const std::optional<Color> expected = ExpectedPixel(clear, drawn, column, row);
			if (!expected)
			{
				continue;
			}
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
	return true;
}

}        // namespace

ROJO_TEST(SplatRasterDrawsGaussianInsideItsEllipse)
{
	const Color          clear{0.2f, 0.4f, 0.6f, 0.2f};
	const std::array     splats{MakeSplat({0.0f, 0.0f}, {0.5f, 0.0f}, {0.0f, 0.25f}, {0.9f, 0.5f, 0.1f, 0.6f})};
	const std::array     indices{0u};
	std::optional<Image> image = Render(clear, splats, indices, 1);
	ROJO_ASSERT(image.has_value());
	ROJO_ASSERT(Matches(*image, clear, splats));
	return true;
}

ROJO_TEST(SplatRasterPutsPositiveClipYAtTheTop)
{
	const Color      clear{0.0f, 0.0f, 0.0f, 1.0f};
	const std::array indices{0u};
	// Check valid NDC depths across [0, 1] render identically.
	for (float depth : {0.0f, 0.5f, 1.0f})
	{
		const std::array     splats{MakeSplat({0.0f, 0.5f}, {0.25f, 0.0f}, {0.0f, 0.25f}, {1.0f, 1.0f, 1.0f, 1.0f}, depth)};
		std::optional<Image> image = Render(clear, splats, indices, 1);
		ROJO_ASSERT(image.has_value());
		ROJO_ASSERT(Matches(*image, clear, splats));
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT((*image)[16 * kRowPitch + 32 * 4] > 200);
		ROJO_ASSERT_EQ(0, int((*image)[47 * kRowPitch + 32 * 4]));
#endif
	}
	return true;
}

ROJO_TEST(SplatRasterFollowsRotatedBasis)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	// Semi-axes of 0.7 and 0.2, turned 30 degrees counter-clockwise.
	const std::array     splats{MakeSplat({0.1f, -0.2f}, {0.606f, 0.35f}, {-0.1f, 0.173f}, {1.0f, 1.0f, 1.0f, 1.0f})};
	const std::array     indices{0u};
	std::optional<Image> image = Render(clear, splats, indices, 1);
	ROJO_ASSERT(image.has_value());
	ROJO_ASSERT(Matches(*image, clear, splats));
#ifndef MSPLAT_ROJO_NULL
	// Up the long axis is covered; its mirror image below the centre is not.
	ROJO_ASSERT((*image)[31 * kRowPitch + 46 * 4] > 40);
	ROJO_ASSERT_EQ(0, int((*image)[45 * kRowPitch + 46 * 4]));
#endif
	return true;
}

ROJO_TEST(SplatRasterDrawsMirroredBasis)
{
	const Color clear{0.0f, 0.0f, 0.0f, 1.0f};
	// The second axis points the other way, so the quad winds clockwise.
	const std::array     splats{MakeSplat({0.1f, -0.2f}, {0.606f, 0.35f}, {0.1f, -0.173f}, {1.0f, 1.0f, 1.0f, 1.0f})};
	const std::array     indices{0u};
	std::optional<Image> image = Render(clear, splats, indices, 1);
	ROJO_ASSERT(image.has_value());
	ROJO_ASSERT(Matches(*image, clear, splats));
	return true;
}

ROJO_TEST(SplatRasterBlendsInSortedOrder)
{
	const Color       clear{0.0f, 0.0f, 0.0f, 0.1f};
	const RasterSplat red   = MakeSplat({-0.2f, 0.0f}, {0.6f, 0.0f}, {0.0f, 0.6f}, {1.0f, 0.0f, 0.0f, 0.8f});
	const RasterSplat green = MakeSplat({0.2f, 0.0f}, {0.6f, 0.0f}, {0.0f, 0.6f}, {0.0f, 1.0f, 0.0f, 0.8f});
	const std::array  splats{red, green};

	std::optional<Image> redFirst = Render(clear, splats, std::array{0u, 1u}, 2);
	ROJO_ASSERT(redFirst.has_value());
	ROJO_ASSERT(Matches(*redFirst, clear, std::array{red, green}));

	std::optional<Image> greenFirst = Render(clear, splats, std::array{1u, 0u}, 2);
	ROJO_ASSERT(greenFirst.has_value());
	ROJO_ASSERT(Matches(*greenFirst, clear, std::array{green, red}));

#ifndef MSPLAT_ROJO_NULL
	// At the shared centre, whichever splat is drawn last dominates.
	const size_t centre = 32 * kRowPitch + 32 * 4;
	ROJO_ASSERT((*redFirst)[centre + 1] > (*redFirst)[centre] + 40);
	ROJO_ASSERT((*greenFirst)[centre] > (*greenFirst)[centre + 1] + 40);
#endif
	return true;
}

ROJO_TEST(SplatRasterDrawsTheRecordedInstanceCount)
{
	const Color      clear{0.1f, 0.2f, 0.3f, 1.0f};
	const std::array splats{MakeSplat({-0.5f, 0.5f}, {0.25f, 0.0f}, {0.0f, 0.25f}, {1.0f, 0.0f, 0.0f, 1.0f}),
	                        MakeSplat({0.5f, 0.5f}, {0.25f, 0.0f}, {0.0f, 0.25f}, {0.0f, 1.0f, 0.0f, 1.0f}),
	                        MakeSplat({0.0f, -0.5f}, {0.25f, 0.0f}, {0.0f, 0.25f}, {0.0f, 0.0f, 1.0f, 1.0f})};
	const std::array indices{2u, 0u, 1u};

	std::optional<Image> none = Render(clear, splats, indices, 0);
	ROJO_ASSERT(none.has_value());
	ROJO_ASSERT(Matches(*none, clear, {}));

	std::optional<Image> firstTwo = Render(clear, splats, indices, 2);
	ROJO_ASSERT(firstTwo.has_value());
	ROJO_ASSERT(Matches(*firstTwo, clear, std::array{splats[2], splats[0]}));
	return true;
}

// A translucent splat shrinks its proxy quad tightly via the opacity-adaptive radius while matching
// the exact Gaussian falloff everywhere inside its visible footprint and discarding dead quad corners.
ROJO_TEST(SplatRasterDrawsTranslucentSplatWithTightQuad)
{
	const Color clear{0.1f, 0.2f, 0.3f, 0.5f};
	for (float alpha : {0.04f, 0.015f})
	{
		const std::array     splats{MakeSplat({0.0f, 0.0f}, {0.7f, 0.0f}, {0.0f, 0.45f}, {1.0f, 0.8f, 0.2f, alpha})};
		const std::array     indices{0u};
		std::optional<Image> image = Render(clear, splats, indices, 1);
		ROJO_ASSERT(image.has_value());
		ROJO_ASSERT(Matches(*image, clear, splats));
#ifndef MSPLAT_ROJO_NULL
		// Corner pixel lies outside the unit disc in canonical [-1, 1] UV and must remain exact clear colour.
		ROJO_ASSERT_EQ(26, int((*image)[0]));
		ROJO_ASSERT_EQ(51, int((*image)[1]));
		ROJO_ASSERT_EQ(77, int((*image)[2]));
#endif
	}
	return true;
}
