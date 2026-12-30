// Several models in one scene: the buffers, the image, moving, adding and removing.

#include "frame.h"
#include "models.h"
#include "splat_precompute.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "view.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/quaternion.hpp>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::engine::SplatSoA;
using msplat::rojo::PackedSplats;
using msplat::rojo::SortDevice;
using msplat::rojo::SplatModel;
using msplat::rojo::SplatPrecompute;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using msplat::rojo::renderer::ModelMatrix;
using msplat::rojo::renderer::SceneModels;
using msplat::rojo::renderer::Transform;
namespace math     = msplat::math;
namespace renderer = msplat::rojo::renderer;

namespace
{

constexpr Extent2D kExtent{128, 128};
constexpr uint32_t kRowPitch = 512;

// Random small splats of many colours in a cube, turned and stretched, with SH coefficients if asked for.
SplatSoA Cloud(uint32_t count, uint32_t shCoeffs, uint32_t seed)
{
	std::mt19937                          random(seed);
	std::uniform_real_distribution<float> unit(-1.0f, 1.0f);

	SplatSoA splats;
	splats.Resize(count, shCoeffs);
	for (uint32_t i = 0; i < count; ++i)
	{
		splats.posX[i]    = 0.7f * unit(random);
		splats.posY[i]    = 0.7f * unit(random);
		splats.posZ[i]    = 0.7f * unit(random);
		splats.scaleX[i]  = std::log(0.10f) + 0.5f * unit(random);
		splats.scaleY[i]  = std::log(0.05f) + 0.5f * unit(random);
		splats.scaleZ[i]  = std::log(0.03f) + 0.5f * unit(random);
		splats.rotX[i]    = unit(random);
		splats.rotY[i]    = unit(random);
		splats.rotZ[i]    = unit(random);
		splats.rotW[i]    = unit(random);
		splats.opacity[i] = unit(random);
		splats.fDc0[i]    = 1.5f * unit(random);
		splats.fDc1[i]    = 1.5f * unit(random);
		splats.fDc2[i]    = 1.5f * unit(random);
	}
	for (float &value : splats.fRest)
	{
		value = 0.5f * unit(random);
	}
	return splats;
}

struct Pose
{
	glm::vec3 position{0.0f};
	glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
	float     scale = 1.0f;

	math::mat4 Matrix() const
	{
		return glm::translate(glm::mat4(1.0f), position) * glm::mat4_cast(rotation) * glm::scale(glm::mat4(1.0f), glm::vec3(scale));
	}
};

Pose Place(glm::vec3 position, float degrees, glm::vec3 axis, float scale)
{
	return {position, glm::angleAxis(glm::radians(degrees), glm::normalize(axis)), scale};
}

// Appends `splats`, placed on the CPU, to `merged`, which has 45 SH coefficients per splat.
void Merge(SplatSoA &merged, const SplatSoA &splats, const Pose &placement)
{
	const uint32_t first = merged.numSplats;
	merged.Resize(first + splats.numSplats, 45);
	for (uint32_t i = 0; i < splats.numSplats; ++i)
	{
		const uint32_t  to       = first + i;
		const glm::vec3 position = glm::vec3(placement.Matrix() * glm::vec4(splats.posX[i], splats.posY[i], splats.posZ[i], 1.0f));
		merged.posX[to]          = position.x;
		merged.posY[to]          = position.y;
		merged.posZ[to]          = position.z;
		merged.scaleX[to]        = splats.scaleX[i] + std::log(placement.scale);
		merged.scaleY[to]        = splats.scaleY[i] + std::log(placement.scale);
		merged.scaleZ[to]        = splats.scaleZ[i] + std::log(placement.scale);
		// The file's order is (w, x, y, z)
		const glm::quat rotation = placement.rotation * glm::normalize(glm::quat(splats.rotX[i], splats.rotY[i], splats.rotZ[i], splats.rotW[i]));
		merged.rotX[to]          = rotation.w;
		merged.rotY[to]          = rotation.x;
		merged.rotZ[to]          = rotation.y;
		merged.rotW[to]          = rotation.z;
		merged.opacity[to]       = splats.opacity[i];
		merged.fDc0[to]          = splats.fDc0[i];
		merged.fDc1[to]          = splats.fDc1[i];
		merged.fDc2[to]          = splats.fDc2[i];
		// All of one channel, then the next
		const uint32_t perChannel = splats.shCoeffsPerSplat / 3;
		for (uint32_t channel = 0; channel < 3; ++channel)
		{
			for (uint32_t c = 0; c < perChannel; ++c)
			{
				merged.fRest[size_t(to) * 45 + channel * 15 + c] = splats.fRest[size_t(i) * splats.shCoeffsPerSplat + channel * perChannel + c];
			}
		}
	}
}

std::vector<std::pair<std::string, SplatSettings>> Techniques()
{
	return {{"hardware", {}},
	        {"transmittance", {.technique = SplatTechnique::TransmittanceCulling}},
	        {"compute", {.technique = SplatTechnique::ComputeRaster}},
	        {"CPU sort", {.sort = SortDevice::Cpu, .waitForSort = true}}};
}

msplat::app::Camera Camera()
{
	renderer::Options options;
	options.cameraPosition = {0.4f, 0.3f, 3.0f};
	options.size           = kExtent;
	return renderer::MakeCamera(options);
}

// Frames that record without waiting for each other; their images are read after Wait.
struct Frames
{
	TestDevice           test;
	Fence                fence;
	uint64_t             frame = 0;
	std::vector<Texture> targets;
	std::vector<Buffer>  images;

	Frames()
	{
		if (test.valid)
		{
			fence = test.device.createFence(0, "frames").value();
		}
	}
	Frames(const Frames &)            = delete;
	Frames &operator=(const Frames &) = delete;
	~Frames()
	{
		if (!test.valid)
		{
			return;
		}
		Wait();
		for (Texture target : targets)
		{
			test.device.destroy(target);
		}
		for (Buffer image : images)
		{
			test.device.destroy(image);
		}
		test.device.destroy(fence);
	}

	void Wait()
	{
		test.device.wait({fence, frame}, UINT64_MAX);
	}

	// Records a frame, calls `recorded`, and submits the frame. The renderer is resized already. Returns the
	// number of the image.
	template <class Recorded>
	size_t Draw(SplatRenderer &splats, const SplatScene &scene, const SplatSettings &settings, Recorded recorded)
	{
		Device &device = test.device;
		targets.push_back(device.createTexture({.format = renderer::kColorFormat, .extent = {kExtent.width, kExtent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value());
		images.push_back(device.createBuffer({.size = kRowPitch * kExtent.height, .memory = Memory::Readback, .label = "image"}).value());

		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		renderer::RecordSplats(device, list, splats, scene, Camera(), targets.back(), kExtent, settings);
		const std::array toCopy{TextureBarrier{.texture = targets.back(), .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(targets.back(), {.extent = {kExtent.width, kExtent.height, 1}}, images.back(), {.rowPitch = kRowPitch});
		recorded();
		list.end();
		device.queue(QueueType::Graphics).submit(std::array{list}, {}, std::array{FenceValue{fence, ++frame}});
		splats.JoinCompute(device);        // Nothing without asyncCompute
		device.endFrame();
		return images.size() - 1;
	}
	size_t Draw(SplatRenderer &splats, const SplatScene &scene, const SplatSettings &settings)
	{
		return Draw(splats, scene, settings, [] {});
	}

	// After Wait.
	std::vector<uint8_t> Image(size_t index)
	{
		const auto *pixels = reinterpret_cast<const uint8_t *>(test.device.cpuPointer(images[index]));
		return {pixels, pixels + kRowPitch * kExtent.height};
	}
};

// The image of a scene made and drawn by itself. Empty when something could not be made.
std::vector<uint8_t> DrawAlone(std::span<const SplatModel> models, const SplatSettings &settings)
{
	Frames frames;
	if (!frames.test.valid)
	{
		return {};
	}
	Device &device = frames.test.device;
	auto    scene  = SplatScene::Create(device, models);
	if (!scene)
	{
		std::cerr << scene.error().message << std::endl;
		return {};
	}
	auto splats = SplatRenderer::Create(device, scene->Count(), renderer::kColorFormat);
	if (!splats || !splats->Resize(device, kExtent, settings, &scene->Positions()))
	{
		return {};
	}
	const size_t image = frames.Draw(*splats, *scene, settings);
	frames.Wait();
	std::vector<uint8_t> pixels = frames.Image(image);
	splats->Destroy(device);
	scene->Destroy(device);
	return pixels;
}

// The largest difference between two images, and the number of bytes that differ by more than 1.
std::pair<int, size_t> Difference(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b)
{
	if (a.size() != b.size())
	{
		return {256, SIZE_MAX};
	}
	std::pair<int, size_t> result{0, 0};
	for (size_t i = 0; i < a.size(); ++i)
	{
		const int difference = std::abs(int(a[i]) - int(b[i]));
		result.first         = std::max(result.first, difference);
		result.second += difference > 1;
	}
	return result;
}

// Same image up to rounding (and 24-bit quantized-depth tie swaps between workgroups): the GPU places the splats of a model, the other side did on the CPU.
bool SameImage(const std::vector<uint8_t> &actual, const std::vector<uint8_t> &expected, const std::string &what)
{
	const auto [largest, above] = Difference(actual, expected);
	if (largest <= 3 && above <= 16)
	{
		return true;
	}
	std::cerr << what << ": the images differ by up to " << largest << ", " << above << " bytes by more than 1" << std::endl;
	return false;
}

// Same image up to rounding, AoSoA-32 block-exponent grouping (merging two models changes which 31
// neighbours share each MXINT8 SH row's base-2 exponent), and smallest-three 10-bit quaternion quantization
// (quantizing placement.rotation * splat.rotation on CPU vs. multiplying modelRS * quatToMatrix(quant(q)) on GPU).
// TransmittanceCulling accumulates nearest-first ("under") directly into 8-bit UNORM, where per-splat rounding
// steps do not decay as they do in "over" blending or FP16 ComputeRaster, amplifying tiny alpha shifts slightly.
bool SameMergedImage(const std::vector<uint8_t> &actual, const std::vector<uint8_t> &expected, const std::string &what,
                     SplatTechnique technique)
{
	const auto [largest, above] = Difference(actual, expected);
	const int    maxDiff        = technique == SplatTechnique::TransmittanceCulling ? 6 : 3;
	const size_t maxAbove       = technique == SplatTechnique::TransmittanceCulling ? 1500 : 256;
	if (largest <= maxDiff && above <= maxAbove)
	{
		return true;
	}
	std::cerr << what << ": the images differ by up to " << largest << ", " << above << " bytes by more than 1" << std::endl;
	return false;
}

size_t NotBackground(const std::vector<uint8_t> &image)
{
	size_t count = 0;
	for (size_t i = 0; i + 3 < image.size(); i += 4)
	{
		count += image[i] > 8 || image[i + 1] > 8 || image[i + 2] > 8;
	}
	return count;
}

struct TempDirectory
{
	std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("msplat-rojo-models-{}", std::random_device{}());

	TempDirectory()
	{
		std::filesystem::create_directory(path);
	}
	TempDirectory(const TempDirectory &)            = delete;
	TempDirectory &operator=(const TempDirectory &) = delete;
	~TempDirectory()
	{
		std::error_code ignored;
		std::filesystem::remove_all(path, ignored);
	}

	// A .splat file: per splat a position, three sizes, a colour and a rotation in bytes.
	std::filesystem::path Splats(const char *name, uint32_t count, uint32_t seed) const
	{
		std::mt19937                          random(seed);
		std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
		std::ofstream                         file(path / name, std::ios::binary);
		for (uint32_t i = 0; i < count; ++i)
		{
			const float   values[6] = {0.7f * unit(random), 0.7f * unit(random), 0.7f * unit(random), 0.08f, 0.05f, 0.03f};
			const uint8_t bytes[8]  = {uint8_t(random()), uint8_t(random()), uint8_t(random()), 160, 255, 128, 128, 128};
			file.write(reinterpret_cast<const char *>(values), sizeof(values));
			file.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
		}
		return path / name;
	}
};

// Collects the warnings and errors of the devices that exist while this does. With validation on,
// destroyDevice warns about every object still alive.
struct Warnings
{
	std::vector<std::string> all;

	Warnings()
	{
		setMessageCallback(
		    [](MessageSeverity severity, std::string_view message, void *user) {
			    if (severity != MessageSeverity::Info)
			    {
				    std::cerr << message << std::endl;
				    static_cast<std::vector<std::string> *>(user)->emplace_back(message);
			    }
		    },
		    &all);
	}
	Warnings(const Warnings &)            = delete;
	Warnings &operator=(const Warnings &) = delete;
	~Warnings()
	{
		setMessageCallback(nullptr, nullptr);
	}
};

}        // namespace

// Two and three models of different sizes and SH degrees: every buffer against the inputs.
ROJO_TEST(RojoModelsPackOneAfterTheOther)
{
	const std::array<uint32_t, 3> counts{2, 3, 1};
	const std::array<uint32_t, 3> coefficients{45, 0, 9};
	std::array<SplatSoA, 3>       splats;
	std::array<math::mat4, 3>     matrices;
	for (size_t m = 0; m < 3; ++m)
	{
		splats[m].Resize(counts[m], coefficients[m]);
		for (uint32_t i = 0; i < counts[m]; ++i)
		{
			const float tag     = float(10 * m + i);
			splats[m].posX[i]   = tag;
			splats[m].posY[i]   = tag + 0.25f;
			splats[m].posZ[i]   = tag + 0.5f;
			splats[m].scaleX[i] = std::log(1.0f + tag);
			splats[m].scaleY[i] = std::log(2.0f);
			splats[m].scaleZ[i] = std::log(3.0f);
			splats[m].rotX[i]   = 1.0f;
			// A logit of 0 is an opacity of 0.5, and no SH of degree 0 is a colour of 0.5
			splats[m].opacity[i] = 0.0f;
			for (uint32_t c = 0; c < coefficients[m]; ++c)
			{
				// Halves hold these exactly
				splats[m].fRest[size_t(i) * coefficients[m] + c] = tag + float(c) / 64.0f;
			}
		}
		matrices[m] = glm::translate(glm::mat4(1.0f), glm::vec3(float(m), 0.0f, -1.0f));
	}
	ROJO_ASSERT_EQ(uint32_t(1), splats[2].shDegree);

	for (size_t used : {size_t(2), size_t(3)})
	{
		std::vector<SplatModel> models;
		for (size_t m = 0; m < used; ++m)
		{
			models.push_back({&splats[m], matrices[m]});
		}
		const PackedSplats packed = msplat::rojo::PackSplats(models);

		std::vector<msplat::rojo::PackedPosition>  positions;
		std::vector<msplat::rojo::PackedQuatScale> quatScale;
		std::vector<float>                         modelMatrices;
		std::vector<uint32_t>                      colors;
		std::vector<float>                         fRest45;
		uint32_t                                   totalSplats = 0;
		const uint32_t                             idQuat      = msplat::rojo::PackQuatSmallestThree({0.0f, 0.0f, 0.0f, 1.0f});
		for (size_t m = 0; m < used; ++m)
		{
			const float *values = &matrices[m][0][0];
			modelMatrices.insert(modelMatrices.end(), values, values + 16);
			for (uint32_t i = 0; i < counts[m]; ++i)
			{
				const float tag = float(10 * m + i);
				positions.push_back({tag, tag + 0.25f, tag + 0.5f, msplat::rojo::PackOpacityMesh(0.5f, uint32_t(m))});
				quatScale.push_back({1.0f + tag, 2.0f, 3.0f, idQuat});
				colors.push_back(glm::packHalf2x16({0.5f, 0.5f}));
				colors.push_back(glm::packHalf2x16({0.5f, 0.5f}));
				++totalSplats;

				std::array<float, 45> rest{};
				const uint32_t        perChannel = coefficients[m] / 3;
				for (uint32_t channel = 0; channel < 3; ++channel)
				{
					for (uint32_t c = 0; c < perChannel; ++c)
					{
						rest[channel * 15 + c] = tag + float(channel * perChannel + c) / 64.0f;
					}
				}
				fRest45.insert(fRest45.end(), rest.begin(), rest.end());
			}
		}
		const std::vector<uint32_t> shRest = msplat::rojo::PackShRestMxInt8(fRest45, totalSplats, 45, 3);
		ROJO_ASSERT_EQ(positions.size(), packed.positions.size());
		for (size_t i = 0; i < positions.size(); ++i)
		{
			ROJO_ASSERT(packed.positions[i].x == positions[i].x && packed.positions[i].y == positions[i].y &&
			            packed.positions[i].z == positions[i].z && packed.positions[i].opacityMesh == positions[i].opacityMesh);
		}
		ROJO_ASSERT(packed.modelMatrices == modelMatrices);
		ROJO_ASSERT(packed.colors == colors);
		ROJO_ASSERT(packed.shRest == shRest);
		ROJO_ASSERT_EQ(uint32_t(3), packed.shDegree);
		ROJO_ASSERT_EQ(quatScale.size(), packed.quatScale.size());
		for (size_t i = 0; i < quatScale.size(); ++i)
		{
			ROJO_ASSERT(std::abs(packed.quatScale[i].scaleX - quatScale[i].scaleX) <= 1e-5f * std::max(1.0f, quatScale[i].scaleX));
			ROJO_ASSERT(std::abs(packed.quatScale[i].scaleY - quatScale[i].scaleY) <= 1e-5f * std::max(1.0f, quatScale[i].scaleY));
			ROJO_ASSERT(std::abs(packed.quatScale[i].scaleZ - quatScale[i].scaleZ) <= 1e-5f * std::max(1.0f, quatScale[i].scaleZ));
			ROJO_ASSERT_EQ(quatScale[i].quat, packed.quatScale[i].quat);
		}
	}

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const std::vector<SplatModel> models{{&splats[1], matrices[1]}, {&splats[2], matrices[2]}, {&splats[0], matrices[0]}};
	auto                          scene = SplatScene::Create(test.device, models);
	ROJO_ASSERT(scene.has_value());
	ROJO_ASSERT_EQ(uint32_t(6), scene->Count());
	ROJO_ASSERT_EQ(uint32_t(3), scene->ShDegree());
	// The centres in the world, in the order of the buffers
	ROJO_ASSERT_EQ(size_t(6), scene->Positions().size());
	ROJO_ASSERT(math::Length(scene->Positions()[0] - math::vec3(11.0f, 10.25f, 9.5f)) < 1e-5f);
	ROJO_ASSERT(math::Length(scene->Positions()[3] - math::vec3(22.0f, 20.25f, 19.5f)) < 1e-5f);
	ROJO_ASSERT(math::Length(scene->Positions()[5] - math::vec3(1.0f, 1.25f, 0.5f)) < 1e-5f);
	scene->Destroy(test.device);
	return true;
}

// Models that each fit are refused when all of them together do not.
ROJO_TEST(RojoModelsLimitTheSumOfTheirSplats)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	const uint32_t limit = SplatPrecompute::MaxSplats(test.device, 0);
	ROJO_ASSERT(limit < (1u << 25));        // Else this test needs too much memory
	SplatSoA splats;
	splats.Resize(limit / 16 + 1, 0);
	const std::vector<SplatModel> models(16, SplatModel{&splats});

	const auto scene = SplatScene::Create(test.device, models);
	ROJO_ASSERT(!scene.has_value());
	ROJO_ASSERT(scene.error().message.find(std::to_string(16ull * splats.numSplats)) != std::string::npos);
	return true;
}

// The models' counts are added up without wrapping, against the limit of the highest SH degree among them. The
// models claim splats and hold none: the limit is checked before any is read.
ROJO_TEST(RojoModelsCheckTheLimitBeforeReadingAnySplat)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	const auto claim = [](uint32_t count, uint32_t shDegree) {
		SplatSoA splats;
		splats.numSplats = count;
		splats.shDegree  = shDegree;
		return splats;
	};
	const auto refused = [&](std::span<const SplatModel> models, uint64_t total, uint32_t shDegree) {
		const auto scene = SplatScene::Create(test.device, models);
		ROJO_ASSERT(!scene.has_value());
		const std::string &message = scene.error().message;
		if (message.find(std::format("{} splats", total)) == std::string::npos || message.find(std::format("SH degree {}", shDegree)) == std::string::npos)
		{
			std::cerr << message << std::endl;
			return false;
		}
		return true;
	};

	// 2 to the 32 in all
	const SplatSoA                quarter = claim(1u << 30, 0);
	const std::vector<SplatModel> four(4, SplatModel{&quarter});
	ROJO_ASSERT(refused(four, 1ull << 32, 0));

	// One more than the limit of degree 3, the first model being of degree 0
	const uint32_t low = SplatPrecompute::MaxSplats(test.device, 3);
	// Where the two limits are one, the degree makes no difference to what is refused
	if (low < SplatPrecompute::MaxSplats(test.device, 0))
	{
		const SplatSoA                first = claim(1, 0), second = claim(low, 3);
		const std::vector<SplatModel> two{{&first}, {&second}};
		ROJO_ASSERT(refused(two, uint64_t(low) + 1, 3));
	}
	return true;
}

// Two overlapping models with matrices draw what one model draws that holds both, placed on the CPU.
ROJO_TEST(RojoModelsDrawAsOneMergedModel)
{
	const SplatSoA first = Cloud(400, 45, 1), second = Cloud(250, 0, 2);
	const Pose     a = Place({0.2f, -0.1f, 0.1f}, 35.0f, {1.0f, 2.0f, 0.5f}, 1.0f);
	const Pose     b = Place({-0.3f, 0.2f, 0.0f}, -70.0f, {0.0f, 1.0f, 1.0f}, 1.4f);
	SplatSoA       merged;
	Merge(merged, first, a);
	Merge(merged, second, b);

	const std::vector<SplatModel> two{{&second, b.Matrix()}, {&first, a.Matrix()}};        // The one without SH first
	const std::vector<SplatModel> one{{&merged}};

	// The order between the models matters: by depth, they take turns many times
	std::vector<std::pair<float, bool>> depths;
	for (uint32_t i = 0; i < merged.numSplats; ++i)
	{
		const math::vec4 view = Camera().GetViewMatrix() * math::vec4(merged.posX[i], merged.posY[i], merged.posZ[i], 1.0f);
		depths.emplace_back(view.z, i < first.numSplats);
	}
	std::sort(depths.begin(), depths.end());
	size_t turns = 0;
	for (size_t i = 1; i < depths.size(); ++i)
	{
		turns += depths[i].second != depths[i - 1].second;
	}
	ROJO_ASSERT(turns > 100);

	for (const auto &[name, settings] : Techniques())
	{
		const std::vector<uint8_t> expected = DrawAlone(one, settings);
		const std::vector<uint8_t> actual   = DrawAlone(two, settings);
		ROJO_ASSERT(!expected.empty() && !actual.empty());
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT(NotBackground(expected) > 2000);
		ROJO_ASSERT(SameMergedImage(actual, expected, name, settings.technique));
#endif
	}
	return true;
}

// Each frame shows the matrix it was recorded with, also when the model moves before the frame is submitted or
// while the GPU still works on it. With the CPU sort, a waiting frame has the order of the new positions.
ROJO_TEST(RojoModelsMoveBetweenOverlappingFrames)
{
	const SplatSoA first = Cloud(400, 45, 1), second = Cloud(400, 0, 2);
	const Pose     still = Place({0.0f, 0.0f, 0.0f}, 0.0f, {0.0f, 1.0f, 0.0f}, 1.0f);
	// Behind the other model, in front of it, and turned
	const std::array<Pose, 4> moves{Place({0.1f, 0.0f, -0.6f}, 0.0f, {0.0f, 1.0f, 0.0f}, 1.0f),
	                                Place({0.1f, 0.0f, 0.6f}, 0.0f, {0.0f, 1.0f, 0.0f}, 1.0f),
	                                Place({-0.2f, 0.1f, -0.4f}, 90.0f, {0.0f, 1.0f, 0.0f}, 1.2f),
	                                Place({0.1f, 0.0f, 0.3f}, 180.0f, {1.0f, 0.0f, 0.0f}, 0.8f)};
	for (const auto &[name, settings] : Techniques())
	{
		std::vector<std::vector<uint8_t>> expected;
		for (const Pose &move : moves)
		{
			const std::vector<SplatModel> models{{&first, still.Matrix()}, {&second, move.Matrix()}};
			expected.push_back(DrawAlone(models, settings));
			ROJO_ASSERT(!expected.back().empty());
		}

		Frames frames;
		ROJO_ASSERT(frames.test.valid);
		Device                       &device = frames.test.device;
		const std::vector<SplatModel> models{{&first, still.Matrix()}, {&second, moves[0].Matrix()}};
		auto                          scene = SplatScene::Create(device, models);
		ROJO_ASSERT(scene.has_value());
		auto splats = SplatRenderer::Create(device, scene->Count(), renderer::kColorFormat);
		ROJO_ASSERT(splats.has_value());

		std::vector<size_t> images;
		for (size_t i = 0; i < moves.size(); ++i)
		{
			ROJO_ASSERT(splats->Resize(device, kExtent, settings, &scene->Positions()).has_value());
			images.push_back(frames.Draw(*splats, *scene, settings, [&] {
				scene->SetMatrix(1, second, moves[(i + 1) % moves.size()].Matrix());
			}));
		}
		frames.Wait();
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < moves.size(); ++i)
		{
			ROJO_ASSERT(i == 0 || Difference(expected[i], expected[i - 1]).second > 1000);
			ROJO_ASSERT(SameImage(frames.Image(images[i]), expected[i], std::format("{}, frame {}", name, i)));
		}
#endif
		splats->Destroy(device);
		scene->Destroy(device);
	}
	return true;
}

// A scene of no models draws the background, with every technique and sort.
ROJO_TEST(RojoModelsEmptySceneDrawsTheBackground)
{
	for (const auto &[name, settings] : Techniques())
	{
		const std::vector<uint8_t> image = DrawAlone({}, settings);
		ROJO_ASSERT(!image.empty());
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < kExtent.height * kRowPitch; i += 4)
		{
			ROJO_ASSERT(image[i] == 0 && image[i + 1] == 0 && image[i + 2] == 0 && image[i + 3] == 255);
		}
#endif
	}
	return true;
}

// translate * rotZ * rotY * rotX * scale: by hand, (1, 2, 3) doubled, then turned by a quarter about x, y and z
// in turn, then moved.
ROJO_TEST(RojoModelsPlaceByScaleTurnAndMove)
{
	const math::mat4 matrix = ModelMatrix({.position = {10.0f, 20.0f, 30.0f}, .rotation = {90.0f, 90.0f, 90.0f}, .scale = 2.0f});
	const math::vec4 actual = matrix * math::vec4(1.0f, 2.0f, 3.0f, 1.0f);
	ROJO_ASSERT(math::Length(math::vec3(actual) - math::vec3(16.0f, 24.0f, 28.0f)) < 1e-5f);
	ROJO_ASSERT(ModelMatrix({}) == math::Identity());
	return true;
}

ROJO_TEST(RojoModelsLoadNamesAndReportsFiles)
{
	const TempDirectory directory;
	const auto          loaded = renderer::LoadModel(directory.Splats("five.splat", 5, 1));
	ROJO_ASSERT(loaded.has_value());
	ROJO_ASSERT(loaded->name == "five.splat");
	ROJO_ASSERT_EQ(uint32_t(5), loaded->splats->numSplats);

	const auto missing = renderer::LoadModel(directory.path / "missing.splat");
	ROJO_ASSERT(!missing.has_value());
	ROJO_ASSERT(missing.error().message.find("missing.splat") != std::string::npos);
	return true;
}

// Models are added and removed between frames that are not waited for, down to none and back.
ROJO_TEST(RojoModelsAreAddedAndRemovedBetweenFrames)
{
	const TempDirectory directory;
	const auto          fileA = directory.Splats("a.splat", 300, 1);
	const auto          fileB = directory.Splats("b.splat", 500, 2);
	const auto          a     = renderer::LoadModel(fileA);
	const auto          b     = renderer::LoadModel(fileB);
	ROJO_ASSERT(a.has_value() && b.has_value());
	const std::vector<SplatModel> onlyA{{a->splats.get()}}, onlyB{{b->splats.get()}}, both{{a->splats.get()}, {b->splats.get()}};

	for (const auto &[name, settings] : Techniques())
	{
		const std::array expected{DrawAlone(onlyA, settings), DrawAlone(both, settings), DrawAlone(onlyB, settings), DrawAlone({}, settings), DrawAlone(onlyA, settings)};

		Frames frames;
		ROJO_ASSERT(frames.test.valid);
		Device &device = frames.test.device;
		auto    models = SceneModels::Create(device, {*a});
		ROJO_ASSERT(models.has_value());

		std::vector<size_t> images;
		// As the window does it: the request, then either Apply replaces and resizes, or the renderer resizes
		const auto draw = [&](bool replaced) {
			if (models->Apply(device, kExtent, settings) != replaced)
			{
				std::cerr << name << ": Apply did not " << (replaced ? "" : "keep ") << "replace: " << models->Message() << std::endl;
				return false;
			}
			if (!replaced && !models->Renderer().Resize(device, kExtent, settings, &models->Scene().Positions()))
			{
				return false;
			}
			images.push_back(frames.Draw(models->Renderer(), models->Scene(), settings));
			return true;
		};
		ROJO_ASSERT(draw(false));
		models->RequestLoad(fileB);
		ROJO_ASSERT(draw(true));
		ROJO_ASSERT_EQ(uint32_t(800), models->Scene().Count());
		models->RequestRemove(0);
		ROJO_ASSERT(draw(true));
		ROJO_ASSERT(models->Models().size() == 1 && models->Models()[0].name == "b.splat");
		models->RequestRemove(0);
		ROJO_ASSERT(draw(true));
		ROJO_ASSERT(models->Models().empty() && models->Scene().Count() == 0);
		models->RequestLoad(fileA);
		ROJO_ASSERT(draw(true));
		ROJO_ASSERT(draw(false));        // A request is carried out once
		frames.Wait();
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < expected.size(); ++i)
		{
			ROJO_ASSERT(Difference(frames.Image(images[i]), expected[i]).first == 0);
		}
		ROJO_ASSERT(Difference(expected[0], expected[1]).second > 1000);
#endif
		models->Destroy(device);
	}
	return true;
}

// A model keeps its place through a change of the others.
ROJO_TEST(RojoModelsKeepTheirPlacesThroughARebuild)
{
	const TempDirectory directory;
	const auto          a = renderer::LoadModel(directory.Splats("a.splat", 30, 1));
	const auto          b = renderer::LoadModel(directory.Splats("b.splat", 20, 2));
	ROJO_ASSERT(a.has_value() && b.has_value());

	TestDevice test;
	ROJO_ASSERT(test.valid);
	auto models = SceneModels::Create(test.device, {*a, *b});
	ROJO_ASSERT(models.has_value());
	ROJO_ASSERT(models->Models()[0].id != models->Models()[1].id);
	const uint32_t kept = models->Models()[1].id;
	models->SetTransform(1, {.position = {5.0f, 0.0f, 0.0f}});
	const math::vec3 moved(b->splats->posX[0] + 5.0f, b->splats->posY[0], b->splats->posZ[0]);
	ROJO_ASSERT(math::Length(models->Scene().Positions()[30] - moved) < 1e-5f);

	models->RequestRemove(0);
	ROJO_ASSERT(models->Apply(test.device, kExtent, {}));
	ROJO_ASSERT(models->Models().size() == 1 && models->Models()[0].id == kept);
	ROJO_ASSERT(models->Models()[0].transform.position == math::vec3(5.0f, 0.0f, 0.0f));
	ROJO_ASSERT(math::Length(models->Scene().Positions()[0] - moved) < 1e-5f);
	models->Destroy(test.device);
	return true;
}

// A model that cannot be loaded, or a renderer that cannot be made for the new scene, leaves the old scene,
// which keeps drawing.
ROJO_TEST(RojoModelsStayWhenAChangeFails)
{
	const TempDirectory directory;
	const auto          fileB = directory.Splats("b.splat", 500, 2);
	const auto          a     = renderer::LoadModel(directory.Splats("a.splat", 300, 1));
	ROJO_ASSERT(a.has_value());
	const SplatSettings        settings{.technique = SplatTechnique::ComputeRaster};        // Its textures need views
	const std::vector<uint8_t> expected = DrawAlone(std::vector<SplatModel>{{a->splats.get()}}, settings);

	Frames frames;
	ROJO_ASSERT(frames.test.valid);
	Device &device = frames.test.device;
	auto    models = SceneModels::Create(device, {*a});
	ROJO_ASSERT(models.has_value());
	ROJO_ASSERT(models->Renderer().Resize(device, kExtent, settings).has_value());

	models->RequestLoad(directory.path / "missing.splat");
	ROJO_ASSERT(!models->Apply(device, kExtent, settings));
	ROJO_ASSERT(models->Message().find("missing.splat") != std::string::npos);

	const std::vector<IndexRange> taken = TakeViews(device);
	models->RequestLoad(fileB);
	const bool replaced = models->Apply(device, kExtent, settings);
	GiveBackViews(device, taken);
	ROJO_ASSERT(!replaced);
	ROJO_ASSERT(!models->Message().empty());
	ROJO_ASSERT(models->Models().size() == 1 && models->Scene().Count() == 300);
	const size_t image = frames.Draw(models->Renderer(), models->Scene(), settings);
	frames.Wait();
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Difference(frames.Image(image), expected).first == 0);
#endif

	models->RequestLoad(fileB);
	ROJO_ASSERT(models->Apply(device, kExtent, settings));
	ROJO_ASSERT(models->Message().empty() && models->Scene().Count() == 800);
	models->Destroy(device);
	return true;
}

// Loading, removing and a change that fails: every object is destroyed by the time the device is.
ROJO_TEST(RojoModelsLeakNothing)
{
	const TempDirectory directory;
	const auto          fileB = directory.Splats("b.splat", 50, 2);
	const auto          a     = renderer::LoadModel(directory.Splats("a.splat", 30, 1));
	ROJO_ASSERT(a.has_value());
	const SplatSettings settings{.technique = SplatTechnique::ComputeRaster};        // Its textures need views

	Warnings warnings;
	{
		TestDevice test;
		ROJO_ASSERT(test.valid);
		Device &device = test.device;
		auto    models = SceneModels::Create(device, {*a});
		ROJO_ASSERT(models.has_value());
		models->RequestLoad(fileB);
		ROJO_ASSERT(models->Apply(device, kExtent, settings));
		models->RequestRemove(0);
		ROJO_ASSERT(models->Apply(device, kExtent, settings));

		const std::vector<IndexRange> taken = TakeViews(device);
		models->RequestLoad(fileB);
		const bool replaced = models->Apply(device, kExtent, settings);
		GiveBackViews(device, taken);
		ROJO_ASSERT(!replaced);
		models->Destroy(device);
	}
	ROJO_ASSERT(warnings.all.empty());
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// A change that fails for want of buffers, wherever it does, gives back those it made. The buffer table is
// filled but for `room` slots, which only the null backend's buffers are cheap enough for, with the validation
// tracker off.
ROJO_TEST(RojoModelsGiveBackWhatAFailedChangeMade)
{
	const TempDirectory directory;
	const auto          fileB = directory.Splats("b.splat", 50, 2);
	const auto          a     = renderer::LoadModel(directory.Splats("a.splat", 30, 1));
	ROJO_ASSERT(a.has_value());
	const SplatSettings settings{.sort = SortDevice::Cpu};        // The new renderer's Resize makes buffers too

	TestDevice test(2, false, false);
	ROJO_ASSERT(test.valid);
	Device &device = test.device;
	auto    models = SceneModels::Create(device, {*a});
	ROJO_ASSERT(models.has_value());

	BufferTable table(device);
	table.Fill();
	size_t room     = 0;
	bool   replaced = false;
	for (; !replaced && room < 100; ++room)
	{
		table.GiveBack(room);
		models->RequestLoad(fileB);
		replaced = models->Apply(device, kExtent, settings);
		GiveBackViews(device);
		if (!replaced)
		{
			ROJO_ASSERT_EQ(room, table.Fill());
		}
	}
	// Room for a scene, a renderer and the CPU sort, and no less: the failures were at every step
	ROJO_ASSERT(replaced && room > 10);
	table.GiveBack(table.Size());
	models->Destroy(device);
	return true;
}
#endif

// The scene and the renderer are replaced while frames of the old ones are on both queues.
ROJO_TEST(RojoModelsAreReplacedWithComputeFramesInFlight)
{
	const TempDirectory directory;
	const auto          fileB = directory.Splats("b.splat", 500, 2);
	const auto          a     = renderer::LoadModel(directory.Splats("a.splat", 300, 1));
	const auto          b     = renderer::LoadModel(fileB);
	ROJO_ASSERT(a.has_value() && b.has_value());

	for (SplatTechnique technique : {SplatTechnique::Hardware, SplatTechnique::TransmittanceCulling})
	{
		const SplatSettings        async{.technique = technique, .asyncCompute = true};
		const SplatSettings        synchronous{.technique = technique};
		const std::vector<uint8_t> before = DrawAlone(std::vector<SplatModel>{{a->splats.get()}}, synchronous);
		const std::vector<uint8_t> after  = DrawAlone(std::vector<SplatModel>{{a->splats.get()}, {b->splats.get()}}, synchronous);

		Warnings warnings;
		{
			Frames frames;
			ROJO_ASSERT(frames.test.valid);
			Device &device = frames.test.device;
			auto    models = SceneModels::Create(device, {*a});
			ROJO_ASSERT(models.has_value());

			std::vector<size_t> images;
			for (int frame = 0; frame < 8; ++frame)
			{
				if (frame == 4)
				{
					models->RequestLoad(fileB);
				}
				if (!models->Apply(device, kExtent, async))
				{
					ROJO_ASSERT(models->Renderer().Resize(device, kExtent, async).has_value());
				}
				images.push_back(frames.Draw(models->Renderer(), models->Scene(), async));
			}
			frames.Wait();
			ROJO_ASSERT_EQ(uint32_t(800), models->Scene().Count());
#ifndef MSPLAT_ROJO_NULL
			ROJO_ASSERT(Difference(before, after).second > 1000);
			for (size_t frame = 0; frame < images.size(); ++frame)
			{
				ROJO_ASSERT(Difference(frames.Image(images[frame]), frame < 4 ? before : after).first == 0);
			}
#endif
			models->Destroy(device);
		}
		ROJO_ASSERT(warnings.all.empty());
	}
	return true;
}
