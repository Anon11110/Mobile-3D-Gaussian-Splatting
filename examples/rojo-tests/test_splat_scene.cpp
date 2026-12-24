// Scene packing, loading and upload, and the frame chain that draws a scene.

#include "splat_renderer.h"
#include "splat_scene.h"
#include "splat_types.h"
#include "test_support.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/gtc/packing.hpp>
#include <numbers>
#include <optional>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::engine::SplatSoA;
using msplat::rojo::PackedSplats;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatFrame;
using msplat::rojo::SplatPrecompute;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;

namespace math = msplat::math;

namespace
{

constexpr uint32_t kSize     = 64;        // Of the target; 256-byte rows, the copy pitch alignment
constexpr uint32_t kRowPitch = kSize * 4;

// Opacity logits that the sigmoid turns into exactly 0, 0.5 and 1 in float.
constexpr float kInvisible = -100.0f;
constexpr float kHalf      = 0.0f;
constexpr float kOpaque    = 100.0f;

// Splats at the origin with unit scale, no rotation, grey colour and half opacity.
SplatSoA MakeSplats(uint32_t count, uint32_t shCoeffs = 0)
{
	SplatSoA splats;
	splats.Resize(count, shCoeffs);
	for (uint32_t i = 0; i < count; ++i)
	{
		splats.rotX[i]    = 1.0f;        // The file's rot_0 is the quaternion's w
		splats.opacity[i] = kHalf;
	}
	return splats;
}

void SetPosition(SplatSoA &splats, uint32_t i, math::vec3 position)
{
	splats.posX[i] = position.x;
	splats.posY[i] = position.y;
	splats.posZ[i] = position.z;
}

// Standard deviations along the splat's own axes; the file stores their logarithms.
void SetSigma(SplatSoA &splats, uint32_t i, math::vec3 sigma)
{
	splats.scaleX[i] = std::log(sigma.x);
	splats.scaleY[i] = std::log(sigma.y);
	splats.scaleZ[i] = std::log(sigma.z);
}

// A rotation by `degrees` about a unit axis, not normalised, in the file's order (w, x, y, z).
void SetRotation(SplatSoA &splats, uint32_t i, float degrees, math::vec3 axis)
{
	const float half = math::Radians(degrees) * 0.5f;
	splats.rotX[i]   = 2.0f * std::cos(half);
	splats.rotY[i]   = 2.0f * std::sin(half) * axis.x;
	splats.rotZ[i]   = 2.0f * std::sin(half) * axis.y;
	splats.rotW[i]   = 2.0f * std::sin(half) * axis.z;
}

void SetDc(SplatSoA &splats, uint32_t i, math::vec3 dc)
{
	splats.fDc0[i] = dc.x;
	splats.fDc1[i] = dc.y;
	splats.fDc2[i] = dc.z;
}

bool Near(double actual, double expected, double tolerance, const std::string &what)
{
	if (std::abs(actual - expected) <= tolerance)
	{
		return true;
	}
	std::cerr << what << ": expected " << expected << " but got " << actual << std::endl;
	return false;
}

template <class Values>
bool AllNear(const Values &actual, std::initializer_list<double> expected, double tolerance, const char *what)
{
	if (std::size(actual) != expected.size())
	{
		std::cerr << what << ": expected " << expected.size() << " values but got " << std::size(actual) << std::endl;
		return false;
	}
	size_t i = 0;
	for (double value : expected)
	{
		if (!Near(actual[i], value, tolerance, std::format("{}[{}]", what, i)))
		{
			return false;
		}
		++i;
	}
	return true;
}

bool SameWords(const std::vector<uint32_t> &actual, const std::vector<uint32_t> &expected, const char *what)
{
	if (actual.size() != expected.size())
	{
		std::cerr << what << ": expected " << expected.size() << " words but got " << actual.size() << std::endl;
		return false;
	}
	for (size_t i = 0; i < expected.size(); ++i)
	{
		if (actual[i] != expected[i])
		{
			std::cerr << std::format("{}[{}]: expected {:08x} but got {:08x}", what, i, expected[i], actual[i]) << std::endl;
			return false;
		}
	}
	return true;
}

// ---- Files ----

// A directory of its own under the system's temporary directory, removed at the end of the test.
struct TempDirectory
{
	std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("msplat-rojo-tests-{}", std::random_device{}());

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
};

// An ASCII PLY file with SH degree 3 and `count` vertices. Vertex n holds the values of vertex 0 times n + 1.
void WritePly(const std::filesystem::path &path, uint32_t count)
{
	std::vector<std::pair<std::string, float>> properties{{"x", 1.0f}, {"y", 2.0f}, {"z", 3.0f}, {"f_dc_0", 0.5f}, {"f_dc_1", 0.25f}, {"f_dc_2", 0.125f}};
	for (int i = 0; i < 45; ++i)
	{
		properties.emplace_back(std::format("f_rest_{}", i), float(i + 1));
	}
	properties.insert(properties.end(), {{"opacity", 0.75f}, {"scale_0", -1.0f}, {"scale_1", -2.0f}, {"scale_2", -3.0f}, {"rot_0", 0.5f}, {"rot_1", 0.25f}, {"rot_2", 0.125f}, {"rot_3", 0.0625f}});

	std::ofstream file(path);
	file << "ply\nformat ascii 1.0\nelement vertex " << count << "\n";
	for (const auto &[name, value] : properties)
	{
		file << "property float " << name << "\n";
	}
	file << "end_header\n";
	for (uint32_t vertex = 0; vertex < count; ++vertex)
	{
		for (const auto &[name, value] : properties)
		{
			file << value * float(vertex + 1) << " ";
		}
		file << "\n";
	}
}

// Whether loading fails with a message that names the file and contains `reason`.
bool LoadFails(const std::filesystem::path &path, const std::string &reason)
{
	const auto loaded = msplat::rojo::LoadSplats(path);
	if (loaded)
	{
		std::cerr << "loading " << path << " succeeded" << std::endl;
		return false;
	}
	const std::string &message = loaded.error().message;
	if (message.find(path.filename().string()) == std::string::npos || message.find(reason) == std::string::npos)
	{
		std::cerr << "expected a message naming " << path.filename() << " with '" << reason << "' but got: " << message << std::endl;
		return false;
	}
	return true;
}

// ---- Leaks ----

// The warnings and errors of a device that `use` runs on and that is then destroyed. With validation on,
// destroyDevice warns about every object still alive.
template <class Use>
std::vector<std::string> MessagesFrom(Use use)
{
	std::vector<std::string> messages;
	setMessageCallback(
	    [](MessageSeverity severity, std::string_view message, void *user) {
		    if (severity != MessageSeverity::Info)
		    {
			    static_cast<std::vector<std::string> *>(user)->emplace_back(message);
		    }
	    },
	    &messages);
	{
		TestDevice test;
		if (test.valid)
		{
			use(test.device);
		}
		else
		{
			messages.emplace_back("no device");
		}
	}
	setMessageCallback(nullptr, nullptr);

	for (const std::string &message : messages)
	{
		std::cerr << message << std::endl;
	}
	return messages;
}

// ---- Drawing ----

const math::vec3 kEye(0.0f, 0.0f, 6.0f);

// app::Camera as it starts: at kEye looking down -z, with a 45 degree field of view. Like the camera,
// negate projection[1][1] of the GLM matrix.
math::mat4 CameraView()
{
	return glm::lookAt(kEye, math::vec3(0.0f), math::vec3(0.0f, 1.0f, 0.0f));
}

math::mat4 CameraProjection()
{
	math::mat4 projection = glm::perspective(glm::radians(45.0f), 1.0f, 0.1f, 100.0f);
	projection[1][1] *= -1.0f;
	return projection;
}

using Image = std::vector<uint8_t>;        // RGBA8, row 0 at the top

int Red(const Image &image, uint32_t column, uint32_t row)
{
	return image[row * kRowPitch + column * 4];
}

// Draws the splats over opaque black. Returns nothing when an object could not be created.
std::optional<Image> Draw(const SplatSoA &splats, const SplatFrame &frame)
{
	TestDevice test;
	if (!test.valid)
	{
		return std::nullopt;
	}
	Device &device = test.device;

	Result<SplatScene>    scene    = SplatScene::Create(device, splats);
	Result<SplatRenderer> renderer = SplatRenderer::Create(device, splats.numSplats, Format::RGBA8Unorm);
	if (!scene || !renderer)
	{
		std::cerr << (scene ? renderer.error() : scene.error()).message << std::endl;
		return std::nullopt;
	}

	Buffer  readback = device.createBuffer({.size = kRowPitch * kSize, .memory = Memory::Readback, .label = "image"}).value();
	Texture target   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {kSize, kSize, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
	Fence   fence    = device.createFence(0, "draw").value();

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "splats");
	renderer->Prepare(device, list, scene->Inputs(list), frame);

	const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);
	const std::array attachments{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
	list.beginRenderPass({.colors = attachments, .area = {0, 0, kSize, kSize}, .label = "splats"});
	list.setViewport({.width = float(kSize), .height = float(kSize)});
	list.setScissor({0, 0, kSize, kSize});
	renderer->Draw(device, list);
	list.endRenderPass();

	const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
	list.barrier({}, {}, toCopy);
	list.copyTextureToBuffer(target, {.extent = {kSize, kSize, 1}}, readback, {.rowPitch = kRowPitch});
	SubmitAndWait(device, list, fence);

	Image image(kRowPitch * kSize);
	std::memcpy(image.data(), device.cpuPointer(readback), image.size());

	device.destroy(fence);
	device.destroy(target);
	device.destroy(readback);
	renderer->Destroy(device);
	scene->Destroy(device);
	return image;
}

}        // namespace

ROJO_TEST(SplatScenePacksSplatsWithoutSh)
{
	SplatSoA splats = MakeSplats(3);
	SetPosition(splats, 0, {1.5f, -2.0f, 3.0f});
	SetPosition(splats, 1, {4.0f, 5.0f, -6.0f});
	// One rotation by 45 degrees about each axis, so that each off-diagonal element is non-zero once
	SetSigma(splats, 0, {2.0f, 3.0f, 0.5f});
	SetRotation(splats, 0, 45.0f, {0.0f, 0.0f, 1.0f});
	SetSigma(splats, 1, {0.5f, 2.0f, 3.0f});
	SetRotation(splats, 1, 45.0f, {1.0f, 0.0f, 0.0f});
	SetSigma(splats, 2, {2.0f, 0.5f, 3.0f});
	SetRotation(splats, 2, 45.0f, {0.0f, 1.0f, 0.0f});
	// Colour is 0.5 + 0.282095 * dc, held to 0..1
	SetDc(splats, 0, {0.0f, 10.0f, -10.0f});
	SetDc(splats, 1, {1.0f, 0.0f, 0.0f});
	SetDc(splats, 2, {10.0f, 10.0f, 10.0f});
	splats.opacity[1] = kOpaque;
	splats.opacity[2] = kInvisible;

	const PackedSplats packed = msplat::rojo::PackSplats(splats, glm::translate(math::mat4(1.0f), math::vec3(1.0f, 2.0f, 3.0f)));

	ROJO_ASSERT(AllNear(packed.positions, {1.5, -2, 3, 0, 4, 5, -6, 0, 0, 0, 0, 0}, 0.0, "positions"));
	// (M11, M12, M13, 0), (M22, M23, M33, 0). Turning the axes of variances p and q by 45 degrees gives
	// both (p + q) / 2, and (p - q) / 2 between them, negated when the second axis turns towards the first.
	ROJO_ASSERT(AllNear(packed.covariances,
	                    {6.5, -2.5, 0, 0, 6.5, 0, 0.25, 0,
	                     0.25, 0, 0, 0, 6.5, -2.5, 6.5, 0,
	                     6.5, 0, 2.5, 0, 0.25, 0, 6.5, 0},
	                    1e-5, "covariances"));
	// Half floats, red and blue in the low bits. 0.5 is 3800 and 1 is 3c00. Splat 1's red, 0.5 + 0.2820948,
	// is 1601.7 / 2048: the old renderer rounds towards zero, to 3a41.
	ROJO_ASSERT(SameWords(packed.colors,
	                      {0x3c003800, 0x38000000,
	                       0x38003a41, 0x3c003800,
	                       0x3c003c00, 0x00003c00},
	                      "colors"));
	ROJO_ASSERT(packed.shRest.empty());
	ROJO_ASSERT(SameWords(packed.meshIndices, {0, 0, 0}, "meshIndices"));
	ROJO_ASSERT(AllNear(packed.modelMatrices, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1}, 0.0, "modelMatrices"));
	return true;
}

ROJO_TEST(SplatScenePacksShByCoefficient)
{
	// Standard files of degrees 1 to 3. The file holds all red coefficients, then green, then blue.
	for (const auto &[perChannel, degree] : {std::pair{3u, 1u}, std::pair{8u, 2u}, std::pair{15u, 3u}})
	{
		const uint32_t perSplat = perChannel * 3;
		// Set by hand: Resize does not take every count
		SplatSoA splats         = MakeSplats(2);
		splats.shDegree         = degree;
		splats.shCoeffsPerSplat = perSplat;
		splats.fRest.resize(2 * perSplat);
		for (uint32_t i = 0; i < perSplat; ++i)
		{
			splats.fRest[i]            = float(i + 1);
			splats.fRest[perSplat + i] = -float(i + 1);
		}

		const PackedSplats packed = msplat::rojo::PackSplats(splats, math::mat4(1.0f));

		// The GPU wants red, green and blue of each coefficient together, in 48 halves with zeros at the end
		std::vector<uint32_t> expected;
		for (float sign : {1.0f, -1.0f})
		{
			std::vector<float> halves;
			for (uint32_t k = 1; k <= perChannel; ++k)
			{
				halves.insert(halves.end(), {sign * float(k), sign * float(k + perChannel), sign * float(k + 2 * perChannel)});
			}
			halves.resize(48, 0.0f);
			for (size_t word = 0; word < 24; ++word)
			{
				expected.push_back(glm::packHalf2x16({halves[word * 2], halves[word * 2 + 1]}));
			}
		}
		if (!SameWords(packed.shRest, expected, "shRest"))
		{
			std::cerr << perSplat << " coefficients per splat" << std::endl;
			return false;
		}
	}
	return true;
}

ROJO_TEST(SplatScenePacksHalfsAsTheOldRendererDoes)
{
	SplatSoA splats  = MakeSplats(1, 45);
	splats.fRest[0]  = 1.0f + 0.75f / 1024.0f;        // Between two halves: rounds towards zero
	splats.fRest[15] = 1e6f;                          // Above the range: the largest half
	splats.fRest[30] = -std::ldexp(1.0f, -15);        // Below the normal range: scene.cpp gives a signed zero

	const PackedSplats packed = msplat::rojo::PackSplats(splats, math::mat4(1.0f));
	ROJO_ASSERT(packed.shRest.size() == 24);
	ROJO_ASSERT_EQ(uint32_t(0x7bff3c00), packed.shRest[0]);
	ROJO_ASSERT_EQ(uint32_t(0x00008000), packed.shRest[1]);
	return true;
}

ROJO_TEST(SplatSceneConvertsAxes)
{
	SplatSoA splats = MakeSplats(2);
	for (uint32_t i = 0; i < 2; ++i)
	{
		SetPosition(splats, i, {1.0f, 2.0f, 3.0f});
		splats.rotX[i] = 4.0f;
		splats.rotY[i] = 5.0f;
		splats.rotZ[i] = 6.0f;
		splats.rotW[i] = 7.0f;
	}

	msplat::rojo::ConvertAxes(splats);

	for (uint32_t i = 0; i < 2; ++i)
	{
		const std::array values{splats.posX[i], splats.posY[i], splats.posZ[i], splats.rotX[i], splats.rotY[i], splats.rotZ[i], splats.rotW[i]};
		ROJO_ASSERT(AllNear(values, {1, 2, -3, 4, -5, -6, 7}, 0.0, "converted"));
	}
	return true;
}

ROJO_TEST(SplatSceneLoadsPlyFile)
{
	const TempDirectory directory;
	WritePly(directory.path / "two.ply", 2);

	const auto loaded = msplat::rojo::LoadSplats(directory.path / "two.ply");
	if (!loaded)
	{
		std::cerr << loaded.error().message << std::endl;
		return false;
	}
	const SplatSoA &splats = **loaded;
	ROJO_ASSERT_EQ(uint32_t(2), splats.numSplats);
	ROJO_ASSERT_EQ(uint32_t(3), splats.shDegree);
	for (uint32_t i = 0; i < 2; ++i)
	{
		const float      n = float(i + 1);
		const std::array values{splats.posX[i], splats.posY[i], splats.posZ[i], splats.rotX[i], splats.rotY[i], splats.rotZ[i], splats.rotW[i],
		                        splats.scaleX[i], splats.opacity[i], splats.fDc2[i], splats.fRest[45 * i], splats.fRest[45 * i + 44]};
		ROJO_ASSERT(AllNear(values, {n, 2 * n, -3 * n, 0.5 * n, -0.25 * n, -0.125 * n, 0.0625 * n, -n, 0.75 * n, 0.125 * n, n, 45 * n}, 0.0, "loaded"));
	}
	return true;
}

ROJO_TEST(SplatSceneReportsFilesItCannotLoad)
{
	const TempDirectory directory;
	std::ofstream(directory.path / "empty.ply").close();
	std::ofstream(directory.path / "text.ply") << "not a splat file\n";
	std::ofstream(directory.path / "scene.obj") << "v 0 0 0\n";
	WritePly(directory.path / "none.ply", 0);
	std::filesystem::create_directory(directory.path / "folder.ply");

	ROJO_ASSERT(LoadFails(directory.path / "missing.ply", "Failed to open PLY file"));
	ROJO_ASSERT(LoadFails(directory.path / "empty.ply", "Failed to open PLY file"));
	ROJO_ASSERT(LoadFails(directory.path / "folder.ply", "Failed to open PLY file"));
	ROJO_ASSERT(LoadFails(directory.path / "text.ply", "Failed to open PLY file"));
	ROJO_ASSERT(LoadFails(directory.path / "scene.obj", "Unsupported file format"));
	ROJO_ASSERT(LoadFails(directory.path / "none.ply", "no vertices"));
	return true;
}

ROJO_TEST(SplatSceneRejectsWhatItCannotHold)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);

	const Result<SplatScene> empty = SplatScene::Create(test.device, SplatSoA{});
	ROJO_ASSERT(!empty);
	ROJO_ASSERT(empty.error().message.find("no splats") != std::string::npos);

	// Only the counts are set: the scene must be refused before its arrays are read
	const uint32_t limit = SplatPrecompute::MaxSplats(test.device, 3);
	SplatSoA       large;
	large.numSplats        = limit + 1;
	large.shDegree         = 3;
	large.shCoeffsPerSplat = 45;

	const Result<SplatScene> refused = SplatScene::Create(test.device, large);
	ROJO_ASSERT(!refused);
	ROJO_ASSERT(refused.error().category == ErrorCategory::Unsupported);
	ROJO_ASSERT(refused.error().message.find(std::to_string(limit)) != std::string::npos);
	return true;
}

ROJO_TEST(SplatSceneLeavesNothingBehind)
{
	bool       created  = false;
	const auto messages = MessagesFrom([&](Device &device) {
		// With SH, so that all six buffers exist
		Result<SplatScene> scene = SplatScene::Create(device, MakeSplats(1, 45));
		created                  = scene.has_value();
		if (scene)
		{
			scene->Destroy(device);
		}
	});
	ROJO_ASSERT(messages.empty());
	ROJO_ASSERT(created);
	return true;
}

ROJO_TEST(SplatRendererLeavesNothingBehind)
{
	bool       created  = false;
	const auto messages = MessagesFrom([&](Device &device) {
		Result<SplatRenderer> renderer = SplatRenderer::Create(device, 1, Format::RGBA8Unorm);
		created                        = renderer.has_value();
		if (renderer)
		{
			renderer->Destroy(device);
		}
	});
	ROJO_ASSERT(messages.empty());
	ROJO_ASSERT(created);
	return true;
}

// Two splats of SH degree 3 in a mesh with a model matrix, through the scene's buffers, precompute and
// sort. Positions, covariances, colours, SH and the model matrix show in the records. The mesh indices do
// not: they are all 0, which a null address also reads as on Metal. So the addresses are checked too.
ROJO_TEST(SplatSceneUploadsEveryInput)
{
	SplatSoA splats = MakeSplats(2, 45);
	SetPosition(splats, 0, {0.25f, 0.5f, 0.0f});         // World (1.5, 0.5, 0): 6 in front of the camera
	SetPosition(splats, 1, {-1.0f, 1.0f, -1.0f});        // World (-1, 1.5, -2): 8 in front
	SetSigma(splats, 0, {0.1f, 0.2f, 0.05f});
	SetSigma(splats, 1, {0.2f, 0.1f, 0.05f});
	SetDc(splats, 0, {1.0f, 0.0f, -1.0f});
	SetDc(splats, 1, {-0.5f, 0.5f, 1.0f});
	splats.opacity[1]     = kOpaque;
	splats.fRest[1]       = 0.5f;        // Splat 0: red 1, green 11, blue 14
	splats.fRest[15 + 11] = 0.5f;
	splats.fRest[30 + 14] = 4.0f;
	splats.fRest[45]      = 0.5f;        // Splat 1: red 0, green 4, blue 13
	splats.fRest[60 + 4]  = 0.5f;
	splats.fRest[75 + 13] = 0.5f;

	const math::mat4 model  = glm::translate(math::mat4(1.0f), math::vec3(1.0f, -0.5f, 0.0f)) * glm::scale(math::mat4(1.0f), math::vec3(2.0f));
	constexpr float  kWidth = 640.0f;
	const SplatFrame frame  = msplat::rojo::MakeSplatFrame(CameraView(), CameraProjection(), kEye, {640, 640});

	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device &device = test.device;

	Result<SplatScene>    scene    = SplatScene::Create(device, splats, model);
	Result<SplatRenderer> renderer = SplatRenderer::Create(device, 2, Format::RGBA8Unorm);
	ROJO_ASSERT(scene.has_value() && renderer.has_value());
	ROJO_ASSERT_EQ(uint32_t(2), scene->Count());
	ROJO_ASSERT_EQ(uint32_t(3), scene->ShDegree());
	uint32_t                 count = 0;
	std::vector<uint32_t>    order;
	std::vector<RasterSplat> records;
	{
		Transfer transfer(device);
		Fence    fence = device.createFence(0, "upload").value();

		device.beginFrame();
		CommandList                     list   = device.acquireCommandList(QueueType::Graphics, "upload");
		const msplat::rojo::SplatInputs inputs = scene->Inputs(list);
		for (Addr address : {inputs.positions, inputs.covariances, inputs.colors, inputs.shRest, inputs.meshIndices, inputs.modelMatrices})
		{
			ROJO_ASSERT(address.lo != 0 || address.hi != 0);
		}
		renderer->Prepare(device, list, inputs, frame);
		list.barrier(std::array{kComputeToCopy});
		const Buffer countBack   = transfer.Readback(list, renderer->VisibleCount(), sizeof(uint32_t));
		const Buffer orderBack   = transfer.Readback(list, renderer->SortedValues(), 2 * sizeof(uint32_t));
		const Buffer recordsBack = transfer.Readback(list, renderer->RasterSplats(), 2 * sizeof(RasterSplat));
		SubmitAndWait(device, list, fence);

		count   = transfer.Read<uint32_t>(countBack, 1)[0];
		order   = transfer.Read<uint32_t>(orderBack, 2);
		records = transfer.Read<RasterSplat>(recordsBack, 2);
		device.destroy(fence);
	}
	renderer->Destroy(device);
	scene->Destroy(device);

#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(uint32_t(2), count);
	ROJO_ASSERT(order[0] < 2 && order[1] < 2 && order[0] != order[1]);

	// 1 / tan(22.5 degrees), and the spherical harmonics' constants as textbooks give them
	const double cot = 1.0 + std::numbers::sqrt2;
	const auto   k   = [](double numerator, double denominator) { return std::sqrt(numerator / (denominator * std::numbers::pi)); };
	const double c0  = 0.5 * std::sqrt(1.0 / std::numbers::pi);

	struct Expected
	{
		double                x, y, depth;                   // In view space
		double                sigmaX, sigmaY, sigmaZ;        // In the world: the model matrix doubles them
		double                opacity;
		std::array<double, 3> dc;
	};
	const Expected a{1.5, 0.5, 6.0, 0.2, 0.4, 0.1, 0.5, {1.0, 0.0, -1.0}};
	const Expected b{-1.0, 1.5, 8.0, 0.4, 0.2, 0.1, 1.0, {-0.5, 0.5, 1.0}};

	// The farther splat, b, draws first
	for (size_t i = 0; i < 2; ++i)
	{
		const Expected    &splat  = i == 0 ? b : a;
		const RasterSplat &record = records[order[i]];
		const std::string  name   = i == 0 ? "splat b" : "splat a";

		ROJO_ASSERT(Near(record.centerClip[0], cot * splat.x, 1e-4, name + " clip x"));
		ROJO_ASSERT(Near(record.centerClip[1], -cot * splat.y, 1e-4, name + " clip y"));
		ROJO_ASSERT(Near(record.centerClip[3], splat.depth, 1e-4, name + " clip w"));

		// Screen covariance in pixels. Off the axis, the depth extent shows through x / depth and y / depth,
		// and the y flip makes the covariance of the two negative.
		const double focal = cot * kWidth * 0.5 / splat.depth;
		const double tx    = splat.x / splat.depth;
		const double ty    = splat.y / splat.depth;
		const double varX  = focal * focal * (splat.sigmaX * splat.sigmaX + tx * tx * splat.sigmaZ * splat.sigmaZ);
		const double varY  = focal * focal * (splat.sigmaY * splat.sigmaY + ty * ty * splat.sigmaZ * splat.sigmaZ);
		const double covXY = -focal * focal * tx * ty * splat.sigmaZ * splat.sigmaZ;

		// 0.3 of filter blur; the ellipse's radii are sqrt(8) sigma along the covariance's eigenvectors
		const double mid    = 0.5 * (varX + varY) + 0.3;
		const double spread = std::hypot(0.5 * (varX - varY), covXY);
		const double major  = std::sqrt(8.0 * (mid + spread)) * 2.0 / kWidth;
		const double minor  = std::sqrt(8.0 * (mid - spread)) * 2.0 / kWidth;
		const double angle  = 0.5 * std::atan2(2.0 * covXY, varX - varY);
		// The first axis is the longer one and the second is a quarter turn from it
		const std::array<double, 4> basis{major * std::cos(angle), major * std::sin(angle), -minor * std::sin(angle), minor * std::cos(angle)};
		const std::array            actualBasis{record.ndcBasis1[0], record.ndcBasis1[1], record.ndcBasis2[0], record.ndcBasis2[1]};
		for (int axis = 0; axis < 4; ++axis)
		{
			ROJO_ASSERT(Near(actualBasis[axis], basis[axis], 1e-4, std::format("{} basis {}", name, axis)));
		}

		// Unit direction from the splat to the camera, which is `depth` away along z
		const double length = std::sqrt(splat.x * splat.x + splat.y * splat.y + splat.depth * splat.depth);
		const double x = -splat.x / length, y = -splat.y / length, z = splat.depth / length;

		std::array<double, 3> color{};
		for (int channel = 0; channel < 3; ++channel)
		{
			color[channel] = 0.5 + c0 * splat.dc[channel];
		}
		if (i == 1)
		{
			color[0] += 0.5 * k(3, 4) * z;
			color[1] += 0.5 * k(7, 16) * z * (2 * z * z - 3 * x * x - 3 * y * y);
			color[2] += 4.0 * -k(35, 32) * x * (x * x - 3 * y * y);
		}
		else
		{
			color[0] += 0.5 * -k(3, 4) * y;
			color[1] += 0.5 * -k(15, 4) * y * z;
			color[2] += 0.5 * k(105, 16) * z * (x * x - y * y);
		}
		const double alpha = splat.opacity * std::sqrt((varX * varY - covXY * covXY) / ((varX + 0.3) * (varY + 0.3) - covXY * covXY));
		// The colour is stored in half floats, good to about 1e-3
		for (int channel = 0; channel < 3; ++channel)
		{
			ROJO_ASSERT(Near(record.color[channel], color[channel], 1e-3, std::format("{} colour {}", name, channel)));
		}
		ROJO_ASSERT(Near(record.color[3], alpha, 1e-3, name + " alpha"));
	}
#endif
	return true;
}

ROJO_TEST(SplatFrameHoldsTheRenderersSettings)
{
	const math::vec3 eye(1.0f, 2.0f, 8.0f);
	const math::mat4 view       = glm::lookAt(eye, math::vec3(0.0f), math::vec3(0.0f, 1.0f, 0.0f));
	math::mat4       projection = glm::perspective(glm::radians(60.0f), 16.0f / 9.0f, 0.1f, 100.0f);
	projection[1][1] *= -1.0f;

	const SplatFrame frame = msplat::rojo::MakeSplatFrame(view, projection, eye, {1280, 720});

	ROJO_ASSERT(std::memcmp(frame.view, &view[0][0], sizeof(frame.view)) == 0);
	ROJO_ASSERT(std::memcmp(frame.projection, &projection[0][0], sizeof(frame.projection)) == 0);
	ROJO_ASSERT(AllNear(frame.cameraPos, {1, 2, 8, 1}, 0.0, "cameraPos"));
	ROJO_ASSERT(AllNear(frame.viewport, {1280, 720}, 0.0, "viewport"));
	// Square pixels: both focal lengths are 360 / tan(30 degrees), and y keeps the projection's sign
	ROJO_ASSERT(AllNear(frame.focal, {360.0 * std::numbers::sqrt3, -360.0 * std::numbers::sqrt3}, 1e-3, "focal"));
	ROJO_ASSERT(AllNear(frame.basisViewport, {1.0 / 1280, 1.0 / 720}, 1e-9, "basisViewport"));
	ROJO_ASSERT(AllNear(frame.screenRotation, {1, 0, 0, 1}, 0.0, "screenRotation"));
	ROJO_ASSERT(frame.splatScale == 1.0f);
	ROJO_ASSERT(frame.alphaCullThreshold == 1.0f / 255.0f);
	ROJO_ASSERT(frame.maxSplatRadius == 2048.0f);
	ROJO_ASSERT(frame.inverseFocalAdj == 1.0f);
	ROJO_ASSERT_EQ(uint32_t(1), frame.enableSplatFilter);
	ROJO_ASSERT_EQ(uint32_t(0), frame.sortAscending);
	return true;
}

// The camera's projection has a negative [1][1], and clip space is +y up, so world +y is down in the image.
ROJO_TEST(SplatRendererPutsWorldUpAtTheBottomWithTheCameraProjection)
{
	SplatSoA splats = MakeSplats(1);
	SetPosition(splats, 0, {0.0f, 1.5f, 0.0f});
	SetSigma(splats, 0, {0.1f, 0.1f, 0.1f});
	SetDc(splats, 0, {10.0f, 10.0f, 10.0f});
	splats.opacity[0] = kOpaque;

	const std::optional<Image> image = Draw(splats, msplat::rojo::MakeSplatFrame(CameraView(), CameraProjection(), kEye, {kSize, kSize}));
	ROJO_ASSERT(image.has_value());
#ifndef MSPLAT_ROJO_NULL
	// NDC y = -(1 + sqrt 2) * 1.5 / 6 = -0.604, which is row (1 + 0.604) / 2 * 64 = 51.3; x = 0 is column 32.
	// The splat's sigma is 1.3 pixels.
	ROJO_ASSERT(Red(*image, 32, 51) > 150);
	ROJO_ASSERT_EQ(0, Red(*image, 32, 12));        // The mirrored row
#endif
	return true;
}

ROJO_TEST(SplatRendererMirrorsWithTheProjectionsSign)
{
	// Long, thin, turned 30 degrees from +x towards +y, and off the camera's axis
	SplatSoA splats = MakeSplats(1);
	SetPosition(splats, 0, {1.2f, 0.8f, 0.0f});
	SetSigma(splats, 0, {0.4f, 0.06f, 0.06f});
	SetRotation(splats, 0, 30.0f, {0.0f, 0.0f, 1.0f});
	SetDc(splats, 0, {10.0f, 10.0f, 10.0f});
	splats.opacity[0] = kOpaque;

	math::mat4 upward = CameraProjection();
	upward[1][1] *= -1.0f;        // World +y at the top
	const std::optional<Image> down = Draw(splats, msplat::rojo::MakeSplatFrame(CameraView(), CameraProjection(), kEye, {kSize, kSize}));
	const std::optional<Image> up   = Draw(splats, msplat::rojo::MakeSplatFrame(CameraView(), upward, kEye, {kSize, kSize}));
	ROJO_ASSERT(down.has_value() && up.has_value());
#ifndef MSPLAT_ROJO_NULL
	// With world +y down, the centre is at column 47.5, row 42.3, and the long axis runs down and to the
	// right: one sigma along it, 5 pixels, is (4.5, 2.6) from the centre. Above the centre by as much,
	// there is nothing.
	ROJO_ASSERT(Red(*down, 51, 45) > 60);
	ROJO_ASSERT(Red(*down, 51, 39) < 5);
	// The two ellipses are exact mirror images, but the second axis is a quarter turn from the first in the
	// same sense in both, so the mirrored quad takes its corners in another order. Its strip splits along the
	// other diagonal, and interpolation rounds differently. At the rim of the ellipse that decides whether a
	// pixel is discarded, so one may be drawn in one image and not in the other. It is at most 255 * e^-4 = 4.7 there.
	for (uint32_t row = 0; row < kSize; ++row)
	{
		for (uint32_t column = 0; column < kSize; ++column)
		{
			if (std::abs(Red(*down, column, row) - Red(*up, column, kSize - 1 - row)) > 5)
			{
				std::cerr << "pixel (" << column << ", " << row << "): " << Red(*down, column, row) << " but its mirror image has " << Red(*up, column, kSize - 1 - row) << std::endl;
				return false;
			}
		}
	}
#endif
	return true;
}
