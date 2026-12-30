// The parts of rojo-renderer that need no window: command line, cameras, input, captures, PPM files and backend names.

#include "backend_name.h"
#include "capture.h"
#include "frame.h"
#include "options.h"
#include "orbit.h"
#include "ppm.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "view.h"
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#	include <csignal>
#	include <sys/resource.h>
#endif

using namespace msplat::rojo::renderer;
using rojoRHI::Format;
namespace math = msplat::math;

namespace
{

std::expected<Options, std::string> Parse(std::vector<const char *> arguments)
{
	return ParseOptions(arguments);
}

// Whether the arguments are refused with a message that names the option they start with.
bool Refused(std::vector<const char *> arguments)
{
	const std::expected<Options, std::string> parsed = ParseOptions(arguments);
	std::string                               line;
	for (const char *argument : arguments)
	{
		line += std::format(" '{}'", argument);
	}
	if (parsed)
	{
		std::cerr << "accepted:" << line << std::endl;
		return false;
	}
	if (parsed.error().find(arguments[0]) == std::string::npos)
	{
		std::cerr << "the message for" << line << " does not name " << arguments[0] << ": " << parsed.error() << std::endl;
		return false;
	}
	return true;
}

bool IsNear(const math::vec3 &actual, const math::vec3 &expected)
{
	if (std::abs(actual.x - expected.x) > 1e-5f || std::abs(actual.y - expected.y) > 1e-5f || std::abs(actual.z - expected.z) > 1e-5f)
	{
		std::cerr << std::format("expected ({}, {}, {}) but got ({}, {}, {})", expected.x, expected.y, expected.z, actual.x, actual.y, actual.z) << std::endl;
		return false;
	}
	return true;
}

struct PpmDirectory
{
	std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("msplat-rojo-ppm-{}", std::random_device{}());

	PpmDirectory()
	{
		std::filesystem::create_directory(path);
	}
	PpmDirectory(const PpmDirectory &)            = delete;
	PpmDirectory &operator=(const PpmDirectory &) = delete;
	~PpmDirectory()
	{
		std::error_code ignored;
		std::filesystem::remove_all(path, ignored);
	}
};

std::string ReadFile(const std::filesystem::path &path)
{
	std::ifstream file(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::vector<std::byte> Bytes(std::initializer_list<int> values)
{
	std::vector<std::byte> bytes;
	for (int value : values)
	{
		bytes.push_back(std::byte(value));
	}
	return bytes;
}

}        // namespace

ROJO_TEST(RojoRendererOptionsDefaults)
{
	const auto options = Parse({});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(options->scenes == std::vector<std::filesystem::path>{"assets/splats/flowers_1/flowers_1.ply"});
	ROJO_ASSERT(IsNear(options->cameraPosition, {0.0f, 0.0f, 3.0f}));
	ROJO_ASSERT(IsNear(options->cameraTarget, {0.0f, 0.0f, 0.0f}));
	ROJO_ASSERT_EQ(uint32_t(1280), options->size.width);
	ROJO_ASSERT_EQ(uint32_t(720), options->size.height);
	ROJO_ASSERT_EQ(uint32_t(0), options->frames);
	ROJO_ASSERT(!options->orbit);
	ROJO_ASSERT(!options->ui);
	ROJO_ASSERT(!options->noUi);
	ROJO_ASSERT(options->capture.empty());
	ROJO_ASSERT(options->splats.technique == msplat::rojo::SplatTechnique::Hardware);
	ROJO_ASSERT_EQ(uint32_t(4), options->splats.transmittance.chunkCount);
	ROJO_ASSERT(options->splats.transmittance.saturationThreshold == 0.01f);
	ROJO_ASSERT(options->splats.sort == msplat::rojo::SortDevice::Gpu);
	ROJO_ASSERT(options->splats.sortMethod == msplat::rojo::RadixSorter::SortMethod::Prescan);
	ROJO_ASSERT(options->splats.sortVariant == msplat::rojo::RadixSorter::ShaderVariant::Portable);
	ROJO_ASSERT(!options->splats.waitForSort);
	return true;
}

// Each --scene adds a model, in order, and the first replaces the default. Whether a file exists shows when it
// is loaded.
ROJO_TEST(RojoRendererOptionsReadsEveryScene)
{
	const auto options = Parse({"--scene", "b.ply", "--scene", "no such file.ply", "--orbit", "--scene", "b.ply"});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(options->scenes == (std::vector<std::filesystem::path>{"b.ply", "no such file.ply", "b.ply"}));
	ROJO_ASSERT(Refused({"--scene"}));
	ROJO_ASSERT(kUsage.find("repeated") != std::string_view::npos);
	return true;
}

ROJO_TEST(RojoRendererOptionsReadsTheSort)
{
	using msplat::rojo::RadixSorter;
	using msplat::rojo::SortDevice;
	const auto cpu = Parse({"--sort", "cpu", "--sort-method", "integrated", "--sort-variant", "subgroup"});
	ROJO_ASSERT(cpu.has_value());
	ROJO_ASSERT(cpu->splats.sort == SortDevice::Cpu);
	ROJO_ASSERT(cpu->splats.sortMethod == RadixSorter::SortMethod::IntegratedScan);
	ROJO_ASSERT(cpu->splats.sortVariant == RadixSorter::ShaderVariant::SubgroupOptimized);

	// The later of two wins
	const auto gpu = Parse({"--sort", "cpu", "--sort", "gpu", "--sort-method", "integrated", "--sort-method", "prescan", "--sort-variant", "subgroup", "--sort-variant", "portable"});
	ROJO_ASSERT(gpu.has_value());
	ROJO_ASSERT(gpu->splats.sort == SortDevice::Gpu);
	ROJO_ASSERT(gpu->splats.sortMethod == RadixSorter::SortMethod::Prescan);
	ROJO_ASSERT(gpu->splats.sortVariant == RadixSorter::ShaderVariant::Portable);

	for (const char *sort : {"", "CPU", "both", "gpu "})
	{
		ROJO_ASSERT(Refused({"--sort", sort}));
	}
	for (const char *method : {"", "Prescan", "scan", "integrated-scan"})
	{
		ROJO_ASSERT(Refused({"--sort-method", method}));
	}
	for (const char *variant : {"", "Portable", "waves", "subgroupoptimized"})
	{
		ROJO_ASSERT(Refused({"--sort-variant", variant}));
	}
	for (const char *name : {"--sort", "--sort-method", "--sort-variant"})
	{
		ROJO_ASSERT(Refused({name}));
		ROJO_ASSERT(kUsage.find(name) != std::string_view::npos);
	}
	return true;
}

ROJO_TEST(RojoRendererOptionsReadsEveryOption)
{
	const auto options = Parse({"--scene", "a b.splat", "--camera", "1.5,-0.5,2.5,1e-1,0,-3", "--size", "641x359", "--frames", "40", "--orbit", "--capture", "out.ppm", "--ui"});
	if (!options)
	{
		std::cerr << options.error() << std::endl;
		return false;
	}
	ROJO_ASSERT(options->scenes == std::vector<std::filesystem::path>{"a b.splat"});
	ROJO_ASSERT(IsNear(options->cameraPosition, {1.5f, -0.5f, 2.5f}));
	ROJO_ASSERT(IsNear(options->cameraTarget, {0.1f, 0.0f, -3.0f}));
	ROJO_ASSERT_EQ(uint32_t(641), options->size.width);
	ROJO_ASSERT_EQ(uint32_t(359), options->size.height);
	ROJO_ASSERT_EQ(uint32_t(40), options->frames);
	ROJO_ASSERT(options->orbit);
	ROJO_ASSERT(options->capture == std::filesystem::path("out.ppm"));
	ROJO_ASSERT(options->ui);
	ROJO_ASSERT(!options->noUi);
	const auto window = Parse({"--no-ui"});
	ROJO_ASSERT(window.has_value() && window->noUi && !window->ui);
	return true;
}

ROJO_TEST(RojoRendererOptionsReadsTheTechnique)
{
	using msplat::rojo::SplatTechnique;
	for (const auto &[name, technique] : {std::pair{"hardware", SplatTechnique::Hardware}, std::pair{"transmittance", SplatTechnique::TransmittanceCulling},
	                                      std::pair{"compute", SplatTechnique::ComputeRaster}})
	{
		const auto options = Parse({"--technique", name});
		ROJO_ASSERT(options.has_value() && options->splats.technique == technique);
	}
	for (const char *technique : {"", "Compute", "culling", "transmittance-culling"})
	{
		ROJO_ASSERT(Refused({"--technique", technique}));
	}
	ROJO_ASSERT(Refused({"--technique"}));
	ROJO_ASSERT(Refused({"--transmittance-culling"}));
	return true;
}

ROJO_TEST(RojoRendererOptionsReadsTransmittanceCulling)
{
	const auto options = Parse({"--technique", "transmittance", "--chunks", "7", "--saturation-threshold", "0.25"});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(options->splats.technique == msplat::rojo::SplatTechnique::TransmittanceCulling);
	ROJO_ASSERT_EQ(uint32_t(7), options->splats.transmittance.chunkCount);
	ROJO_ASSERT(options->splats.transmittance.saturationThreshold == 0.25f);

	// The settings alone are what the panel starts with when culling is chosen
	const auto settings = Parse({"--chunks", "1", "--saturation-threshold", "1.001"});
	ROJO_ASSERT(settings.has_value() && settings->splats.technique == msplat::rojo::SplatTechnique::Hardware);
	ROJO_ASSERT_EQ(uint32_t(1), settings->splats.transmittance.chunkCount);
	ROJO_ASSERT(settings->splats.transmittance.saturationThreshold == 1.001f);
	ROJO_ASSERT(Parse({"--chunks", "8", "--saturation-threshold", "0.001"}).has_value());

	// The ranges of the panel's sliders
	for (const char *chunks : {"", "0", "9", "-1", "2.5", "four"})
	{
		ROJO_ASSERT(Refused({"--chunks", chunks}));
	}
	for (const char *threshold : {"", "0", "0.0009", "1.002", "-0.5", "nan", "half"})
	{
		ROJO_ASSERT(Refused({"--saturation-threshold", threshold}));
	}
	return true;
}

ROJO_TEST(RojoRendererOptionsReadsHelp)
{
	const auto options = Parse({"--help"});
	ROJO_ASSERT(options.has_value() && options->help);
	ROJO_ASSERT(!Parse({})->help);
	ROJO_ASSERT(kUsage.find("--help") != std::string_view::npos);
	return true;
}

// A printed position, such as the last one of an orbit, is read back to the same floats.
ROJO_TEST(RojoRendererOptionsReadsFloatsExactly)
{
	const math::vec3  position(1.0f / 3.0f, -0.1f, 2.9999998f);
	const std::string camera  = std::format("{},{},{},0,0,0", position.x, position.y, position.z);
	const auto        options = Parse({"--camera", camera.c_str()});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(options->cameraPosition.x == position.x && options->cameraPosition.y == position.y && options->cameraPosition.z == position.z);
	return true;
}

ROJO_TEST(RojoRendererOptionsRefusesBadInput)
{
	ROJO_ASSERT(Refused({"--colour"}));
	ROJO_ASSERT(Refused({"scene.ply"}));

	// Missing values
	ROJO_ASSERT(Refused({"--scene"}));
	ROJO_ASSERT(Refused({"--camera"}));
	ROJO_ASSERT(Refused({"--size"}));
	ROJO_ASSERT(Refused({"--frames"}));
	ROJO_ASSERT(Refused({"--capture"}));
	ROJO_ASSERT(Refused({"--capture", "--orbit"}));
	ROJO_ASSERT(Refused({"--scene", ""}));

	// A window shows the panel unless told not to, so --ui is for captures, and the two contradict each other
	ROJO_ASSERT(Refused({"--ui"}));
	ROJO_ASSERT(Refused({"--ui", "--no-ui", "--capture", "out.ppm"}));

	for (const char *camera : {"", "0,0,3", "0,0,3,0,0", "0,0,3,0,0,0,0", "0,0,3,0,0,", "0,0,3,0,0,x", "0,0,3,0,0,0x", "0,0,3,0,0,0 ",
	                           "0;0;3;0;0;0", "nan,0,3,0,0,0", "inf,0,3,0,0,0", "1e99,0,3,0,0,0",
	                           "1,2,3,1,2,3"})        // The camera is at its target
	{
		ROJO_ASSERT(Refused({"--camera", camera}));
	}
	for (const char *size : {"", "1280", "1280x", "x720", "0x720", "1280x0", "-1x720", "+1280x720", "1280x720x3", "1280X720", "12.5x720", " 1280x720",
	                         "99999999999x720", "16385x720"})
	{
		ROJO_ASSERT(Refused({"--size", size}));
	}
	for (const char *frames : {"", "0", "-1", "+1", "ten", "1.5", "3 ", "4294967296"})
	{
		ROJO_ASSERT(Refused({"--frames", frames}));
	}
	return true;
}

ROJO_TEST(RojoRendererOrbitTurnsAboutTheVerticalThroughTheTarget)
{
	const math::vec3 start(1.0f, 2.0f, 8.0f);
	const math::vec3 target(1.0f, 0.0f, 5.0f);        // The camera is 3 in front and 2 above
	ROJO_ASSERT(IsNear(OrbitPosition(start, target, 0), start));
	// One degree per frame
	ROJO_ASSERT(IsNear(OrbitPosition(start, target, 30), {1.0f + 1.5f, 2.0f, 5.0f + 1.5f * std::sqrt(3.0f)}));
	ROJO_ASSERT(IsNear(OrbitPosition(start, target, 90), {4.0f, 2.0f, 5.0f}));
	ROJO_ASSERT(IsNear(OrbitPosition(start, target, 180), {1.0f, 2.0f, 2.0f}));
	ROJO_ASSERT(IsNear(OrbitPosition(start, target, 270), {-2.0f, 2.0f, 5.0f}));
	return true;
}

// The angle comes from the frame number, so it must not drift however long the run is.
ROJO_TEST(RojoRendererOrbitRepeatsAfterAFullTurn)
{
	const math::vec3 start(1.5f, 0.5f, 2.5f);
	const math::vec3 target(0.0f);
	const math::vec3 expected = OrbitPosition(start, target, 17);
	const math::vec3 later    = OrbitPosition(start, target, 17 + 360 * 100000);
	ROJO_ASSERT(later.x == expected.x && later.y == expected.y && later.z == expected.z);
	ROJO_ASSERT(expected.x != start.x);
	return true;
}

ROJO_TEST(RojoRendererTimeStepIsCappedAfterAStall)
{
	ROJO_ASSERT(std::abs(TimeStep(10.016, 10.0) - 0.016f) < 1e-6f);
	ROJO_ASSERT_EQ(0.1f, TimeStep(10.5, 10.0));
	ROJO_ASSERT_EQ(0.1f, TimeStep(70.0, 10.0));
	return true;
}

// Whether `projection` is the renderer's for a target of this aspect: a vertical field of view of 45
// degrees, y negated, and the near and far planes at 0.1 and 1000.
bool IsRendererProjection(const math::mat4 &projection, float aspect)
{
	const float      focal     = 2.41421356f;        // 1 / tan(22.5 degrees)
	const math::vec4 nearPoint = projection * math::vec4(0.0f, 0.0f, -0.1f, 1.0f);
	const math::vec4 farPoint  = projection * math::vec4(0.0f, 0.0f, -1000.0f, 1.0f);
	if (std::abs(projection[0][0] - focal / aspect) > 1e-5f || std::abs(projection[1][1] + focal) > 1e-5f ||
	    std::abs(nearPoint.z / nearPoint.w + 1.0f) > 1e-4f || std::abs(farPoint.z / farPoint.w - 1.0f) > 1e-4f)
	{
		std::cerr << std::format("aspect {}: scale {} by {}, depth {} at the near plane and {} at the far one", aspect, projection[0][0], projection[1][1], nearPoint.z / nearPoint.w, farPoint.z / farPoint.w) << std::endl;
		return false;
	}
	return true;
}

bool LooksAt(const msplat::app::Camera &camera, const math::vec3 &position, const math::vec3 &target)
{
	return IsNear(camera.GetPosition(), position) && IsNear(camera.GetFront(), math::Normalize(target - position));
}

ROJO_TEST(RojoRendererCameraProjectsForItsTarget)
{
	Options options;
	options.size               = {1200, 400};
	msplat::app::Camera camera = MakeCamera(options);
	ROJO_ASSERT(IsRendererProjection(camera.GetProjectionMatrix(), 3.0f));
	SetAspect(camera, {400, 800});
	ROJO_ASSERT(IsRendererProjection(camera.GetProjectionMatrix(), 0.5f));
	return true;
}

ROJO_TEST(RojoRendererCameraLooksAtItsTarget)
{
	Options options;
	options.cameraPosition     = {1.0f, 2.0f, 3.0f};
	options.cameraTarget       = {-2.0f, 0.0f, -1.0f};
	msplat::app::Camera camera = MakeCamera(options);
	ROJO_ASSERT(LooksAt(camera, options.cameraPosition, options.cameraTarget));

	// A quarter turn takes the offset (3, 2, 4) from the target to (4, 2, -3)
	PlaceOrbitCamera(camera, options, 90);
	ROJO_ASSERT(LooksAt(camera, {2.0f, 2.0f, -4.0f}, options.cameraTarget));
	return true;
}

// Button, action and mods as GLFW numbers them.
#ifdef __ANDROID__
constexpr int kDragButton = 0;        // The left one, which a touch stands for
#else
constexpr int kDragButton = 1;
#endif
constexpr int kPress   = 1;
constexpr int kRelease = 0;

// Whether moving the mouse turns the camera, as it does during a drag.
bool Turns(msplat::app::Camera &camera)
{
	camera.OnMouseMove(100.0, 100.0);
	// Read after the first move, which in a drag may turn back what an earlier call turned
	const math::vec3 before = camera.GetFront();
	camera.OnMouseMove(150.0, 120.0);
	return camera.GetFront() != before;
}

ROJO_TEST(RojoRendererDragOnThePanelDoesNotTurnTheCamera)
{
	msplat::app::Camera camera;
	ForwardMouseButton(camera, kDragButton, kPress, 0, true);
	ROJO_ASSERT(!Turns(camera));
	return true;
}

ROJO_TEST(RojoRendererDragOutsideThePanelEndsOverIt)
{
	msplat::app::Camera camera;
	ForwardMouseButton(camera, kDragButton, kPress, 0, false);
	ROJO_ASSERT(Turns(camera));
	ForwardMouseButton(camera, kDragButton, kRelease, 0, true);
	ROJO_ASSERT(!Turns(camera));
	return true;
}

ROJO_TEST(RojoRendererPpmWritesRgbTopRowFirst)
{
	const PpmDirectory directory;
	// Two rows of two BGRA pixels, with 4 bytes of padding after each row. The last row has none.
	const std::vector<std::byte> pixels = Bytes({3, 2, 1, 255, 6, 5, 4, 0, 99, 99, 99, 99,
	                                             9, 8, 7, 128, 200, 10, 255, 1});

	const auto written = WritePpm(directory.path / "image.ppm", 2, 2, Format::BGRA8Unorm, pixels, 12);
	if (!written)
	{
		std::cerr << written.error() << std::endl;
		return false;
	}
	const std::string expected = std::string("P6\n2 2\n255\n") + std::string{1, 2, 3, 4, 5, 6, 7, 8, 9, char(255), 10, char(200)};
	ROJO_ASSERT(ReadFile(directory.path / "image.ppm") == expected);
	return true;
}

// The same picture as above in the other byte order: the bytes of red and blue swap places.
ROJO_TEST(RojoRendererPpmWritesRgbaPixelsAsTheyAre)
{
	const PpmDirectory           directory;
	const std::vector<std::byte> pixels = Bytes({1, 2, 3, 255, 4, 5, 6, 0, 99, 99, 99, 99,
	                                             7, 8, 9, 128, 10, 200, 255, 1});

	const auto written = WritePpm(directory.path / "image.ppm", 2, 2, Format::RGBA8Unorm, pixels, 12);
	if (!written)
	{
		std::cerr << written.error() << std::endl;
		return false;
	}
	const std::string expected = std::string("P6\n2 2\n255\n") + std::string{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, char(200), char(255)};
	ROJO_ASSERT(ReadFile(directory.path / "image.ppm") == expected);

	// The format of captured images writes them right, whatever the platform has it
	const std::vector<std::byte> red = kColorFormat == Format::RGBA8Unorm ? Bytes({255, 0, 0, 255}) : Bytes({0, 0, 255, 255});
	ROJO_ASSERT(WritePpm(directory.path / "red.ppm", 1, 1, kColorFormat, red, 4));
	const std::string redPpm = std::string("P6\n1 1\n255\n") + std::string{char(255), 0, 0};
	ROJO_ASSERT(ReadFile(directory.path / "red.ppm") == redPpm);
	return true;
}

// Other formats are not pixels of three colour bytes and an alpha, and are not written as if they were.
ROJO_TEST(RojoRendererPpmRefusesOtherFormats)
{
	const PpmDirectory           directory;
	const std::vector<std::byte> pixels  = Bytes({1, 2, 3, 4});
	const auto                   refused = WritePpm(directory.path / "image.ppm", 1, 1, Format::R8Unorm, pixels, 4);
	ROJO_ASSERT(!refused);
	ROJO_ASSERT(!std::filesystem::exists(directory.path / "image.ppm"));
	return true;
}

ROJO_TEST(RojoRendererPpmReportsWhatItCannotWrite)
{
	const PpmDirectory           directory;
	const std::vector<std::byte> pixels = Bytes({1, 2, 3, 4, 5, 6, 7, 8});

	const auto noDirectory = WritePpm(directory.path / "missing" / "image.ppm", 2, 1, Format::BGRA8Unorm, pixels, 8);
	ROJO_ASSERT(!noDirectory);
	ROJO_ASSERT(noDirectory.error().find("image.ppm") != std::string::npos);

	// Fewer bytes than the image, a pitch below a row, and no pixels
	ROJO_ASSERT(!WritePpm(directory.path / "short.ppm", 2, 2, Format::BGRA8Unorm, pixels, 8));
	ROJO_ASSERT(!WritePpm(directory.path / "pitch.ppm", 2, 1, Format::BGRA8Unorm, pixels, 4));
	ROJO_ASSERT(!WritePpm(directory.path / "none.ppm", 0, 1, Format::BGRA8Unorm, pixels, 8));
	ROJO_ASSERT(!std::filesystem::exists(directory.path / "short.ppm"));
	ROJO_ASSERT(!std::filesystem::exists(directory.path / "pitch.ppm"));
	ROJO_ASSERT(!std::filesystem::exists(directory.path / "none.ppm"));

	// A directory cannot be opened as a file, and is not to be removed as a partial file would be
	std::filesystem::create_directory(directory.path / "taken.ppm");
	ROJO_ASSERT(!WritePpm(directory.path / "taken.ppm", 2, 1, Format::BGRA8Unorm, pixels, 8));
	ROJO_ASSERT(std::filesystem::is_directory(directory.path / "taken.ppm"));
	return true;
}

#ifndef _WIN32
ROJO_TEST(RojoRendererPpmRemovesAPartialFile)
{
	const PpmDirectory           directory;
	const std::vector<std::byte> pixels(64 * 64 * 4);

	// A limit on the size of files, below the image's, makes the write fail part way
	rlimit unlimited{};
	ROJO_ASSERT(getrlimit(RLIMIT_FSIZE, &unlimited) == 0);
	const auto   onTooBig = std::signal(SIGXFSZ, SIG_IGN);
	const rlimit limit{1000, unlimited.rlim_max};
	const bool   limited = setrlimit(RLIMIT_FSIZE, &limit) == 0;
	const auto   written = WritePpm(directory.path / "image.ppm", 64, 64, Format::BGRA8Unorm, pixels, 64 * 4);
	setrlimit(RLIMIT_FSIZE, &unlimited);
	std::signal(SIGXFSZ, onTooBig);

	ROJO_ASSERT(limited);
	ROJO_ASSERT(!written);
	ROJO_ASSERT(written.error().find("image.ppm") != std::string::npos);
	ROJO_ASSERT(!std::filesystem::exists(directory.path / "image.ppm"));
	return true;
}
#endif

ROJO_TEST(RojoRendererOptionsRefusesACaptureIntoNoDirectory)
{
	const PpmDirectory directory;
	const std::string  missing = (directory.path / "missing" / "out.ppm").string();
	const std::string  present = (directory.path / "out.ppm").string();
	ROJO_ASSERT(Refused({"--capture", missing.c_str()}));
	ROJO_ASSERT(Parse({"--capture", present.c_str()}).has_value());
	return true;
}

// A width that is not a multiple of 64, so that the rows of the copy have padding.
ROJO_TEST(RojoRendererCaptureWritesTheImage)
{
	const PpmDirectory directory;
	Options            options;
	options.size    = {100, 60};
	options.frames  = 3;
	options.capture = directory.path / "capture.ppm";

	// One small opaque white splat, to the right of and above the target
	msplat::engine::SplatSoA splats;
	splats.Resize(1, 0);
	splats.posX[0]   = 0.5f;
	splats.posY[0]   = 0.3f;
	splats.scaleX[0] = splats.scaleY[0] = splats.scaleZ[0] = std::log(0.05f);
	splats.rotX[0]                                         = 1.0f;          // The file's rot_0 is the quaternion's w
	splats.opacity[0]                                      = 100.0f;        // A logit
	splats.fDc0[0] = splats.fDc1[0] = splats.fDc2[0] = 2.0f;

	msplat::rojo::test::TestDevice test(2);
	ROJO_ASSERT(test.valid);
	auto scene    = msplat::rojo::SplatScene::Create(test.device, splats);
	auto renderer = msplat::rojo::SplatRenderer::Create(test.device, 1, kColorFormat);
	ROJO_ASSERT(scene.has_value() && renderer.has_value());
	ROJO_ASSERT(RunCapture(test.device, *renderer, *scene, options, {}).has_value());
	renderer->Destroy(test.device);
	scene->Destroy(test.device);

	const std::string image  = ReadFile(options.capture);
	const std::string header = "P6\n100 60\n255\n";
	ROJO_ASSERT(image.starts_with(header));
	ROJO_ASSERT_EQ(header.size() + 100 * 60 * 3, image.size());

#ifndef MSPLAT_ROJO_NULL
	// The camera is 3 away with a 45 degree field of view, so the splat is 0.5 * 2.414 / 3 * 30 = 12.1 pixels
	// right of the middle, and 7.2 pixels from it vertically: below, as world +y points down in the image
	int brightest = 0, column = 0, row = 0;
	for (int y = 0; y < 60; ++y)
	{
		for (int x = 0; x < 100; ++x)
		{
			const int red = static_cast<uint8_t>(image[header.size() + (y * 100 + x) * 3]);
			if (red > brightest)
			{
				brightest = red;
				column    = x;
				row       = y;
			}
		}
	}
	ROJO_ASSERT(brightest > 128);
	ROJO_ASSERT(std::abs(column - 62) <= 1);
	ROJO_ASSERT(std::abs(row - 37) <= 1);
#endif
	return true;
}

// Every frame of a capture waits for the order of its own camera, so that the image does not depend on how far
// the sort thread got.
ROJO_TEST(RojoRendererCaptureWaitsForTheCpuSort)
{
	const PpmDirectory directory;
	Options            options;
	options.size   = {96, 64};
	options.frames = 40;
	options.orbit  = true;

	// Enough splats that a sort takes longer than a frame
	constexpr uint32_t       kCount = 200000;
	msplat::engine::SplatSoA splats;
	splats.Resize(kCount, 0);
	std::mt19937                          random(3);
	std::uniform_real_distribution<float> coordinate(-1.0f, 1.0f);
	for (uint32_t i = 0; i < kCount; ++i)
	{
		splats.posX[i]   = coordinate(random);
		splats.posY[i]   = coordinate(random);
		splats.posZ[i]   = coordinate(random);
		splats.scaleX[i] = splats.scaleY[i] = splats.scaleZ[i] = std::log(0.02f);
		splats.rotX[i]                                         = 1.0f;
		splats.fDc0[i]                                         = coordinate(random);
		splats.fDc1[i]                                         = coordinate(random);
		splats.fDc2[i]                                         = coordinate(random);
	}

	msplat::rojo::test::TestDevice test(2);
	ROJO_ASSERT(test.valid);
	auto scene    = msplat::rojo::SplatScene::Create(test.device, splats);
	auto renderer = msplat::rojo::SplatRenderer::Create(test.device, kCount, kColorFormat);
	ROJO_ASSERT(scene.has_value() && renderer.has_value());

	options.capture = directory.path / "gpu.ppm";
	ROJO_ASSERT(RunCapture(test.device, *renderer, *scene, options, {}).has_value());
	options.splats.sort = msplat::rojo::SortDevice::Cpu;
	options.capture     = directory.path / "cpu.ppm";
	ROJO_ASSERT(RunCapture(test.device, *renderer, *scene, options, {}).has_value());
	renderer->Destroy(test.device);
	scene->Destroy(test.device);

#ifndef MSPLAT_ROJO_NULL
	// Splats of nearly equal depth may be drawn the other way round
	const std::string expected = ReadFile(directory.path / "gpu.ppm");
	const std::string actual   = ReadFile(directory.path / "cpu.ppm");
	ROJO_ASSERT_EQ(expected.size(), actual.size());
	size_t differing = 0;
	for (size_t i = 0; i < expected.size(); ++i)
	{
		differing += std::abs(int(uint8_t(expected[i])) - int(uint8_t(actual[i]))) > 2;
	}
	if (differing > 20)
	{
		std::cerr << differing << " bytes differ" << std::endl;
		return false;
	}
#endif
	return true;
}

// A capture whose textures cannot be made stops between frames: it reports why and writes nothing, and the
// renderer can be used and destroyed as before.
ROJO_TEST(RojoRendererCaptureReportsAFailedResize)
{
	const PpmDirectory directory;
	Options            options;
	options.size             = {96, 64};
	options.capture          = directory.path / "capture.ppm";
	options.splats.technique = msplat::rojo::SplatTechnique::TransmittanceCulling;
	// Exhausting descriptor views targets the multi-pass fallback's sampled accumulation view (TBDR transients create no view).
	options.splats.tbdrSinglePass = false;

	msplat::engine::SplatSoA splats;
	splats.Resize(1, 0);
	splats.rotX[0] = 1.0f;

	msplat::rojo::test::TestDevice test(2);
	ROJO_ASSERT(test.valid);
	auto scene    = msplat::rojo::SplatScene::Create(test.device, splats);
	auto renderer = msplat::rojo::SplatRenderer::Create(test.device, 1, kColorFormat);
	ROJO_ASSERT(scene.has_value() && renderer.has_value());

	const std::vector<rojoRHI::IndexRange> taken  = msplat::rojo::test::TakeViews(test.device);
	const rojoRHI::Result<void>            failed = RunCapture(test.device, *renderer, *scene, options, {});
	ROJO_ASSERT(!failed.has_value());
	ROJO_ASSERT(!std::filesystem::exists(options.capture));
	msplat::rojo::test::GiveBackViews(test.device, taken);

	ROJO_ASSERT(RunCapture(test.device, *renderer, *scene, options, {}).has_value());
	ROJO_ASSERT(std::filesystem::exists(options.capture));
	renderer->Destroy(test.device);
	scene->Destroy(test.device);
	return true;
}

ROJO_TEST(RojoRendererNamesItsBackends)
{
	ROJO_ASSERT(BackendName("metal4") == "Metal 4");
	ROJO_ASSERT(BackendName("d3d12") == "Direct3D 12");
	ROJO_ASSERT(BackendName("null") == "Null");
	ROJO_ASSERT(BackendName("vulkan") == "Vulkan");
	ROJO_ASSERT(BackendName("metal3") == "metal3");        // One added later keeps its own name
	return true;
}
