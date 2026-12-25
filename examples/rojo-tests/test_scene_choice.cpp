// Which scenes rojo-renderer loads: those named, the default, or on Android the first model that is there.

#include "models.h"
#include "options.h"
#include "test_support.h"
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <vector>

using namespace msplat::rojo::renderer;

namespace
{

// A working directory with the files that a test names, below assets/splats as the download script puts them.
struct SceneDirectory
{
	std::filesystem::path previous = std::filesystem::current_path();
	std::filesystem::path path     = std::filesystem::temp_directory_path() / std::format("msplat-rojo-scenes-{}", std::random_device{}());

	SceneDirectory()
	{
		std::filesystem::create_directories(path);
		std::filesystem::current_path(path);
	}
	SceneDirectory(const SceneDirectory &)            = delete;
	SceneDirectory &operator=(const SceneDirectory &) = delete;
	~SceneDirectory()
	{
		std::error_code ignored;
		std::filesystem::current_path(previous, ignored);
		std::filesystem::remove_all(path, ignored);
	}

	// Makes the file of kModelFiles[index], which Choose may then find.
	static void Add(size_t index)
	{
		const std::filesystem::path file = kModelFiles[index].path;
		std::filesystem::create_directories(file.parent_path());
		std::ofstream(file, std::ios::binary) << "x";
	}
};

std::vector<std::filesystem::path> Paths(std::initializer_list<const char *> paths)
{
	return {paths.begin(), paths.end()};
}

constexpr size_t kFlowers = 0;
constexpr size_t kTrain   = 1;
constexpr size_t kGarden  = 2;
constexpr size_t kKitchen = 4;

}        // namespace

// The default scene is the first of the models, which is what makes the fallback "the first that exists".
ROJO_TEST(SceneChoiceDefaultIsTheFirstModel)
{
	ROJO_ASSERT(std::filesystem::path(kModelFiles[kFlowers].path) == std::filesystem::path(kDefaultScene));
	return true;
}

ROJO_TEST(SceneChoiceKeepsTheScenesNamed)
{
	const SceneDirectory directory;
	const auto           options = ParseOptions(std::vector<const char *>{"--scene", "mine.ply", "--scene", "other.splat"});
	ROJO_ASSERT(options.has_value() && options->sceneGiven);
	// Neither exists, and nothing else is looked for
	SceneDirectory::Add(kGarden);
	ROJO_ASSERT(ChooseScenes(*options, true) == Paths({"mine.ply", "other.splat"}));
	ROJO_ASSERT(ChooseScenes(*options, false) == Paths({"mine.ply", "other.splat"}));

	// Naming the default is naming it: it is not replaced when it is missing
	const auto named = ParseOptions(std::vector<const char *>{"--scene", kDefaultScene});
	ROJO_ASSERT(named.has_value() && named->sceneGiven);
	ROJO_ASSERT(ChooseScenes(*named, true) == Paths({kDefaultScene}));
	return true;
}

ROJO_TEST(SceneChoiceTakesTheDefaultWhenItExists)
{
	const SceneDirectory directory;
	SceneDirectory::Add(kFlowers);
	SceneDirectory::Add(kTrain);
	const auto options = ParseOptions(std::vector<const char *>{});
	ROJO_ASSERT(options.has_value() && !options->sceneGiven);
	ROJO_ASSERT(ChooseScenes(*options, true) == Paths({kDefaultScene}));
	ROJO_ASSERT(ChooseScenes(*options, false) == Paths({kDefaultScene}));
	return true;
}

// Where the missing default is an error, as it always was, its path is returned for the load to report.
ROJO_TEST(SceneChoiceLeavesAMissingDefaultToTheLoadOnTheDesktop)
{
	const SceneDirectory directory;
	SceneDirectory::Add(kGarden);
	const auto options = ParseOptions(std::vector<const char *>{});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(ChooseScenes(*options, false) == Paths({kDefaultScene}));
	return true;
}

ROJO_TEST(SceneChoiceTakesTheFirstModelThatExistsWhenTheDefaultIsMissing)
{
	const SceneDirectory directory;
	SceneDirectory::Add(kKitchen);
	SceneDirectory::Add(kGarden);
	const auto options = ParseOptions(std::vector<const char *>{});
	ROJO_ASSERT(options.has_value());
	// Garden comes before Kitchen in the list, and Train, which is not there, before both
	ROJO_ASSERT(ChooseScenes(*options, true) == Paths({kModelFiles[kGarden].path}));

	SceneDirectory::Add(kTrain);
	ROJO_ASSERT(ChooseScenes(*options, true) == Paths({kModelFiles[kTrain].path}));
	return true;
}

ROJO_TEST(SceneChoiceHasNoSceneWhenNoModelExists)
{
	const SceneDirectory directory;
	const auto           options = ParseOptions(std::vector<const char *>{});
	ROJO_ASSERT(options.has_value());
	ROJO_ASSERT(ChooseScenes(*options, true).empty());
	// A directory is not a model
	std::filesystem::create_directories(kModelFiles[kGarden].path);
	ROJO_ASSERT(ChooseScenes(*options, true).empty());
	return true;
}
