#pragma once

#include "options.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <msplat/core/math/math.h>
#include <msplat/engine/splat/splat_soa.h>
#include <optional>
#include <rojoRHI/RHI.h>
#include <span>
#include <string>
#include <vector>

namespace msplat::rojo::renderer
{

// A model's placement, as the panel has it.
struct Transform
{
	math::vec3 position{0.0f, 0.0f, 0.0f};
	math::vec3 rotation{0.0f, 0.0f, 0.0f};        // Euler angles in degrees
	float      scale = 1.0f;
};

// translate * rotZ * rotY * rotX * scale.
math::mat4 ModelMatrix(const Transform &transform);

struct Model
{
	std::string                             name;
	std::shared_ptr<const engine::SplatSoA> splats;
	Transform                               transform;
	uint32_t                                id = 0;        // Given by SceneModels; the panel's widgets keep it
};

// The models the panel offers, where the download script puts them.
struct ModelFile
{
	const char *name;
	const char *path;
};
inline constexpr std::array<ModelFile, 5> kModelFiles{{
    {"Flowers", "assets/splats/flowers_1/flowers_1.ply"},
    {"Train (30K)", "assets/splats/train/point_cloud/iteration_30000/point_cloud.ply"},
    {"Garden (7K)", "assets/splats/garden/garden-7k.splat"},
    {"Bicycle (7K)", "assets/splats/bicycle/point_cloud/iteration_7000/point_cloud.ply"},
    {"Kitchen (7K)", "assets/splats/kitchen/kitchen-7k.splat"},
}};

// The scenes to load. Those named with --scene are taken as they are. When none was named, it is kDefaultScene,
// or with `orFirstModel`, if that file does not exist, the first of kModelFiles that does; if none does, the
// result is empty. Paths are relative to the working directory.
std::vector<std::filesystem::path> ChooseScenes(const Options &options, bool orFirstModel);

// Loads a file with LoadSplats. The name is that of kModelFiles for a path listed there, else the file's.
rojoRHI::Result<Model> LoadModel(const std::filesystem::path &path);

// The models, the scene made of them and the renderer made for it. Adding or removing a model replaces the
// scene and the renderer, so references to them hold until the next Apply.
class SceneModels
{
  public:
	static rojoRHI::Result<SceneModels> Create(rojoRHI::Device &device, std::vector<Model> models);
	void                                Destroy(rojoRHI::Device &device);

	const std::vector<Model> &Models() const
	{
		return m_models;
	}
	const SplatScene &Scene() const
	{
		return m_loaded->scene;
	}
	SplatRenderer &Renderer()
	{
		return m_loaded->renderer;
	}

	// Ask for a change, which the next Apply carries out. A later request replaces an earlier one.
	void RequestLoad(const std::filesystem::path &path);
	void RequestRemove(size_t model);

	// Moves a model at once. Call with no frame open, or before the frame takes the scene's inputs.
	void SetTransform(size_t model, const Transform &transform);

	// Loads or removes what was asked for, blocking while a file loads. Call with no frame open. True when the
	// scene and the renderer were replaced; the new renderer is then already resized for `extent` and
	// `settings`. On failure the old ones stay, and Message says what failed.
	bool Apply(rojoRHI::Device &device, rojoRHI::Extent2D extent, const SplatSettings &settings);

	// Why the last change failed; empty after one that succeeded.
	const std::string &Message() const
	{
		return m_message;
	}

	// The entry of kModelFiles the panel's Load button loads.
	int selected = 0;

  private:
	// On the heap, as the renderer keeps a pointer to the scene's positions
	struct Loaded
	{
		SplatScene    scene;
		SplatRenderer renderer;
	};
	static rojoRHI::Result<std::unique_ptr<Loaded>> Build(rojoRHI::Device &device, const std::vector<Model> &models);
	static void                                     Destroy(rojoRHI::Device &device, Loaded &loaded);

	std::vector<Model>      m_models;
	std::unique_ptr<Loaded> m_loaded;
	std::filesystem::path   m_load;        // Empty: no load asked for
	std::optional<size_t>   m_remove;
	std::string             m_message;
	uint32_t                m_nextId = 0;
};

// The panel's section about the models: offers kModelFiles that exist, and lists the models with their
// controls. Call inside the panel's window. `scale` is that of the panel's fonts and sizes.
void BuildModelSection(SceneModels &models, float scale = 1.0f);

}        // namespace msplat::rojo::renderer
