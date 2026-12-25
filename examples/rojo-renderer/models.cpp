#include "models.h"
#include "frame.h"
#include <system_error>
#include <utility>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

math::mat4 ModelMatrix(const Transform &transform)
{
	return math::Translate(transform.position) * math::RotateZ(math::Radians(transform.rotation.z)) *
	       math::RotateY(math::Radians(transform.rotation.y)) * math::RotateX(math::Radians(transform.rotation.x)) *
	       math::Scale(transform.scale);
}

std::vector<std::filesystem::path> ChooseScenes(const Options &options, bool orFirstModel)
{
	const auto exists = [](const char *path) {
		std::error_code ignored;
		return std::filesystem::is_regular_file(path, ignored);
	};
	if (options.sceneGiven || !orFirstModel || exists(kDefaultScene))
	{
		return options.scenes;
	}
	for (const ModelFile &file : kModelFiles)
	{
		if (exists(file.path))
		{
			return {file.path};
		}
	}
	return {};
}

Result<Model> LoadModel(const std::filesystem::path &path)
{
	Result<std::shared_ptr<engine::SplatSoA>> splats = LoadSplats(path);
	if (!splats)
	{
		return std::unexpected(splats.error());
	}
	// path.string() throws on Windows for a name outside the ANSI code page; u8string() does not
	const std::u8string utf8 = path.filename().u8string();
	Model               model{.name = std::string(utf8.begin(), utf8.end()), .splats = *std::move(splats)};
	for (const ModelFile &file : kModelFiles)
	{
		if (path == std::filesystem::path(file.path))
		{
			model.name = file.name;
		}
	}
	return model;
}

Result<std::unique_ptr<SceneModels::Loaded>> SceneModels::Build(Device &device, const std::vector<Model> &models)
{
	std::vector<SplatModel> scene;
	for (const Model &model : models)
	{
		scene.push_back({model.splats.get(), ModelMatrix(model.transform)});
	}
	Result<SplatScene> created = SplatScene::Create(device, scene);
	if (!created)
	{
		return std::unexpected(created.error());
	}
	auto loaded                    = std::make_unique<Loaded>();
	loaded->scene                  = *std::move(created);
	Result<SplatRenderer> renderer = SplatRenderer::Create(device, loaded->scene.Count(), kColorFormat);
	if (!renderer)
	{
		loaded->scene.Destroy(device);
		return std::unexpected(renderer.error());
	}
	loaded->renderer = *std::move(renderer);
	return loaded;
}

Result<SceneModels> SceneModels::Create(Device &device, std::vector<Model> models)
{
	SceneModels result;
	for (Model &model : models)
	{
		model.id = result.m_nextId++;
	}
	auto loaded = Build(device, models);
	if (!loaded)
	{
		return std::unexpected(loaded.error());
	}
	result.m_loaded = std::move(*loaded);
	result.m_models = std::move(models);
	return result;
}

void SceneModels::Destroy(Device &device, Loaded &loaded)
{
	loaded.renderer.Destroy(device);
	loaded.scene.Destroy(device);
}

void SceneModels::Destroy(Device &device)
{
	if (m_loaded)
	{
		Destroy(device, *m_loaded);
		m_loaded.reset();
	}
}

void SceneModels::RequestLoad(const std::filesystem::path &path)
{
	m_load = path;
	m_remove.reset();
}

void SceneModels::RequestRemove(size_t model)
{
	m_remove = model;
	m_load.clear();
}

void SceneModels::SetTransform(size_t model, const Transform &transform)
{
	m_models[model].transform = transform;
	m_loaded->scene.SetMatrix(static_cast<uint32_t>(model), *m_models[model].splats, ModelMatrix(transform));
}

bool SceneModels::Apply(Device &device, Extent2D extent, const SplatSettings &settings)
{
	const std::filesystem::path load   = std::exchange(m_load, {});
	const std::optional<size_t> remove = std::exchange(m_remove, std::nullopt);
	if (load.empty() && !remove)
	{
		return false;
	}
	const auto fail = [&](const Error &error) {
		m_message = error.message;
		return false;
	};

	std::vector<Model> models = m_models;
	if (remove)
	{
		models.erase(models.begin() + static_cast<std::ptrdiff_t>(*remove));
	}
	else
	{
		Result<Model> model = LoadModel(load);
		if (!model)
		{
			return fail(model.error());
		}
		model->id = m_nextId++;
		models.push_back(*std::move(model));
	}

	Result<std::unique_ptr<Loaded>> loaded = Build(device, models);
	if (!loaded)
	{
		return fail(loaded.error());
	}
	// What can fail for the frame's settings and size fails here, while the old scene is still there
	if (Result<void> resized = (*loaded)->renderer.Resize(device, extent, settings, &(*loaded)->scene.Positions()); !resized)
	{
		Destroy(device, **loaded);
		return fail(resized.error());
	}
	Destroy(device, *m_loaded);        // Frames in flight keep what they use until they finish
	m_loaded = std::move(*loaded);
	m_models = std::move(models);
	m_message.clear();
	return true;
}

}        // namespace msplat::rojo::renderer
