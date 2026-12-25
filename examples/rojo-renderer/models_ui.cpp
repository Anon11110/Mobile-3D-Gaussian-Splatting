#include "models.h"

#include <imgui.h>
#include <system_error>

namespace msplat::rojo::renderer
{

namespace
{

constexpr float kControlWidth = 240.0f;        // Leaves room for the labels

// Returns true when a value changed.
bool BuildTransform(Transform &transform, float scale)
{
	ImGui::PushItemWidth(kControlWidth * scale);
	bool changed = ImGui::DragFloat3("Position", &transform.position.x, 0.1f, -100.0f, 100.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	changed |= ImGui::DragFloat3("Rotation", &transform.rotation.x, 1.0f, -180.0f, 180.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
	changed |= ImGui::DragFloat("Scale", &transform.scale, 0.01f, 0.01f, 10.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::PopItemWidth();
	if (ImGui::SmallButton("Reset Transform"))
	{
		transform = {};
		changed   = true;
	}
	return changed;
}

// Loads one of kModelFiles, those that exist below the working directory.
void BuildLoad(SceneModels &models, float scale)
{
	std::array<bool, kModelFiles.size()> exists{};
	size_t                               first = kModelFiles.size();
	for (size_t i = kModelFiles.size(); i-- > 0;)
	{
		std::error_code ignored;
		exists[i] = std::filesystem::is_regular_file(kModelFiles[i].path, ignored);
		first     = exists[i] ? i : first;
	}
	if (first == kModelFiles.size())
	{
		ImGui::TextDisabled("No model files under assets/splats");
		return;
	}
	if (models.selected < 0 || models.selected >= static_cast<int>(kModelFiles.size()) || !exists[models.selected])
	{
		models.selected = static_cast<int>(first);
	}

	ImGui::SetNextItemWidth(kControlWidth * scale);
	if (ImGui::BeginCombo("##model", kModelFiles[models.selected].name))
	{
		for (int i = 0; i < static_cast<int>(kModelFiles.size()); ++i)
		{
			if (exists[i] && ImGui::Selectable(kModelFiles[i].name, i == models.selected))
			{
				models.selected = i;
			}
		}
		ImGui::EndCombo();
	}
	ImGui::SameLine();
	if (ImGui::Button("Load Model"))
	{
		models.RequestLoad(kModelFiles[models.selected].path);
	}
}

}        // namespace

void BuildModelSection(SceneModels &models, float scale)
{
	ImGui::SeparatorText("Models");
	BuildLoad(models, scale);
	if (!models.Message().empty())
	{
		ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.4f, 0.4f, 1.0f));
		ImGui::TextWrapped("%s", models.Message().c_str());
		ImGui::PopStyleColor();
	}

	for (size_t i = 0; i < models.Models().size(); ++i)
	{
		const Model &model = models.Models()[i];
		ImGui::PushID(static_cast<int>(model.id));
		// The id keeps a node open while the models before it go
		if (ImGui::TreeNode("model", "%s (%u splats)", model.name.c_str(), model.splats->numSplats))
		{
			if (ImGui::SmallButton("Remove"))
			{
				models.RequestRemove(i);
			}
			Transform transform = model.transform;
			if (BuildTransform(transform, scale))
			{
				models.SetTransform(i, transform);
			}
			ImGui::TreePop();
		}
		ImGui::PopID();
	}
}

}        // namespace msplat::rojo::renderer
