#include "frame.h"
#include "transmittance_raster.h"
#include "ui.h"
#include <array>
#include <cstdint>
#include <format>
#include <string_view>

namespace msplat::rojo::renderer
{

using namespace rojoRHI;

namespace
{

// Matches CompositeRoot in shaders/slang/ComputeRasterComposite.slang.
struct alignas(16) CompositeRoot
{
	uint32_t output;
	uint32_t pad[3] = {};
};
static_assert(sizeof(CompositeRoot) == 16);

std::string_view FormatName(Format format)
{
	switch (format)
	{
		case Format::BGRA8Unorm:
			return "BGRA8Unorm";
		case Format::RGBA8Unorm:
			return "RGBA8Unorm";
		default:
			return "another format";
	}
}

void RecordPreparedUiPass(CommandList &list, Ui &ui, Texture target, Extent2D extent)
{
	const std::array toBlend{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toBlend);

	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Load}};
	list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "ui"});
	ui.RenderInPass(list);
	list.endRenderPass();
}

}        // namespace

std::expected<void, std::string> CheckSwapchainFormat(Format sdrSwapchainFormat)
{
	if (sdrSwapchainFormat == kColorFormat)
	{
		return {};
	}
	return std::unexpected(std::format("this device's surfaces take {} (Capabilities::sdrSwapchainFormat), but the renderer draws in {}; kColorFormat in frame.h has to be the format the device states", FormatName(sdrSwapchainFormat), FormatName(kColorFormat)));
}

Result<DepthComposite> DepthComposite::Create(Device &device, Format colorFormat)
{
	Result<ShaderLibrary> fullscreen = device.loadShaderLibrary(TransmittanceFullscreenLibrary(), "fullscreen triangle");
	if (!fullscreen)
	{
		return std::unexpected(fullscreen.error());
	}
	Result<ShaderLibrary> composition = device.loadShaderLibrary(ComputeCompositeShaderLibrary(), "compute raster composite");
	if (!composition)
	{
		device.destroy(*fullscreen);
		return std::unexpected(composition.error());
	}

	const std::array over{ColorTarget{.format = colorFormat,
	                                  .blend  = {.enable   = true,
	                                             .srcColor = BlendFactor::One,
	                                             .dstColor = BlendFactor::OneMinusSrcAlpha,
	                                             .srcAlpha = BlendFactor::Zero,
	                                             .dstAlpha = BlendFactor::One}}};
	Result<Pipeline> pipeline = device.createPipeline(GraphicsPipelineDesc{
	    .vertex      = {*fullscreen, "fullscreenVertex"},
	    .fragment    = {*composition, "compositeFragment"},
	    .raster      = {.cull = CullMode::None},
	    .colors      = over,
	    .depthFormat = Format::D32Float,
	    .label       = "compute raster depth composite"});
	device.destroy(*composition);
	device.destroy(*fullscreen);
	if (!pipeline)
	{
		return std::unexpected(pipeline.error());
	}
	DepthComposite composite;
	composite.m_pipeline = *pipeline;
	return composite;
}

void DepthComposite::Destroy(Device &device)
{
	if (m_pipeline.bits != 0)
	{
		device.destroy(m_pipeline);
		m_pipeline = {};
	}
}

void DepthComposite::Draw(Device &, CommandList &list, const ComputeRaster &compute)
{
	list.setPipeline(m_pipeline);
	list.pushRoot(CompositeRoot{.output = static_cast<uint32_t>(compute.OutputSampledView())});
	const std::array outputRead{ResourceAccess{.texture = compute.OutputTexture(), .stage = Stage::FragmentShader, .access = Access::ShaderRead}};
	list.declareAccess(outputRead);
	list.draw(3);
}

void RecordSplats(Device &device, CommandList &list, SplatRenderer &renderer, const SplatScene &scene, const app::Camera &camera,
                  Texture target, Extent2D extent, const SplatSettings &settings, Ui *ui,
                  DepthOccluder *occluder, DepthComposite *depthComposite, float timeSeconds)
{
	const math::mat4 view       = camera.GetViewMatrix();
	const math::mat4 projection = camera.GetProjectionMatrix();
	const SplatFrame splatFrame = MakeSplatFrame(view, projection, camera.GetPosition(), extent);
	const Rect2D     area{0, 0, extent.width, extent.height};
	const Viewport   viewport{.width = static_cast<float>(extent.width), .height = static_cast<float>(extent.height)};

	// Case 1: Hybrid AR opaque-mesh depth occluder (DepthPrepass -> Hi-Z -> ComputeRaster depth cull -> Unified Shade+Composite).
	if (settings.demoOccluder && occluder != nullptr && occluder->Ready())
	{
		occluder->RecordDepthAndHiZ(device, list, view, projection, timeSeconds);
		const ComputeRasterDepthInput depthInput = occluder->DepthInput(projection);
		renderer.SetDepthInput(settings.technique == SplatTechnique::ComputeRaster ? &depthInput : nullptr);
		renderer.Prepare(device, list, scene.Inputs(list), splatFrame, settings);
		renderer.Rasterize(device, list);
		renderer.SetDepthInput(nullptr);
		occluder->TransitionDepthForShading(list);

		const bool       hasUi = ui != nullptr && ui->Prepare(list);
		const std::array toTarget{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
		list.barrier({}, {}, toTarget);

		const std::array      colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .store = StoreOp::Store, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
		const DepthAttachment depth{.texture = occluder->DepthTexture(), .load = LoadOp::Load, .store = StoreOp::DontCare};

		if (settings.technique == SplatTechnique::ComputeRaster && depthComposite != nullptr)
		{
			// Single color+depth pass: zero-overdraw opaque mesh + premultiplied ComputeRaster composite in tile SRAM.
			list.beginRenderPass({.colors = colors, .depth = depth, .area = area, .label = "occluder+splats"});
			list.setViewport(viewport);
			list.setScissor(area);
			occluder->RecordOpaqueShade(device, list, view, projection, timeSeconds);
			depthComposite->Draw(device, list, renderer.Compute());
			list.endRenderPass();

			if (hasUi)
			{
				RecordPreparedUiPass(list, *ui, target, extent);
			}
		}
		else
		{
			// Hardware / Transmittance fallback pipelines have depthFormat = Undefined, so shade runs first.
			list.beginRenderPass({.colors = colors, .depth = depth, .area = area, .label = "occluder shade"});
			list.setViewport(viewport);
			list.setScissor(area);
			occluder->RecordOpaqueShade(device, list, view, projection, timeSeconds);
			list.endRenderPass();

			const std::array toBlend{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::ColorAttachment}};
			list.barrier({}, {}, toBlend);
			const std::array loadColors{ColorAttachment{.texture = target, .load = LoadOp::Load}};
			list.beginRenderPass({.colors = loadColors, .area = area, .label = hasUi ? "splats+ui" : "splats"});
			list.setViewport(viewport);
			list.setScissor(area);
			renderer.Draw(device, list);
			if (hasUi)
			{
				ui->RenderInPass(list);
			}
			list.endRenderPass();
		}
		return;
	}

	renderer.SetDepthInput(nullptr);
	renderer.Prepare(device, list, scene.Inputs(list), splatFrame, settings);

	// Case 2: True TBDR on-chip single-pass TransmittanceCulling (Transient + AttachmentRead + StoreOp::DontCare).
	if (settings.technique == SplatTechnique::TransmittanceCulling && settings.tbdrSinglePass && renderer.CanDrawTbdrSinglePass())
	{
		const bool hasUi = ui != nullptr && ui->Prepare(list);
		renderer.DrawTbdrSinglePass(device, list, target, extent);
		// ImGui's adapter pipeline targets a single color attachment without depth, so draw UI only when visible.
		if (hasUi)
		{
			RecordPreparedUiPass(list, *ui, target, extent);
		}
		return;
	}

	// Case 3: Unified single-pass swapchain render (splats + ImGui in ONE RenderPass, saving a full Load+Store).
	renderer.Rasterize(device, list);
	const bool hasUi = ui != nullptr && ui->Prepare(list);

	const std::array toTarget{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
	list.barrier({}, {}, toTarget);

	// ComputeRaster::Composite uses alpha blending (One, OneMinusSrcAlpha) so empty pixels preserve LoadOp::Clear.
	const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
	list.beginRenderPass({.colors = colors, .area = area, .label = hasUi ? "splats+ui" : "splats"});
	list.setViewport(viewport);
	list.setScissor(area);
	renderer.Draw(device, list);
	if (hasUi)
	{
		ui->RenderInPass(list);
	}
	list.endRenderPass();
}

}        // namespace msplat::rojo::renderer
