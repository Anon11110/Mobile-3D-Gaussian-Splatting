#include "splat_renderer.h"
#include <array>
#include <cstring>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// Between an earlier frame's last uses of the shared buffers (sort, draw, and a caller's copies out of
// them) and this frame's fill and compute writes.
constexpr GlobalBarrier kFrameStart{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::VertexShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};
// The sort reads the pairs and the count.
constexpr GlobalBarrier kPrecomputeToSort{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// The draws read the sorted indices, the visible count, the raster records and the draw arguments.
constexpr GlobalBarrier kSortToDraw{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::VertexShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs};

}        // namespace

SplatFrame MakeSplatFrame(const math::mat4 &view, const math::mat4 &projection, const math::vec3 &cameraPos, Extent2D extent)
{
	const float width  = static_cast<float>(extent.width);
	const float height = static_cast<float>(extent.height);

	SplatFrame frame{
	    .cameraPos          = {cameraPos.x, cameraPos.y, cameraPos.z, 1.0f},
	    .viewport           = {width, height},
	    .focal              = {projection[0][0] * width * 0.5f, projection[1][1] * height * 0.5f},
	    .splatScale         = 1.0f,
	    .alphaCullThreshold = 1.0f / 255.0f,
	    .maxSplatRadius     = 2048.0f,
	    .enableSplatFilter  = 1,
	    .screenRotation     = {1.0f, 0.0f, 0.0f, 1.0f},
	    .basisViewport      = {1.0f / width, 1.0f / height},
	    .inverseFocalAdj    = 1.0f,
	    .sortAscending      = 0};        // Far to near, for blending
	std::memcpy(frame.view, &view[0][0], sizeof(frame.view));
	std::memcpy(frame.projection, &projection[0][0], sizeof(frame.projection));
	return frame;
}

Result<SplatRenderer> SplatRenderer::Create(Device &device, uint32_t maxSplats, Format colorFormat)
{
	Result<SplatPrecompute> precompute = SplatPrecompute::Create(device, maxSplats);
	if (!precompute)
	{
		return std::unexpected(precompute.error());
	}
	Result<RadixSorter> sorter = RadixSorter::Create(device, maxSplats);
	if (!sorter)
	{
		precompute->Destroy(device);
		return std::unexpected(sorter.error());
	}
	Result<SplatRaster> raster = SplatRaster::Create(device, colorFormat);
	if (!raster)
	{
		sorter->Destroy(device);
		precompute->Destroy(device);
		return std::unexpected(raster.error());
	}

	Result<TransmittanceRaster> transmittance = TransmittanceRaster::Create(device, colorFormat);
	if (!transmittance)
	{
		raster->Destroy(device);
		sorter->Destroy(device);
		precompute->Destroy(device);
		return std::unexpected(transmittance.error());
	}

	Result<rojo::ComputeRaster> compute = rojo::ComputeRaster::Create(device, colorFormat, maxSplats);
	if (!compute)
	{
		transmittance->Destroy(device);
		raster->Destroy(device);
		sorter->Destroy(device);
		precompute->Destroy(device);
		return std::unexpected(compute.error());
	}

	SplatRenderer renderer;
	renderer.m_compute       = *compute;
	renderer.m_transmittance = *transmittance;
	renderer.m_precompute    = *precompute;
	renderer.m_sorter        = *sorter;
	renderer.m_raster        = *raster;
	return renderer;
}

void SplatRenderer::Destroy(Device &device)
{
	m_compute.Destroy(device);
	m_transmittance.Destroy(device);
	m_raster.Destroy(device);
	m_sorter.Destroy(device);
	m_precompute.Destroy(device);
}

Result<void> SplatRenderer::Resize(Device &device, Extent2D extent, const SplatSettings &settings)
{
	switch (settings.technique)
	{
		case SplatTechnique::TransmittanceCulling:
			return m_transmittance.Resize(device, extent);
		case SplatTechnique::ComputeRaster:
			return m_compute.Resize(device, extent);
		case SplatTechnique::Hardware:
			break;
	}
	return {};
}

void SplatRenderer::Prepare(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, const SplatSettings &settings)
{
	m_settings = settings;
	if (m_settings.technique == SplatTechnique::ComputeRaster)
	{
		m_inputs = inputs;
		m_frame  = frame;
		return;
	}
	list.barrier(std::array{kFrameStart});
	m_precompute.Record(device, list, inputs, frame, m_sorter.Pairs(), m_sorter.Count());
	list.barrier(std::array{kPrecomputeToSort});
	m_sorter.Record(device, list);
	if (m_settings.technique == SplatTechnique::TransmittanceCulling)
	{
		m_transmittance.WriteDrawArgs(device, list, m_sorter.Count(), m_settings.transmittance.chunkCount);
	}
	list.barrier(std::array{kSortToDraw});
}

void SplatRenderer::Rasterize(Device &device, CommandList &list)
{
	if (m_settings.technique == SplatTechnique::ComputeRaster)
	{
		m_compute.Rasterize(device, list, m_inputs, m_frame);
	}
	else if (m_settings.technique == SplatTechnique::TransmittanceCulling)
	{
		m_transmittance.Rasterize(device, list, m_sorter.SortedValues(), m_precompute.RasterSplats(), m_sorter.Count(), m_settings.transmittance.saturationThreshold);
	}
}

void SplatRenderer::Draw(Device &device, CommandList &list)
{
	if (m_settings.technique == SplatTechnique::ComputeRaster)
	{
		m_compute.Composite(device, list);
		return;
	}
	if (m_settings.technique == SplatTechnique::TransmittanceCulling)
	{
		m_transmittance.Composite(device, list);
		return;
	}
	m_raster.Draw(device, list, m_sorter.SortedValues(), m_precompute.RasterSplats(), m_precompute.DrawArgs());
}

}        // namespace msplat::rojo
