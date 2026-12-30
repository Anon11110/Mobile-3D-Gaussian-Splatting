#include "splat_renderer.h"
#include <array>
#include <cassert>
#include <cstring>
#include <format>
#include <utility>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// What the shaders' largest compute groups need: 256x1x1 threads, and the tiles' 16x16x1
constexpr uint32_t kGroupThreads = 256;
constexpr uint32_t kGroupRows    = 16;

// Between an earlier frame's last uses of the shared buffers (sort, draw, and a caller's copies out of
// them) and this frame's fill and compute writes.
constexpr GlobalBarrier kFrameStart{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::VertexShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};
// The same on a compute list, which has no vertex shader. The draws of earlier frames are behind a fence.
constexpr GlobalBarrier kComputeFrameStart{
    .srcStage  = Stage::Copy | Stage::ComputeShader | Stage::IndirectArgs,
    .srcAccess = Access::CopyWrite | Access::ShaderWrite | Access::IndirectArgs,
    .dstStage  = Stage::Copy | Stage::ComputeShader,
    .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite};
// The sort reads the pairs and the count.
constexpr GlobalBarrier kPrecomputeToSort{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::ComputeShader, .dstAccess = Access::ShaderRead | Access::ShaderWrite};
// The draws read the sorted indices, the visible count, the raster records and the draw arguments.
constexpr GlobalBarrier kSortToDraw{
    .srcStage = Stage::ComputeShader, .srcAccess = Access::ShaderWrite, .dstStage = Stage::VertexShader | Stage::IndirectArgs, .dstAccess = Access::ShaderRead | Access::IndirectArgs};

void ApplyPpwSettings(SplatFrame &frame, const SplatSettings &settings)
{
	if (settings.shLodPixels > 0.0f)
	{
		frame.shLodPixels = settings.shLodPixels;
	}
	// Preserve caller-specified custom alphaCullThreshold (e.g. unit tests) unless frame still holds the default 1/255.
	constexpr float kDefaultAlphaCull = 1.0f / 255.0f;
	if (std::abs(frame.alphaCullThreshold - kDefaultAlphaCull) <= 1e-6f)
	{
		frame.alphaCullThreshold = settings.alphaCullThreshold;
	}
	frame.ellipseTightness  = settings.ellipseTightness;
	frame.transmittanceStop = settings.transmittanceStop;
	if (settings.foveationEnabled)
	{
		frame.foveaCenter[0]   = settings.foveaCenter[0];
		frame.foveaCenter[1]   = settings.foveaCenter[1];
		frame.foveaInnerRadius = settings.foveaInnerRadius;
		frame.foveaOuterRadius = settings.foveaOuterRadius;
	}
	else
	{
		frame.foveaInnerRadius = 0.0f;
		frame.foveaOuterRadius = 0.0f;
	}
	frame.foveationFlags = settings.foveationVis ? kFoveationFlagVisOverlay : 0u;
}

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

Result<void> SplatRenderer::CheckGroupSize(const Limits &limits)
{
	if (limits.maxThreadsPerGroup < kGroupThreads || limits.maxGroupSize[0] < kGroupThreads || limits.maxGroupSize[1] < kGroupRows)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported,
		                             std::format("splat renderer: the compute passes need groups of {0}x1 and {1}x{1} threads, but the device allows {2} threads in a group, at most {3}x{4}",
		                                         kGroupThreads, kGroupRows, limits.maxThreadsPerGroup, limits.maxGroupSize[0], limits.maxGroupSize[1])});
	}
	return {};
}

Result<SplatRenderer> SplatRenderer::Create(Device &device, uint32_t maxSplats, Format colorFormat)
{
	if (const Result<void> fits = CheckGroupSize(device.capabilities().limits); !fits)
	{
		return std::unexpected(fits.error());
	}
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

	const ComputeRasterSettings computeSettings{.hdrOutput = false};
	Result<rojo::ComputeRaster> compute = rojo::ComputeRaster::Create(device, colorFormat, maxSplats, computeSettings);
	if (!compute)
	{
		transmittance->Destroy(device);
		raster->Destroy(device);
		sorter->Destroy(device);
		precompute->Destroy(device);
		return std::unexpected(compute.error());
	}

	SplatRenderer renderer;
	renderer.m_compute          = *compute;
	renderer.m_transmittance    = *transmittance;
	renderer.m_precompute       = *precompute;
	renderer.m_sorter           = *sorter;
	renderer.m_raster           = *raster;
	renderer.m_maxSplats        = maxSplats;
	renderer.m_hdrComputeOutput = computeSettings.hdrOutput;
	return renderer;
}

void SplatRenderer::Destroy(Device &device)
{
	m_cpu.Destroy(device);
	m_compute.Destroy(device);
	m_transmittance.Destroy(device);
	m_raster.Destroy(device);
	m_sorter.Destroy(device);
	m_precompute.Destroy(device);
	for (Fence fence : {m_computeDone, m_graphicsDone})
	{
		if (fence.bits != 0)
		{
			device.destroy(fence);
		}
	}
}

Result<void> SplatRenderer::AddSecondSlot(Device &device)
{
	Result<void> added = m_precompute.AddSlot(device);
	if (added)
	{
		added = m_transmittance.AddSlot(device);
	}
	Result<Fence> computeDone  = added ? device.createFence(0, "splat compute done") : std::unexpected(added.error());
	Result<Fence> graphicsDone = computeDone ? device.createFence(0, "splat draw done") : std::unexpected(computeDone.error());
	if (!graphicsDone)
	{
		if (computeDone)
		{
			device.destroy(*computeDone);
		}
		m_transmittance.RemoveSlot(device);
		m_precompute.RemoveSlot(device);
		return std::unexpected(graphicsDone.error());
	}
	m_computeDone  = *computeDone;
	m_graphicsDone = *graphicsDone;
	return {};
}

Result<void> SplatRenderer::Resize(Device &device, Extent2D extent, const SplatSettings &settings, const SplatPositions *positions)
{
	// The compute rasterizer sorts by itself; recreate cleanly only if SDR/HDR output format toggles.
	if (settings.technique == SplatTechnique::ComputeRaster)
	{
		if (settings.hdrComputeOutput != m_hdrComputeOutput)
		{
			const ComputeRasterSettings computeSettings{.hdrOutput = settings.hdrComputeOutput};
			const Format                targetFormat = device.capabilities().sdrSwapchainFormat;
			Result<rojo::ComputeRaster> replacement  = rojo::ComputeRaster::Create(device, targetFormat, m_maxSplats, computeSettings);
			if (!replacement)
			{
				return std::unexpected(replacement.error());
			}
			Result<void> resized = replacement->Resize(device, extent);
			if (!resized)
			{
				replacement->Destroy(device);
				return resized;
			}
			m_compute.Destroy(device);
			m_compute          = *replacement;
			m_hdrComputeOutput = settings.hdrComputeOutput;
			return {};
		}
		return m_compute.Resize(device, extent);
	}

	if (settings.sort == SortDevice::Cpu && !m_cpu.Created())
	{
		if (!positions || positions->size() > m_maxSplats)
		{
			return std::unexpected(Error{ErrorCategory::Unsupported, "splat renderer: the CPU sort needs the positions of at most maxSplats splats"});
		}
		Result<CpuSort> cpu = CpuSort::Create(device, *positions);
		if (!cpu)
		{
			return std::unexpected(cpu.error());
		}
		m_cpu = *std::move(cpu);
	}

	// What can fail is made before anything is replaced
	std::optional<RadixSorter> replacement;
	if (settings.sort == SortDevice::Gpu && (settings.sortMethod != m_sortMethod || settings.sortVariant != m_sortVariant))
	{
		Result<RadixSorter> sorter = RadixSorter::Create(device, m_maxSplats, settings.sortMethod, settings.sortVariant);
		if (!sorter)
		{
			return std::unexpected(sorter.error());
		}
		replacement = *sorter;
	}

	const bool hasSecondSlot = m_computeDone.bits != 0;
	if (settings.UsesComputeQueue() || hasSecondSlot)
	{
		RadixSorter &sorter = replacement ? *replacement : m_sorter;
		Result<void> added  = sorter.AddSlot(device);
		if (added && !hasSecondSlot)
		{
			added = AddSecondSlot(device);
		}
		if (!added)
		{
			if (replacement)
			{
				replacement->Destroy(device);
			}
			else if (!hasSecondSlot)
			{
				m_sorter.RemoveSlot(device);
			}
			return added;
		}
	}

	if (replacement)
	{
		m_sorter.Destroy(device);        // Frames in flight keep it until they finish
		m_sorter      = *replacement;
		m_sortMethod  = settings.sortMethod;
		m_sortVariant = settings.sortVariant;
		m_last.reset();        // The new sorter's buffers hold nothing
	}

	if (settings.technique == SplatTechnique::TransmittanceCulling)
	{
		const bool tbdrOnly = settings.tbdrSinglePass && !settings.demoOccluder;
		return m_transmittance.Resize(device, extent, tbdrOnly);
	}
	return {};
}

bool SplatRenderer::LastResultFits(const SplatInputs &inputs, const SplatFrame &frame) const
{
	// The records are in clip space for a target size, the sort and the draw arguments are for a technique, and
	// other splats mean another scene
	return m_last && m_last->technique == m_settings.technique && m_last->viewport[0] == frame.viewport[0] &&
	       m_last->viewport[1] == frame.viewport[1] && m_last->positions.lo == inputs.positions.lo && m_last->positions.hi == inputs.positions.hi && m_last->count == inputs.count;
}

void SplatRenderer::SetSlot(uint32_t slot)
{
	m_precompute.SetSlot(slot);
	m_sorter.SetSlot(slot);
	m_transmittance.SetSlot(slot);
}

void SplatRenderer::Prepare(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, const SplatSettings &settings)
{
	m_settings = settings;
	m_join     = m_settings.UsesComputeQueue();
	if (m_settings.technique == SplatTechnique::ComputeRaster)
	{
		m_inputs = inputs;
		m_frame  = frame;
		ApplyPpwSettings(m_frame, m_settings);
		m_cpu.Invalidate();
		m_last.reset();
		return;
	}
	assert(!m_join || m_computeDone.bits != 0);

	if (m_join && LastResultFits(inputs, frame))
	{
		// This frame's work goes to the other slot, once the draws of the frame before are done with it
		const uint32_t drawn = m_latest;
		m_latest             = 1 - drawn;
		SetSlot(m_latest);
		CommandList compute = device.acquireCommandList(QueueType::Compute, "splat compute");
		Record(device, compute, inputs, frame, true);
		compute.end();
		device.queue(QueueType::Compute).submit(std::array{compute}, std::array{FenceValue{m_graphicsDone, m_graphicsValue}}, std::array{FenceValue{m_computeDone, ++m_computeValue}});
		SetSlot(drawn);
	}
	else
	{
		m_latest = 0;
		SetSlot(0);
		Record(device, list, inputs, frame, false);
	}

	// Only what was prepared with the compute queue in use is followed by the signal that the next such frame
	// waits for
	m_last.reset();
	if (m_join)
	{
		m_last = LastResult{m_settings.technique, {frame.viewport[0], frame.viewport[1]}, inputs.positions, inputs.count};
	}
}

void SplatRenderer::JoinCompute(Device &device)
{
	if (!m_join)
	{
		return;
	}
	m_join = false;
	device.queue(QueueType::Graphics).submit({}, std::array{FenceValue{m_computeDone, m_computeValue}}, std::array{FenceValue{m_graphicsDone, ++m_graphicsValue}});
}

void SplatRenderer::Record(Device &device, CommandList &list, const SplatInputs &inputs, const SplatFrame &frame, bool computeQueue)
{
	const bool cpu = m_settings.sort == SortDevice::Cpu;
	// Also what orders a copy of a new CPU order after the earlier frames' reads of the old one
	list.barrier(std::array{computeQueue ? kComputeFrameStart : kFrameStart});
	SplatFrame precomputeFrame = frame;
	ApplyPpwSettings(precomputeFrame, m_settings);
	list.beginScope("precompute");
	m_precompute.Record(device, list, inputs, precomputeFrame, m_sorter.Pairs(), m_sorter.Count(), cpu);
	list.endScope();
	list.barrier(std::array{kPrecomputeToSort});
	if (cpu)
	{
		math::mat4 view;
		std::memcpy(&view[0][0], frame.view, sizeof(frame.view));
		assert(m_cpu.Created());
		m_cpu.Record(device, list, view, m_settings.waitForSort);
	}
	else
	{
		list.beginScope("sort");
		m_sorter.Record(device, list);
		list.endScope();
		m_cpu.Invalidate();
	}
	if (m_settings.technique == SplatTechnique::TransmittanceCulling)
	{
		m_transmittance.WriteDrawArgs(device, list, m_sorter.Count(), m_settings.transmittance.chunkCount);
	}
	// A compute list's results reach the draws through the fence that JoinCompute waits for
	if (!computeQueue)
	{
		list.barrier(std::array{kSortToDraw});
	}
}

void SplatRenderer::Rasterize(Device &device, CommandList &list)
{
	if (m_settings.technique == SplatTechnique::ComputeRaster)
	{
		m_compute.Rasterize(device, list, m_inputs, m_frame, m_depthInput);
	}
	else if (m_settings.technique == SplatTechnique::TransmittanceCulling)
	{
		list.beginScope("transmittance culling");
		m_transmittance.Rasterize(device, list, SortedValues(), m_precompute.RasterSplats(), m_sorter.Count(), m_settings.transmittance.saturationThreshold);
		list.endScope();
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
	m_raster.Draw(device, list, SortedValues(), m_precompute.RasterSplats(), m_precompute.DrawArgs());
}

bool SplatRenderer::CanDrawTbdrSinglePass() const
{
	return m_transmittance.CanDrawTbdrSinglePass();
}

void SplatRenderer::DrawTbdrSinglePass(Device &device, CommandList &list, Texture target, Extent2D extent)
{
	list.beginScope("transmittance tbdr");
	m_transmittance.DrawTbdrSinglePass(device, list, target, extent, SortedValues(), m_precompute.RasterSplats(),
	                                   m_sorter.Count(), m_settings.transmittance.saturationThreshold);
	list.endScope();
}

GpuMemoryStats SplatRenderer::GpuMemoryUsage() const
{
	return {
	    .precomputeBytes    = m_precompute.GpuMemoryBytes(),
	    .sortBytes          = m_sorter.GpuMemoryBytes(),
	    .rasterBytes        = m_raster.GpuMemoryBytes() + m_transmittance.GpuMemoryBytes(),
	    .computeRasterBytes = m_compute.GpuMemoryBytes(),
	    .cpuSortBytes       = m_cpu.GpuMemoryBytes(),
	};
}

}        // namespace msplat::rojo
