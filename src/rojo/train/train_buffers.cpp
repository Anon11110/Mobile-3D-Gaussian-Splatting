#include "train_buffers.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <format>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr uint32_t TilesX(uint32_t width)
{
	return (width + kTrainSuperTileWidth - 1u) / kTrainSuperTileWidth;
}

constexpr uint32_t TilesY(uint32_t height)
{
	return (height + kTrainSuperTileHeight - 1u) / kTrainSuperTileHeight;
}

Result<void> CreateBuf(Device &device, Buffer &out, uint64_t &bytesAccum, const BufferDesc &desc)
{
	Result<Buffer> created = device.createBuffer(desc);
	if (!created)
	{
		return std::unexpected(created.error());
	}
	out = *created;
	bytesAccum += desc.size;
	return {};
}

template <class Handle>
void DestroyIfMade(Device &device, Handle &handle)
{
	if (handle.bits != 0)
	{
		device.destroy(handle);
		handle = {};
	}
}

constexpr GlobalBarrier kCopyToCompute{
    .srcStage  = Stage::Copy,
    .srcAccess = Access::CopyWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite};

constexpr GlobalBarrier kComputeToCopy{
    .srcStage  = Stage::ComputeShader | Stage::Copy,
    .srcAccess = Access::ShaderWrite | Access::CopyWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead | Access::CopyWrite};

}        // namespace

Result<TrainBuffers> TrainBuffers::Create(Device &device, const TrainBufferConfig &config)
{
	if (config.maxSplats == 0 || config.width == 0 || config.height == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "TrainBuffers::Create: maxSplats, width, and height must be non-zero"});
	}

	const Limits  &limits         = device.capabilities().limits;
	const uint64_t maxBufferBytes = std::min(limits.maxAddrOffset, limits.maxBufferSize);
	const uint64_t maxShSplats    = maxBufferBytes / (kShRestStride * sizeof(float));
	if (config.maxSplats > maxShSplats)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported,
		                             std::format("TrainBuffers::Create: maxSplats {} exceeds device buffer limit {}", config.maxSplats, maxShSplats)});
	}

	TrainBuffers buffers;
	buffers.m_maxSplats = config.maxSplats;

	const auto fail = [&](const Error &error) -> Result<TrainBuffers> {
		buffers.Destroy(device);
		return std::unexpected(error);
	};

	const uint64_t n = config.maxSplats;
	Result<void>   r = CreateBuf(device, buffers.m_posOpacity, buffers.m_splatBytes,
	                             {.size = n * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train posOpacity"});
	if (r)
	{
		r = CreateBuf(device, buffers.m_logScale, buffers.m_splatBytes,
		              {.size = n * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train logScale"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_quat, buffers.m_splatBytes,
		              {.size = n * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train quat"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_shDC, buffers.m_splatBytes,
		              {.size = n * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train shDC"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_shRest, buffers.m_splatBytes,
		              {.size = n * kShRestStride * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train shRest"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_adamGeom, buffers.m_splatBytes,
		              {.size = n * kAdamGeomWords * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train adamGeom"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_adamShDC, buffers.m_splatBytes,
		              {.size = n * 2 * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train adamShDC"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_adamShRest, buffers.m_splatBytes,
		              {.size = n * kAdamShRestUint2s * 2 * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train adamShRest"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_gaussians, buffers.m_splatBytes,
		              {.size = n * sizeof(TrainGaussian2D), .usage = BufferUsage::ShaderWrite, .label = "train gaussians2D"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_grad2D, buffers.m_splatBytes,
		              {.size = n * kGrad2DStride * sizeof(int32_t), .usage = BufferUsage::ShaderWrite, .label = "train grad2D"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_densifyStats, buffers.m_splatBytes,
		              {.size = n * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train densifyStats"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_activeCount, buffers.m_splatBytes,
		              {.size = 4 * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train activeCount"});
	}
	if (r && config.enableDebugGrads)
	{
		r = CreateBuf(device, buffers.m_debugGrads, buffers.m_splatBytes,
		              {.size = n * sizeof(TrainParamGrad), .usage = BufferUsage::ShaderWrite, .label = "train debugGrads"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_instanceCounter, buffers.m_splatBytes,
		              {.size = sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train instanceCounter"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_instanceArgs, buffers.m_splatBytes,
		              {.size = 4 * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "train instanceArgs"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_scheduleHist, buffers.m_splatBytes,
		              {.size = kScheduleBins * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train scheduleHist"});
	}
	if (r)
	{
		r = CreateBuf(device, buffers.m_tileArgs, buffers.m_splatBytes,
		              {.size = 4 * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite | BufferUsage::IndirectArgs, .label = "train tileArgs"});
	}
	if (!r)
	{
		return fail(r.error());
	}

	const uint32_t tilesPerSplat = config.tilesPerSplat > 0u ? config.tilesPerSplat : 6u;
	const uint64_t sorterMax     = RadixSorter::MaxElements(limits);
	const uint64_t dispatchMax   = uint64_t(limits.maxDispatchGroups) * kTrainGroupSize;
	const uint64_t hardCap       = std::min<uint64_t>({sorterMax, dispatchMax, kTrainInstanceLimit, config.maxTileInstances});
	const uint64_t initTiles     = uint64_t(TilesX(config.width)) * TilesY(config.height);
	const uint64_t minHeadroom   = std::min<uint64_t>(initTiles * 8u, 65536u);
	const uint64_t wanted        = std::max<uint64_t>({n * tilesPerSplat, minHeadroom, 1u});
	const auto     cap           = static_cast<uint32_t>(std::min(wanted, std::max<uint64_t>(hardCap, 1u)));

	const bool useWaveSort = device.capabilities().waveOps && !config.forcePortableSort;
	const auto sortMethod  = useWaveSort ? RadixSorter::SortMethod::IntegratedScan : RadixSorter::SortMethod::Prescan;
	const auto sortVariant = useWaveSort ? RadixSorter::ShaderVariant::SubgroupOptimized : RadixSorter::ShaderVariant::Portable;

	Result<RadixSorter> sorter = RadixSorter::Create(device, cap, sortMethod, sortVariant, false);
	if (!sorter)
	{
		return fail(sorter.error());
	}
	buffers.m_sorter               = *sorter;
	buffers.m_tileInstanceCapacity = cap;
	buffers.m_useWaveSort          = useWaveSort;

	if (Result<void> targetRes = buffers.ResizeTarget(device, config.width, config.height); !targetRes)
	{
		return fail(targetRes.error());
	}

	return buffers;
}

void TrainBuffers::DestroyTargetBuffers(Device &device)
{
	DestroyIfMade(device, m_tileRanges);
	DestroyIfMade(device, m_tileOrder);
	DestroyIfMade(device, m_outColor);
	DestroyIfMade(device, m_dL_dPixels);
	DestroyIfMade(device, m_pixelLastContrib);
	m_width       = 0;
	m_height      = 0;
	m_maxPixels   = 0;
	m_maxTiles    = 0;
	m_targetBytes = 0;
}

void TrainBuffers::Destroy(Device &device)
{
	DestroyTargetBuffers(device);
	m_sorter.Destroy(device);
	m_sorter               = {};
	m_tileInstanceCapacity = 0;
	m_useWaveSort          = false;

	for (Buffer *buf : {&m_posOpacity, &m_logScale, &m_quat, &m_shDC, &m_shRest,
	                    &m_adamGeom, &m_adamShDC, &m_adamShRest,
	                    &m_gaussians, &m_grad2D, &m_densifyStats, &m_activeCount, &m_debugGrads,
	                    &m_instanceCounter, &m_instanceArgs, &m_scheduleHist, &m_tileArgs})
	{
		DestroyIfMade(device, *buf);
	}
	m_maxSplats    = 0;
	m_activeSplats = 0;
	m_splatBytes   = 0;
}

Result<void> TrainBuffers::ResizeTarget(Device &device, uint32_t width, uint32_t height)
{
	if (width == 0 || height == 0)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, "TrainBuffers::ResizeTarget: width and height must be non-zero"});
	}

	const uint32_t pixels = width * height;
	const uint32_t tiles  = TilesX(width) * TilesY(height);
	if (pixels <= m_maxPixels && tiles <= m_maxTiles && m_outColor.bits != 0)
	{
		m_width  = width;
		m_height = height;
		return {};
	}

	DestroyTargetBuffers(device);
	const auto fail = [&](const Error &error) -> Result<void> {
		DestroyTargetBuffers(device);
		return std::unexpected(error);
	};

	uint64_t     bytes = 0;
	Result<void> r     = CreateBuf(device, m_tileRanges, bytes,
	                               {.size = uint64_t(tiles) * 2 * sizeof(int32_t), .usage = BufferUsage::ShaderWrite, .label = "train tileRanges"});
	if (r)
	{
		r = CreateBuf(device, m_tileOrder, bytes,
		              {.size = uint64_t(tiles) * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train tileOrder"});
	}
	if (r)
	{
		r = CreateBuf(device, m_outColor, bytes,
		              {.size = uint64_t(pixels) * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train outColor"});
	}
	if (r)
	{
		r = CreateBuf(device, m_dL_dPixels, bytes,
		              {.size = uint64_t(pixels) * 4 * sizeof(float), .usage = BufferUsage::ShaderWrite, .label = "train dL_dPixels"});
	}
	if (r)
	{
		r = CreateBuf(device, m_pixelLastContrib, bytes,
		              {.size = uint64_t(pixels) * sizeof(uint32_t), .usage = BufferUsage::ShaderWrite, .label = "train pixelLastContrib"});
	}
	if (!r)
	{
		return fail(r.error());
	}

	m_width       = width;
	m_height      = height;
	m_maxPixels   = pixels;
	m_maxTiles    = tiles;
	m_targetBytes = bytes;
	return {};
}

void TrainBuffers::ZeroAdamMoments(CommandList &list)
{
	if (m_maxSplats == 0)
	{
		return;
	}
	const uint64_t n = m_maxSplats;
	list.fillBuffer(m_adamGeom, 0, n * kAdamGeomWords * sizeof(uint32_t), 0);
	list.fillBuffer(m_adamShDC, 0, n * 2 * sizeof(uint32_t), 0);
	list.fillBuffer(m_adamShRest, 0, n * kAdamShRestUint2s * 2 * sizeof(uint32_t), 0);
}

void TrainBuffers::ZeroDensifyStats(CommandList &list)
{
	if (m_maxSplats == 0)
	{
		return;
	}
	list.fillBuffer(m_densifyStats, 0, uint64_t(m_maxSplats) * 4 * sizeof(float), 0);
}

Result<void> TrainBuffers::UploadInitialSplats(Device &device, const TrainInitData &init)
{
	if (init.count > m_maxSplats)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported,
		                             std::format("TrainBuffers::UploadInitialSplats: count {} exceeds maxSplats {}", init.count, m_maxSplats)});
	}

	const uint64_t n         = init.count;
	const uint64_t vec4Bytes = n * 4 * sizeof(float);
	const uint64_t shBytes   = n * kShRestStride * sizeof(float);
	const bool     hasShRest = !init.shRest.empty();

	if (n > 0)
	{
		if (init.posOpacity.size() < n * 4 || init.logScale.size() < n * 4 ||
		    init.quat.size() < n * 4 || init.shDC.size() < n * 4)
		{
			return std::unexpected(Error{ErrorCategory::Unsupported, "TrainBuffers::UploadInitialSplats: input parameter vector too small"});
		}
		if (hasShRest && init.shRest.size() < n * kShRestStride)
		{
			return std::unexpected(Error{ErrorCategory::Unsupported, "TrainBuffers::UploadInitialSplats: shRest vector too small"});
		}
	}

	// Single contiguous upload staging buffer for all parameter groups + activeCount uint4.
	const uint64_t countOffset = 0;
	const uint64_t posOffset   = 16;
	const uint64_t scaleOffset = posOffset + vec4Bytes;
	const uint64_t quatOffset  = scaleOffset + vec4Bytes;
	const uint64_t dcOffset    = quatOffset + vec4Bytes;
	const uint64_t shOffset    = dcOffset + vec4Bytes;
	const uint64_t totalBytes  = shOffset + (hasShRest ? shBytes : 0);

	Result<Buffer> staging = device.createBuffer({.size = totalBytes, .memory = Memory::Upload, .label = "train upload staging"});
	if (!staging)
	{
		return std::unexpected(staging.error());
	}
	Result<Fence> fence = device.createFence(0, "train upload fence");
	if (!fence)
	{
		device.destroy(*staging);
		return std::unexpected(fence.error());
	}

	auto                         *dst = static_cast<std::byte *>(device.cpuPointer(*staging));
	const std::array<uint32_t, 4> activeWords{init.count, 0u, init.count, 0u};
	std::memcpy(dst + countOffset, activeWords.data(), sizeof(activeWords));
	if (n > 0)
	{
		std::memcpy(dst + posOffset, init.posOpacity.data(), vec4Bytes);
		std::memcpy(dst + scaleOffset, init.logScale.data(), vec4Bytes);
		std::memcpy(dst + quatOffset, init.quat.data(), vec4Bytes);
		std::memcpy(dst + dcOffset, init.shDC.data(), vec4Bytes);
		if (hasShRest)
		{
			std::memcpy(dst + shOffset, init.shRest.data(), shBytes);
		}
	}

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "train upload");
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(*staging, countOffset, m_activeCount, 0, sizeof(activeWords));
	if (n > 0)
	{
		list.copyBuffer(*staging, posOffset, m_posOpacity, 0, vec4Bytes);
		list.copyBuffer(*staging, scaleOffset, m_logScale, 0, vec4Bytes);
		list.copyBuffer(*staging, quatOffset, m_quat, 0, vec4Bytes);
		list.copyBuffer(*staging, dcOffset, m_shDC, 0, vec4Bytes);
		if (hasShRest)
		{
			list.copyBuffer(*staging, shOffset, m_shRest, 0, shBytes);
		}
		else
		{
			list.fillBuffer(m_shRest, 0, shBytes, 0);
		}
	}
	ZeroAdamMoments(list);
	ZeroDensifyStats(list);
	list.fillBuffer(m_grad2D, 0, uint64_t(m_maxSplats) * kGrad2DStride * sizeof(int32_t), 0);
	if (m_debugGrads.bits != 0)
	{
		list.fillBuffer(m_debugGrads, 0, uint64_t(m_maxSplats) * sizeof(TrainParamGrad), 0);
	}
	list.barrier(std::array{kCopyToCompute});
	list.end();

	const std::array signal{FenceValue{*fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.endFrame();
	device.wait({*fence, 1}, UINT64_MAX);

	device.destroy(*fence);
	device.destroy(*staging);
	m_activeSplats = init.count;
	return {};
}

Result<void> TrainBuffers::ReadbackSplats(Device &device, TrainInitData &out) const
{
	const uint32_t n = m_activeSplats;
	out.count        = n;
	out.posOpacity.resize(size_t(n) * 4);
	out.logScale.resize(size_t(n) * 4);
	out.quat.resize(size_t(n) * 4);
	out.shDC.resize(size_t(n) * 4);
	out.shRest.resize(size_t(n) * kShRestStride);

	if (n == 0)
	{
		return {};
	}

	const uint64_t vec4Bytes   = uint64_t(n) * 4 * sizeof(float);
	const uint64_t shBytes     = uint64_t(n) * kShRestStride * sizeof(float);
	const uint64_t posOffset   = 0;
	const uint64_t scaleOffset = posOffset + vec4Bytes;
	const uint64_t quatOffset  = scaleOffset + vec4Bytes;
	const uint64_t dcOffset    = quatOffset + vec4Bytes;
	const uint64_t shOffset    = dcOffset + vec4Bytes;
	const uint64_t totalBytes  = shOffset + shBytes;

	Result<Buffer> readback = device.createBuffer({.size = totalBytes, .memory = Memory::Readback, .label = "train splats readback"});
	if (!readback)
	{
		return std::unexpected(readback.error());
	}
	Result<Fence> fence = device.createFence(0, "train readback fence");
	if (!fence)
	{
		device.destroy(*readback);
		return std::unexpected(fence.error());
	}

	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "train readback");
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(m_posOpacity, 0, *readback, posOffset, vec4Bytes);
	list.copyBuffer(m_logScale, 0, *readback, scaleOffset, vec4Bytes);
	list.copyBuffer(m_quat, 0, *readback, quatOffset, vec4Bytes);
	list.copyBuffer(m_shDC, 0, *readback, dcOffset, vec4Bytes);
	list.copyBuffer(m_shRest, 0, *readback, shOffset, shBytes);
	list.end();

	const std::array signal{FenceValue{*fence, 1}};
	device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
	device.endFrame();
	device.wait({*fence, 1}, UINT64_MAX);

	const auto *src = static_cast<const std::byte *>(device.cpuPointer(*readback));
	std::memcpy(out.posOpacity.data(), src + posOffset, vec4Bytes);
	std::memcpy(out.logScale.data(), src + scaleOffset, vec4Bytes);
	std::memcpy(out.quat.data(), src + quatOffset, vec4Bytes);
	std::memcpy(out.shDC.data(), src + dcOffset, vec4Bytes);
	std::memcpy(out.shRest.data(), src + shOffset, shBytes);

	device.destroy(*fence);
	device.destroy(*readback);
	return {};
}

}        // namespace msplat::rojo::train
