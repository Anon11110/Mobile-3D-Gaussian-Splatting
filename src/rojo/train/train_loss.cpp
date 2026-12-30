#include "train_loss.h"
#include "RojoShaders.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>

namespace msplat::rojo::train
{

using namespace rojoRHI;

namespace
{

constexpr GlobalBarrier kComputeToCompute{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::ComputeShader,
    .dstAccess = Access::ShaderRead | Access::ShaderWrite,
};

constexpr GlobalBarrier kComputeToCopy{
    .srcStage  = Stage::ComputeShader,
    .srcAccess = Access::ShaderWrite,
    .dstStage  = Stage::Copy,
    .dstAccess = Access::CopyRead,
};

uint32_t DivUp(uint32_t value, uint32_t divisor)
{
	return (value + divisor - 1u) / divisor;
}

ResourceAccess Declared(Buffer buffer, Access access)
{
	return {.buffer = buffer, .stage = Stage::ComputeShader, .access = access};
}

}        // namespace

Result<TrainLoss> TrainLoss::Create(Device &device, uint32_t maxWidth, uint32_t maxHeight)
{
	TrainLoss      loss;
	const uint32_t tilesX = DivUp(std::max(maxWidth, 1u), kTrainLossTileW);
	const uint32_t tilesY = DivUp(std::max(maxHeight, 1u), kTrainLossTileH);
	loss.m_maxTiles       = std::max(tilesX * tilesY, 1u);

	const uint64_t tileLossBytes  = uint64_t(loss.m_maxTiles) * 4u * sizeof(float);
	const uint64_t totalLossBytes = 4u * sizeof(float);

	auto fail = [&](Error err) -> Result<TrainLoss> {
		loss.Destroy(device);
		return std::unexpected(std::move(err));
	};

	if (auto buf = device.createBuffer({.size = tileLossBytes, .usage = BufferUsage::ShaderWrite, .label = "train-loss tileLoss"}))
	{
		loss.m_tileLoss = *buf;
		loss.m_gpuBytes += tileLossBytes;
	}
	else
	{
		return fail(buf.error());
	}

	if (auto buf = device.createBuffer({.size = totalLossBytes, .usage = BufferUsage::ShaderWrite, .label = "train-loss totalLoss"}))
	{
		loss.m_totalLoss = *buf;
		loss.m_gpuBytes += totalLossBytes;
	}
	else
	{
		return fail(buf.error());
	}

	for (uint32_t i = 0; i < kReadbackSlots; ++i)
	{
		if (auto buf = device.createBuffer({.size = totalLossBytes, .memory = Memory::Readback, .label = "train-loss readback"}))
		{
			loss.m_readbacks[i] = *buf;
			loss.m_gpuBytes += totalLossBytes;
		}
		else
		{
			return fail(buf.error());
		}
	}

	Result<ShaderLibrary> library = device.loadShaderLibrary(embedded::kTrainLossLibrary, "train-loss");
	if (!library)
	{
		return fail(library.error());
	}

	auto tilePipe   = device.createPipeline(ComputePipelineDesc{.compute = {*library, "trainLossTile"}, .label = "trainLossTile"});
	auto reducePipe = device.createPipeline(ComputePipelineDesc{.compute = {*library, "trainLossReduce"}, .label = "trainLossReduce"});
	device.destroy(*library);

	if (!tilePipe)
	{
		if (reducePipe)
		{
			device.destroy(*reducePipe);
		}
		return fail(tilePipe.error());
	}
	if (!reducePipe)
	{
		device.destroy(*tilePipe);
		return fail(reducePipe.error());
	}

	loss.m_lossTile   = *tilePipe;
	loss.m_lossReduce = *reducePipe;
	return loss;
}

void TrainLoss::Destroy(Device &device)
{
	for (Buffer *buf : {&m_tileLoss, &m_totalLoss})
	{
		if (buf->bits != 0)
		{
			device.destroy(*buf);
			*buf = {};
		}
	}
	for (Buffer &rb : m_readbacks)
	{
		if (rb.bits != 0)
		{
			device.destroy(rb);
			rb = {};
		}
	}
	for (Pipeline *pipe : {&m_lossTile, &m_lossReduce})
	{
		if (pipe->bits != 0)
		{
			device.destroy(*pipe);
			*pipe = {};
		}
	}
	m_maxTiles = 0;
	m_gpuBytes = 0;
}

void TrainLoss::Record(Device &device, CommandList &list, const TrainBuffers &buffers, Buffer gtBuffer,
                       uint64_t gtByteOffset, uint32_t width, uint32_t height, const TrainLossParams &params)
{
	Record(device, list, buffers.OutColor(), gtBuffer, gtByteOffset, buffers.DL_DPixels(), width, height, params);
}

void TrainLoss::Record(Device &device, CommandList &list, Buffer predColor, Buffer gtBuffer, uint64_t gtByteOffset,
                       Buffer dL_dPixels, uint32_t width, uint32_t height, const TrainLossParams &params)
{
	if (width == 0 || height == 0)
	{
		return;
	}

	const uint32_t tilesX    = DivUp(width, kTrainLossTileW);
	const uint32_t tilesY    = DivUp(height, kTrainLossTileH);
	const uint32_t tileCount = tilesX * tilesY;
	assert(tileCount <= m_maxTiles && "TrainLoss: resolution exceeds maxWidth x maxHeight");

	const bool     useSsim   = params.enableSsim && (params.lambdaSsim != 0.0f);
	const bool     useL2     = params.enableL2 && (params.lambdaL2 != 0.0f);
	const uint32_t lossFlags = (useSsim ? kTrainLossFlagSsim : 0u) | (useL2 ? kTrainLossFlagL2 : 0u);

	TrainLossRoot root{};
	root.predColor     = device.address(predColor);
	root.gtImage       = device.address(gtBuffer, gtByteOffset);
	root.dL_dPixels    = device.address(dL_dPixels);
	root.tileLoss      = device.address(m_tileLoss);
	root.totalLoss     = device.address(m_totalLoss);
	root.width         = width;
	root.height        = height;
	root.tileCount     = std::min(tileCount, m_maxTiles);
	root.lossFlags     = lossFlags;
	root.lambdaL1      = params.lambdaL1;
	root.lambdaSsim    = useSsim ? params.lambdaSsim : 0.0f;
	root.lambdaL2      = useL2 ? params.lambdaL2 : 0.0f;
	root.invPixelCount = 1.0f / (static_cast<float>(width) * static_cast<float>(height));
	root.ssimC1        = params.ssimC1;
	root.ssimC2        = params.ssimC2;

	// Pass 1: Fused per-pixel L1 + L2 + 3x3 Gaussian SSIM gradient & per-tile scalar sums.
	const std::array tileAccess{
	    Declared(predColor, Access::ShaderRead),
	    Declared(gtBuffer, Access::ShaderRead),
	    Declared(dL_dPixels, Access::ShaderWrite),
	    Declared(m_tileLoss, Access::ShaderWrite),
	};
	list.declareAccess(tileAccess);
	list.setPipeline(m_lossTile);
	list.pushRoot(root);
	list.dispatch(tilesX, tilesY, 1);

	list.barrier(std::array{kComputeToCompute});

	// Pass 2: Single-workgroup (128 threads = kTrainTileThreads) reduction of per-tile float4 sums to m_totalLoss.
	// The shader strides across tileCount by TRAIN_TILE_THREADS so one group handles any resolution.
	const std::array reduceAccess{
	    Declared(m_tileLoss, Access::ShaderRead),
	    Declared(m_totalLoss, Access::ShaderWrite),
	};
	list.declareAccess(reduceAccess);
	list.setPipeline(m_lossReduce);
	list.pushRoot(root);
	list.dispatch(1, 1, 1);
}

void TrainLoss::RecordReadback(CommandList &list, uint32_t slot)
{
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(m_totalLoss, 0, m_readbacks[slot % kReadbackSlots], 0, 4u * sizeof(float));
}

TrainLossMetrics TrainLoss::ReadMetrics(Device &device, uint32_t slot) const
{
	const Buffer &rb = m_readbacks[slot % kReadbackSlots];
	if (rb.bits == 0)
	{
		return {};
	}
	float vals[4] = {};
	std::memcpy(vals, device.cpuPointer(rb), sizeof(vals));

	TrainLossMetrics m{};
	m.totalLoss = vals[0];
	m.l1Loss    = vals[1];
	m.ssimLoss  = vals[2];
	m.mse       = vals[3];
	m.psnr      = TrainLossMetrics::MseToPsnr(m.mse);
	return m;
}

}        // namespace msplat::rojo::train
