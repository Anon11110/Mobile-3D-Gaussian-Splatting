#pragma once

#include "train_buffers.h"
#include "train_types.h"
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

// GPU adaptive density control: consistency-weighted absGrad clone/split, multiplicative opacity decay,
// 3-pass 11+11+10-bit histogram quantile pruning, and zero-double-buffer in-place compaction.
// Owned by Track 2 (train-optim-author).
class TrainDensify
{
  public:
	static rojoRHI::Result<TrainDensify> Create(rojoRHI::Device &device, uint32_t maxSplats);
	void                                 Destroy(rojoRHI::Device &device);

	// Multiplicatively decays sigmoid(opacityLogit) *= decayFactor across all active splats.
	void RecordOpacityDecay(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	                        float decayFactor);

	// Runs clone/split -> hard & optimizer-guided quantile prune -> in-place compaction -> reset densifyStats,
	// and copies the updated uint4 activeCount to an internal readback buffer.
	void RecordDensifyAndPrune(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	                           const TrainDensifyParams &params);

	// Reads back the updated live splat count after the submitted densify CommandList finishes.
	uint32_t ReadUpdatedSplatCount(rojoRHI::Device &device) const;

	// Standalone FP16 Adam test dispatch (mode 0 = scalar, mode 1 = rgbSharedV) for test_train_optim.cpp.
	void RecordAdamTest(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainAdamTestRoot &root,
	                    rojoRHI::Buffer paramsBuf, rojoRHI::Buffer gradsBuf, rojoRHI::Buffer momentsBuf);

	uint64_t GpuMemoryBytes() const
	{
		return m_gpuBytes;
	}

  private:
	uint32_t m_maxSplats = 0;
	uint64_t m_gpuBytes  = 0;

	rojoRHI::Pipeline m_opacityDecay;
	rojoRHI::Pipeline m_classifyCloneSplit;
	rojoRHI::Pipeline m_executeCloneSplit;
	rojoRHI::Pipeline m_computePruneScores;
	rojoRHI::Pipeline m_quantileHistogram;
	rojoRHI::Pipeline m_quantileSelectBin;
	rojoRHI::Pipeline m_markPruneKeep;
	rojoRHI::Pipeline m_collectCompaction;
	rojoRHI::Pipeline m_executeCompaction;
	rojoRHI::Pipeline m_resetDensifyStats;
	rojoRHI::Pipeline m_adamTest;

	rojoRHI::Buffer m_pruneScores;
	rojoRHI::Buffer m_flagsBuf;
	rojoRHI::Buffer m_remapA;
	rojoRHI::Buffer m_remapB;
	rojoRHI::Buffer m_histogram;
	rojoRHI::Buffer m_countReadback;
};

}        // namespace msplat::rojo::train
