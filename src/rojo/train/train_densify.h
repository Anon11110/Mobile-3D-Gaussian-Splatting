#pragma once

#include "train_buffers.h"
#include "train_types.h"
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo::train
{

// Non-owning view of GPU splat & Adam buffers operated on by TrainDensify.
struct TrainDensifyBufferView
{
	rojoRHI::Buffer posOpacity;
	rojoRHI::Buffer logScale;
	rojoRHI::Buffer quat;
	rojoRHI::Buffer shDC;
	rojoRHI::Buffer shRest;
	rojoRHI::Buffer adamGeom;
	rojoRHI::Buffer adamShDC;
	rojoRHI::Buffer adamShRest;
	rojoRHI::Buffer densifyStats;
	rojoRHI::Buffer activeCount;
	uint32_t        activeSplats = 0;
	uint32_t        maxSplats    = 0;
};

// GPU adaptive density control: consistency-weighted absGrad clone/split, multiplicative opacity decay,
// 3-pass 11+11+10-bit histogram quantile pruning, and zero-double-buffer in-place compaction.
// Owned by Track 2 (train-optim-author).
class TrainDensify
{
  public:
	static constexpr uint32_t kHistogramBins   = 2048;
	static constexpr uint32_t kHistogramWords  = kHistogramBins + 16;
	static constexpr uint32_t kMetaPrefixIdx   = 2048;
	static constexpr uint32_t kMetaEligibleIdx = 2050;
	static constexpr uint32_t kMetaTargetIdx   = 2051;
	static constexpr uint32_t kMetaPostCount   = 2054;

	static rojoRHI::Result<TrainDensify> Create(rojoRHI::Device &device, uint32_t maxSplats);
	void                                 Destroy(rojoRHI::Device &device);

	// Multiplicatively decays sigmoid(opacityLogit) *= decayFactor across all active splats.
	void RecordOpacityDecay(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	                        float decayFactor);
	void RecordOpacityDecay(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainDensifyBufferView &view,
	                        float decayFactor);

	// Runs clone/split -> hard & optimizer-guided quantile prune -> in-place compaction -> reset densifyStats,
	// and copies the updated uint4 activeCount to an internal readback buffer.
	void RecordDensifyAndPrune(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers,
	                           const TrainDensifyParams &params);
	void RecordDensifyAndPrune(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainDensifyBufferView &view,
	                           const TrainDensifyParams &params);

	// Reads back the updated live splat count after the submitted densify CommandList finishes.
	uint32_t ReadUpdatedSplatCount(rojoRHI::Device &device) const;

	// Zero-VRAM GPU 24-bit Morton spatial reorder across all 8 splat & Adam buffers.
	// Reuses `sorter` (3-pass 24-bit sort) and `scratchGrad2D` (48 B/splat) and zeroes grad2D + densifyStats.
	// Skips cleanly when activeSplats < 64 or activeSplats > maxPairs.
	void RecordMortonReorder(rojoRHI::Device &device, rojoRHI::CommandList &list, TrainBuffers &buffers);
	void RecordMortonReorder(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainDensifyBufferView &view,
	                         RadixSorter &sorter, rojoRHI::Buffer scratchGrad2D, uint32_t maxPairs);

	// Standalone FP16 Adam test dispatch (0=scalar, 1=rgbSharedV, 2=opacityEntropyReg, 3=scaleReg, 4=quatRenorm).
	void RecordAdamTest(rojoRHI::Device &device, rojoRHI::CommandList &list, const TrainAdamTestRoot &root,
	                    rojoRHI::Buffer paramsBuf, rojoRHI::Buffer gradsBuf, rojoRHI::Buffer momentsBuf);

	rojoRHI::Buffer HistogramBuffer() const
	{
		return m_histogram;
	}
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
	rojoRHI::Pipeline m_mortonBounds;
	rojoRHI::Pipeline m_mortonKeys;
	rojoRHI::Pipeline m_mortonGather;
	rojoRHI::Pipeline m_mortonCopyBack;

	rojoRHI::Buffer m_pruneScores;
	rojoRHI::Buffer m_flagsBuf;
	rojoRHI::Buffer m_remapA;
	rojoRHI::Buffer m_remapB;
	rojoRHI::Buffer m_histogram;
	rojoRHI::Buffer m_countReadback;
};

}        // namespace msplat::rojo::train
