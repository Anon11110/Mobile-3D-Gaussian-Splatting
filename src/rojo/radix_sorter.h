#pragma once

#include <array>
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// GPU radix sort of (key, value) pairs: ascending by key and stable, 8 bits per pass.
// The element count is read from a GPU buffer, so an earlier pass can produce it.
class RadixSorter
{
  public:
	static rojoRHI::Result<RadixSorter> Create(rojoRHI::Device &device, uint32_t maxElements);
	void                                Destroy(rojoRHI::Device &device);

	// Inputs, written by shaders or copies before Record: uint2(key, value) pairs and one uint count.
	// The caller makes those writes visible to compute shader reads. The sort overwrites the pairs.
	// A later write into them also needs a barrier from ComputeShader to the writing stage.
	// A count above maxElements sorts the first maxElements pairs.
	rojoRHI::Buffer Pairs() const
	{
		return m_pairs[0];
	}
	rojoRHI::Buffer Count() const
	{
		return m_count;
	}
	// Output: the values in key order. Record ends without a barrier for them: the caller makes them
	// visible to the stages that read them, and orders the next Record after those reads.
	rojoRHI::Buffer SortedValues() const
	{
		return m_sortedValues;
	}

	// Records the sort on a graphics or compute list, outside a render pass.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list);

  private:
	// Creates every buffer and pipeline, stopping at the first failure.
	rojoRHI::Result<void> CreateResources(rojoRHI::Device &device);

	uint32_t                       m_maxElements = 0;
	std::array<rojoRHI::Buffer, 2> m_pairs;
	rojoRHI::Buffer                m_count;
	rojoRHI::Buffer                m_sortedValues;
	rojoRHI::Buffer                m_args;
	rojoRHI::Buffer                m_histograms;
	rojoRHI::Buffer                m_blockSums;
	rojoRHI::Pipeline              m_writeSortArgs;
	rojoRHI::Pipeline              m_histogram;
	rojoRHI::Pipeline              m_scanBlocks;
	rojoRHI::Pipeline              m_scanBlockSums;
	rojoRHI::Pipeline              m_addBlockOffsets;
	rojoRHI::Pipeline              m_scatterPairs;
	rojoRHI::Pipeline              m_scatterValues;
};

}        // namespace msplat::rojo
