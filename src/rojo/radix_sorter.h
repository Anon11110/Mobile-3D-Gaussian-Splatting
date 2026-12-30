#pragma once

#include <array>
#include <cstdint>
#include <rojoRHI/RHI.h>

namespace msplat::rojo
{

// GPU radix sort of (key, value) pairs: ascending by key and stable, 8 bits per pass.
// The element count is read from a GPU buffer, so an earlier pass can produce it.
// All methods and variants give the same result. All but the portable prescan use wave operations, which
// Capabilities::waveOps reports; Create fails with ErrorCategory::Unsupported, before it creates anything,
// on a device without them.
class RadixSorter
{
  public:
	enum class SortMethod
	{
		Prescan,              // The histogram is scanned in three dispatches of its own
		IntegratedScan        // The scatter turns the histogram into offsets itself, with wave operations
	};

	enum class ShaderVariant
	{
		Portable,                // Histogram and prefix scan without wave operations; IntegratedScan scatter still uses them
		SubgroupOptimized        // Histogram and prefix scan with wave operations
	};

	// Fails with ErrorCategory::Unsupported, before it creates anything, on a device without the wave operations
	// that CheckWaveOps asks for, or with more elements than MaxElements allows.
	static rojoRHI::Result<RadixSorter> Create(rojoRHI::Device &device, uint32_t maxElements,
	                                           SortMethod    method         = SortMethod::Prescan,
	                                           ShaderVariant variant        = ShaderVariant::Portable,
	                                           bool          allocateValues = true);
	// Only the portable prescan runs without wave operations.
	static rojoRHI::Result<void> CheckWaveOps(const rojoRHI::Capabilities &capabilities, SortMethod method,
	                                          ShaderVariant variant);
	void                         Destroy(rojoRHI::Device &device);

	// The most elements a sorter can have on a device with these limits: what one buffer holds and one address
	// reaches of the pairs, and what the shaders can count.
	static uint32_t MaxElements(const rojoRHI::Limits &limits);

	// A second Count and SortedValues, so that one set can be read while the next is sorted. SetSlot picks the
	// set that Count, SortedValues and Record use; it is 0 until then. AddSlot does nothing when there is one.
	// When it fails, nothing is added.
	rojoRHI::Result<void> AddSlot(rojoRHI::Device &device);
	void                  RemoveSlot(rojoRHI::Device &device);
	void                  SetSlot(uint32_t slot)
	{
		m_slot = slot;
	}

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
		return m_count[m_slot];
	}
	// Output of Record: the values in key order. Record ends without a barrier for them: the caller makes them
	// visible to the stages that read them, and orders the next Record after those reads.
	rojoRHI::Buffer SortedValues() const
	{
		return m_sortedValues[m_slot];
	}
	// Output of RecordPairs: the (key, value) pairs in key order (m_pairs[passes & 1]: Pairs() after an even
	// number of passes, or the second buffer after an odd number such as 3-pass 24-bit sort).
	rojoRHI::Buffer SortedPairs() const
	{
		return m_pairs[m_sortedPairIdx];
	}
	// Scratch pairs buffer unused after the last RecordPairs (available to alias compact post-sort outputs).
	rojoRHI::Buffer ScratchPairs() const
	{
		return m_pairs[m_sortedPairIdx ^ 1u];
	}
	// Total GPU buffer bytes currently allocated by this sorter across active slots.
	uint64_t GpuMemoryBytes() const
	{
		return m_baseBytes + m_slot1Bytes;
	}

	// Records the sort on a graphics or compute list, outside a render pass. It sorts by the low 8 * passes bits
	// of the keys, and by the whole key with 4 passes. `passes` is 1 to 4.
	void Record(rojoRHI::Device &device, rojoRHI::CommandList &list, uint32_t passes = 4);

	// As Record, keeping both keys and values in SortedPairs() on the final pass instead of scattering values only.
	void RecordPairs(rojoRHI::Device &device, rojoRHI::CommandList &list, uint32_t passes = 4);

  private:
	// Creates every buffer and pipeline, stopping at the first failure.
	rojoRHI::Result<void> CreateResources(rojoRHI::Device &device, bool allocateValues);
	void                  RecordInternal(rojoRHI::Device &device, rojoRHI::CommandList &list, uint32_t passes, bool keepPairs);

	uint32_t                       m_maxElements = 0;
	SortMethod                     m_method      = SortMethod::Prescan;
	ShaderVariant                  m_variant     = ShaderVariant::Portable;
	std::array<rojoRHI::Buffer, 2> m_pairs;
	std::array<rojoRHI::Buffer, 2> m_count;               // Per slot
	std::array<rojoRHI::Buffer, 2> m_sortedValues;        // Per slot
	uint32_t                       m_slot          = 0;
	uint32_t                       m_sortedPairIdx = 0;
	uint64_t                       m_baseBytes     = 0;
	uint64_t                       m_slot1Bytes    = 0;
	rojoRHI::Buffer                m_args;
	rojoRHI::Buffer                m_histograms;
	rojoRHI::Buffer                m_blockSums;
	rojoRHI::Pipeline              m_writeSortArgs;
	rojoRHI::Pipeline              m_histogram;
	// The three scan pipelines are null with an integrated scan.
	rojoRHI::Pipeline m_scanBlocks;
	rojoRHI::Pipeline m_scanBlockSums;
	rojoRHI::Pipeline m_addBlockOffsets;
	rojoRHI::Pipeline m_scatterPairs;
	rojoRHI::Pipeline m_scatterValues;
};

}        // namespace msplat::rojo
