// What RadixSort.slang and RadixSortWaves.slang share: the types and the scatter loop.
// C++ side: src/rojo/radix_sorter.cpp.
//
// The histogram is stored bin-major: [bin0: WG0..WGn | bin1: WG0..WGn | ... ].

#define WORKGROUP_SIZE 256
#define RADIX_SORT_BINS 256
#define MAX_SORT_WORKGROUPS 256
#define ELEMENTS_PER_THREAD 4
#define SCAN_BLOCK_SIZE (WORKGROUP_SIZE * ELEMENTS_PER_THREAD)
#define BIN_FLAGS_WORDS (WORKGROUP_SIZE / 32)

// Matches RadixSortRoot in C++. Each entry reads only the fields it needs.
struct RadixSortRoot
{
    rojoRHI::Addr args;       // One SortArgs
    rojoRHI::Addr count;      // One uint: the requested element count
    rojoRHI::Addr pairs;      // uint2(key, value), input of this pass
    rojoRHI::Addr output;     // uint2 pairs, or uint values in the last pass
    rojoRHI::Addr histograms;
    rojoRHI::Addr blockSums;
    uint shift;
    uint maxElements;
    uint pad0;
    uint pad1;
};

// Matches SortArgs in C++. Written by writeSortArgs, then also read as indirect dispatch arguments.
struct SortArgs
{
    uint numElements;
    uint numWorkgroups;
    uint numBlocksPerWorkgroup;
    uint numScanElements;
    uint numScanWorkgroups;
    uint pad0;
    uint pad1;
    uint pad2;
    // Byte 32: histogram and scatter dispatch
    uint sortGroupsX;
    uint sortGroupsY;
    uint sortGroupsZ;
    // Byte 44: scanBlocks and addBlockOffsets dispatch
    uint scanGroupsX;
    uint scanGroupsY;
    uint scanGroupsZ;
};

// ---- Scatter ----

groupshared uint localOffsets[RADIX_SORT_BINS];
groupshared Atomic<uint> binFlags[RADIX_SORT_BINS * BIN_FLAGS_WORDS];

// Moves each element to its place for this digit, one block of 256 at a time to stay stable.
// localOffsets holds where this workgroup's elements of each digit start. The order within a digit comes
// from the thread index alone.
void scatterBlocks(uint lid, uint wid, RadixSortRoot root, SortArgs args, bool valuesOnly)
{
    const uint flagsBin = lid / 32;
    const uint flagsBit = 1u << (lid % 32);

    for (uint index = 0; index < args.numBlocksPerWorkgroup; index++)
    {
        const uint elementId = wid * args.numBlocksPerWorkgroup * WORKGROUP_SIZE + index * WORKGROUP_SIZE + lid;

        [unroll]
        for (int i = 0; i < BIN_FLAGS_WORDS; i++)
        {
            binFlags[lid * BIN_FLAGS_WORDS + i].store(0U);
        }
        GroupMemoryBarrierWithGroupSync();

        uint2 pair = uint2(0, 0);
        uint binID = 0;

        if (elementId < args.numElements)
        {
            pair = rojoRHI::load<uint2>(root.pairs, elementId);
            binID = (pair.x >> root.shift) & (RADIX_SORT_BINS - 1);
            binFlags[binID * BIN_FLAGS_WORDS + flagsBin].or(flagsBit);
        }
        GroupMemoryBarrierWithGroupSync();

        if (elementId < args.numElements)
        {
            // Rank among the earlier elements of this block with the same digit
            uint prefix = 0;
            for (uint i = 0; i < BIN_FLAGS_WORDS; i++)
            {
                const uint bits = binFlags[binID * BIN_FLAGS_WORDS + i].load();
                const uint fullCount = countbits(bits);
                const uint partialCount = countbits(bits & (flagsBit - 1));
                prefix += (i < flagsBin) ? fullCount : 0U;
                prefix += (i == flagsBin) ? partialCount : 0U;
            }

            const uint outputIdx = localOffsets[binID] + prefix;
            if (valuesOnly)
            {
                rojoRHI::store<uint>(root.output, outputIdx, pair.y);
            }
            else
            {
                rojoRHI::store<uint2>(root.output, outputIdx, pair);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Thread `lid` advances the offset of bin `lid` for the next block
        uint count = 0;
        for (uint k = 0; k < BIN_FLAGS_WORDS; k++)
        {
            count += countbits(binFlags[lid * BIN_FLAGS_WORDS + k].load());
        }
        localOffsets[lid] += count;
        GroupMemoryBarrierWithGroupSync();
    }
}
