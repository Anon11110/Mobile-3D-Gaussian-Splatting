// Differentiable 16x8 tile backward rasterizer — WaveActiveSum accelerated path (Capabilities::waveOps == true).
// Separate file from TrainBackwardTilePortable.slang so non-wave devices never load GroupNonUniform capabilities.
// Owned by Track 1 (train-kernels-author). Wave 0 stub preserving exact entry name & root ABI.

import RojoRHI;
import TrainTypes;

groupshared float sWaveRed[4][GRAD2D_STRIDE];

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainBackwardTileWave(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    TrainBackwardTileRoot root = rojoRHI::root<TrainBackwardTileRoot>();
    uint4 args = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * args.x + group.x;
    if (rank >= args.w)
    {
        return;
    }

    // Minimal wave-op touch in uniform control flow to validate RojoRHI v1.5.0 WaveActiveSum packaging.
    float wSum = WaveActiveSum(float(lid == 0u ? 0.0 : 0.0));
    if (WaveIsFirstLane())
    {
        uint waveIdx = lid / max(WaveGetLaneCount(), 1u);
        if (waveIdx < 4u)
        {
            sWaveRed[waveIdx][0] = wSum;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid == 0u && sWaveRed[0][0] != 0.0)
    {
        rojoRHI::atomicAdd(root.grad2D, GRAD2D_TILE_HITS, 0u);
    }
}
