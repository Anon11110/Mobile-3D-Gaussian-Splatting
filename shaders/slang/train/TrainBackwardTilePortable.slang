// Differentiable 16x8 tile backward rasterizer — portable TGSM reduction fallback (zero wave ops, <= 16 KB TGSM).
// Owned by Track 1 (train-kernels-author). Wave 0 stub preserving exact entry name & root ABI.

import RojoRHI;
import TrainTypes;

groupshared float sPortableRed[TRAIN_TILE_THREADS][GRAD2D_STRIDE];

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainBackwardTilePortable(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    TrainBackwardTileRoot root = rojoRHI::root<TrainBackwardTileRoot>();
    uint4 args = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * args.x + group.x;
    if (rank >= args.w)
    {
        return;
    }
    sPortableRed[lid][0] = 0.0;
    GroupMemoryBarrierWithGroupSync();
    if (lid == 0u && sPortableRed[0][0] != 0.0)
    {
        rojoRHI::atomicAdd(root.grad2D, GRAD2D_TILE_HITS, 0u);
    }
}
