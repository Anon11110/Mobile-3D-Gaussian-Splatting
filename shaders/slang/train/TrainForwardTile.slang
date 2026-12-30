// Differentiable 16x8 tile forward rasterizer (saving exact FP32 exitT and pixelLastContrib).
// Owned by Track 1 (train-kernels-author). Wave 0 stub preserving exact entry names & root ABI.

import RojoRHI;
import TrainTypes;

[shader("compute")]
[numthreads(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT, 1)]
void trainClearOutput(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainForwardRoot root = rojoRHI::root<TrainForwardRoot>();
    if (dispatchThreadId.x >= root.size.x || dispatchThreadId.y >= root.size.y)
    {
        return;
    }
    uint px = dispatchThreadId.y * root.size.x + dispatchThreadId.x;
    rojoRHI::store<float4>(root.outColor, px, float4(root.bgColor.xyz, 1.0));
    rojoRHI::store<uint>(root.pixelLastContrib, px, 0u);
}

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainForwardTile(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    TrainForwardRoot root = rojoRHI::root<TrainForwardRoot>();
    uint4 args = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * args.x + group.x;
    if (rank >= args.w)
    {
        return;
    }
    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tx = (tileId % root.tilesX) * TRAIN_TILE_WIDTH + (lid % TRAIN_TILE_WIDTH);
    uint ty = (tileId / root.tilesX) * TRAIN_TILE_HEIGHT + (lid / TRAIN_TILE_WIDTH);
    if (tx < root.size.x && ty < root.size.y)
    {
        uint px = ty * root.size.x + tx;
        rojoRHI::store<float4>(root.outColor, px, float4(root.bgColor.xyz, 1.0));
        rojoRHI::store<uint>(root.pixelLastContrib, px, 0u);
    }
}
