// Fused photometric loss (L1 + L2 + 3x3 separable Gaussian SSIM with TGSM halo) and scalar loss reduction.
// Owned by Track 2 (train-optim-author). Wave 0 stub preserving exact entry names & root ABI.

import RojoRHI;
import TrainTypes;

[shader("compute")]
[numthreads(TRAIN_LOSS_TILE_W, TRAIN_LOSS_TILE_H, 1)]
void trainLossTile(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint lid : SV_GroupIndex)
{
    TrainLossRoot root = rojoRHI::root<TrainLossRoot>();
    if (dispatchThreadId.x < root.width && dispatchThreadId.y < root.height)
    {
        uint px = dispatchThreadId.y * root.width + dispatchThreadId.x;
        rojoRHI::store<float4>(root.dL_dPixels, px, float4(0.0, 0.0, 0.0, 0.0));
    }
    if (lid == 0u)
    {
        uint tilesX = (root.width + TRAIN_LOSS_TILE_W - 1u) / TRAIN_LOSS_TILE_W;
        uint tileId = groupId.y * tilesX + groupId.x;
        if (tileId < root.tileCount)
        {
            rojoRHI::store<float4>(root.tileLoss, tileId, float4(0.0, 0.0, 0.0, 0.0));
        }
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainLossReduce(uint lid : SV_GroupIndex)
{
    TrainLossRoot root = rojoRHI::root<TrainLossRoot>();
    if (lid == 0u)
    {
        rojoRHI::store<float4>(root.totalLoss, 0, float4(0.0, 0.0, 0.0, 0.0));
    }
}
