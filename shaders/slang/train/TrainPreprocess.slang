// Differentiable 3DGS preprocessing & tile-instance range building for msplat-train.
// Owned by Track 1 (train-kernels-author). Wave 0 stub preserving exact entry names & root ABI.

import RojoRHI;
import SplatProjection;
import TrainTypes;

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainPreprocess(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainPreprocessRoot root = rojoRHI::root<TrainPreprocessRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    TrainGaussian2D g = {};
    rojoRHI::store<TrainGaussian2D>(root.gaussians, dispatchThreadId.x, g);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void trainWriteInstanceArgs()
{
    TrainInstanceArgsRoot root = rojoRHI::root<TrainInstanceArgsRoot>();
    uint total = min(rojoRHI::load<uint>(root.counter, 0), root.capacity);
    rojoRHI::store<uint>(root.count, 0, total);
    uint groups = total > 0u ? (total - 1u) / TRAIN_GROUP_SIZE + 1u : 0u;
    rojoRHI::store<uint4>(root.groups, 0, uint4(groups, 1u, 1u, 0u));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainIdentifyRanges(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainRangesRoot root = rojoRHI::root<TrainRangesRoot>();
    uint total = rojoRHI::load<uint>(root.count, 0);
    uint i = dispatchThreadId.x;
    if (i >= total)
    {
        return;
    }
    uint2 pair = rojoRHI::load<uint2>(root.sortedPairs, i);
    rojoRHI::store<uint>(root.sortedSplats, i, pair.y);
}
