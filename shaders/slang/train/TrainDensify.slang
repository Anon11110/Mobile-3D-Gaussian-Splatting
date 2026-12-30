// GPU densification (absGrad clone/split), opacity decay, 3-pass quantile pruning, in-place compaction,
// and standalone Adam unit-test entry point.
// Owned by Track 2 (train-optim-author). Wave 0 stub preserving exact entry names & root ABI.

import RojoRHI;
import TrainTypes;
import TrainAdam;

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainOpacityDecay(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    float4 po = rojoRHI::load<float4>(root.posOpacity, dispatchThreadId.x);
    rojoRHI::store<float4>(root.posOpacity, dispatchThreadId.x, po);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainClassifyCloneSplit(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    rojoRHI::store<uint>(root.flagsBuf, dispatchThreadId.x, 1u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainExecuteCloneSplit(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    uint f = rojoRHI::load<uint>(root.flagsBuf, dispatchThreadId.x);
    if (f == 0xFFFFFFFFu)
    {
        rojoRHI::atomicAdd(root.activeCount, 1u, 1u);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainComputePruneScores(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    rojoRHI::store<uint>(root.pruneScores, dispatchThreadId.x, 0u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainQuantileHistogram(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    uint score = rojoRHI::load<uint>(root.pruneScores, dispatchThreadId.x);
    if (score == 0xFFFFFFFFu)
    {
        rojoRHI::atomicAdd(root.histogram, 0u, 1u);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void trainQuantileSelectBin()
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    rojoRHI::store<uint>(root.histogram, 2048u, 0u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMarkPruneKeep(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    rojoRHI::store<uint>(root.flagsBuf, dispatchThreadId.x, 1u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainCollectCompaction(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    uint f = rojoRHI::load<uint>(root.flagsBuf, dispatchThreadId.x);
    if (f == 0xFFFFFFFFu)
    {
        rojoRHI::store<uint>(root.remapA, 0u, dispatchThreadId.x);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainExecuteCompaction(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint swapCount = rojoRHI::load<uint>(root.activeCount, 3u);
    if (dispatchThreadId.x >= swapCount)
    {
        return;
    }
    uint dst = rojoRHI::load<uint>(root.remapA, dispatchThreadId.x);
    uint src = rojoRHI::load<uint>(root.remapB, dispatchThreadId.x);
    rojoRHI::store<float4>(root.posOpacity, dst, rojoRHI::load<float4>(root.posOpacity, src));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainResetDensifyStats(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    if (dispatchThreadId.x >= root.splatCount)
    {
        return;
    }
    rojoRHI::store<float4>(root.densifyStats, dispatchThreadId.x, float4(0.0, 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainAdamTest(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainAdamTestRoot root = rojoRHI::root<TrainAdamTestRoot>();
    uint i = dispatchThreadId.x;
    if (i >= root.count)
    {
        return;
    }
    if (root.mode == 0u)
    {
        float p = rojoRHI::load<float>(root.params, i);
        float g = rojoRHI::load<float>(root.grads, i);
        uint m = rojoRHI::load<uint>(root.moments, i);
        p = adamStepScalar(p, g, m, root.lr, root.beta1, root.beta2, root.eps, root.invBiasCorr1, root.invSqrtBiasCorr2);
        rojoRHI::store<float>(root.params, i, p);
        rojoRHI::store<uint>(root.moments, i, m);
    }
    else
    {
        float4 p = rojoRHI::load<float4>(root.params, i);
        float4 g = rojoRHI::load<float4>(root.grads, i);
        uint2 m = rojoRHI::load<uint2>(root.moments, i);
        p.xyz = adamStepRgbSharedV(p.xyz, g.xyz, m, root.lr, root.beta1, root.beta2, root.eps, root.invBiasCorr1, root.invSqrtBiasCorr2);
        rojoRHI::store<float4>(root.params, i, p);
        rojoRHI::store<uint2>(root.moments, i, m);
    }
}
