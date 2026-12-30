// GPU densification (consistency-weighted absGrad clone / long-axis split), opacity decay,
// 3-pass 11+11+10-bit histogram quantile pruning, zero-double-buffer in-place compaction,
// and standalone Adam unit-test entry point.
// Owned by Track 2 (train-optim-author).
//
// Portability constraints:
//   - 0 Float16, 0 StorageInputOutput16, 0 GroupNonUniform* wave ops
//   - Zero OOB writes via atomic counter clamping against root.capacity

import RojoRHI;
import SplatProjection;
import TrainTypes;
import TrainAdam;

// Histogram metadata slots located immediately after the 2048 radix bins (histogram[2048..2055]).
static const uint HIST_BINS              = 2048u;
static const uint HIST_META_PREFIX       = 2048u; // Accumulated quantile threshold key
static const uint HIST_META_REMAINING    = 2049u; // Remaining rank to select in current bucket
static const uint HIST_META_ELIGIBLE     = 2050u; // Count of eligible splats for quantile prune
static const uint HIST_META_TARGET_PRUNE = 2051u; // Clamped exact count of eligible splats to prune
static const uint HIST_META_TIE_BUDGET   = 2052u; // Exact count of score == threshold splats to prune
static const uint HIST_META_TIE_COUNTER  = 2053u; // Atomic counter for tie-breaking score == threshold
static const uint HIST_META_POST_COUNT    = 2054u; // Clamped live count after clone/split (<= capacity)
static const uint HIST_META_HARD_KEPT     = 2055u; // Count of splats surviving hard prune
static const uint HIST_META_MORTON_BOUNDS = 2060u; // float4(center.xyz, extent) at histogram float4 index 515 (dead during Morton)

static const uint PRUNE_SCORE_HARD_DEAD = 0xFFFFFFFFu; // Hard-pruned (dead opacity / oversized / NaN)
static const uint PRUNE_SCORE_PROTECTED = 0xFFFFFFFEu; // Protected from quantile prune (fresh clone/split)

static const uint ADAM_GEOM_OPACITY_WORD = 3u;
static const uint ADAM_GEOM_STEP_WORD    = 11u;
static const float DENSIFY_DEFAULT_BETA2 = 0.9985;

bool isFiniteFloat4(float4 v)
{
    return trainIsFinite(v.x) && trainIsFinite(v.y) && trainIsFinite(v.z) && trainIsFinite(v.w);
}

bool isFiniteFloat3(float3 v)
{
    return trainIsFinite(v.x) && trainIsFinite(v.y) && trainIsFinite(v.z);
}

void copyShRest(rojoRHI::Addr shRest, uint dstSplat, uint srcSplat)
{
    uint dstBase = dstSplat * (TRAIN_SH_REST_STRIDE / 4u);
    uint srcBase = srcSplat * (TRAIN_SH_REST_STRIDE / 4u);
    [unroll]
    for (uint k = 0u; k < (TRAIN_SH_REST_STRIDE / 4u); ++k)
    {
        float4 v = rojoRHI::load<float4>(shRest, srcBase + k);
        rojoRHI::store<float4>(shRest, dstBase + k, v);
    }
}

void zeroChildMoments(TrainDensifyRoot root, uint childIdx)
{
    uint geomVecBase = childIdx * (TRAIN_ADAM_GEOM_WORDS / 4u);
    [unroll]
    for (uint k = 0u; k < (TRAIN_ADAM_GEOM_WORDS / 4u); ++k)
    {
        rojoRHI::store<uint4>(root.adamGeom, geomVecBase + k, uint4(0u, 0u, 0u, 0u));
    }
    rojoRHI::store<uint2>(root.adamShDC, childIdx, uint2(0u, 0u));
    uint shBase = childIdx * TRAIN_ADAM_SH_REST_UINT2S;
    for (uint k = 0u; k < TRAIN_ADAM_SH_REST_UINT2S; ++k)
    {
        rojoRHI::store<uint2>(root.adamShRest, shBase + k, uint2(0u, 0u));
    }
    rojoRHI::store<float4>(root.densifyStats, childIdx, float4(0.0, 0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainOpacityDecay(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i = dispatchThreadId.x;
    if (i >= root.splatCount)
    {
        return;
    }
    float4 po = rojoRHI::load<float4>(root.posOpacity, i);
    float  p  = trainSigmoid(po.w);
    float  pDecayed = clamp(p * root.opacityDecay, 1e-6, 1.0 - 1e-6);
    po.w = log(pDecayed / (1.0 - pDecayed));
    rojoRHI::store<float4>(root.posOpacity, i, po);
    // Reset opacity Adam moment after decay so optimizer adapts cleanly.
    rojoRHI::store<uint>(root.adamGeom, i * TRAIN_ADAM_GEOM_WORDS + ADAM_GEOM_OPACITY_WORD, 0u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainClassifyCloneSplit(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i = dispatchThreadId.x;

    // Thread 0 initializes live activeCount and quantile metadata slots.
    if (i == 0u)
    {
        rojoRHI::store<uint>(root.activeCount, 0u, root.splatCount);
        rojoRHI::store<uint>(root.activeCount, 1u, 0u);
        rojoRHI::store<uint>(root.activeCount, 2u, 0u);
        rojoRHI::store<uint>(root.activeCount, 3u, 0u);
        for (uint k = 0u; k < 16u; ++k)
        {
            rojoRHI::store<uint>(root.histogram, HIST_BINS + k, 0u);
        }
    }

    if (i >= root.splatCount)
    {
        return;
    }

    float4 stats = rojoRHI::load<float4>(root.densifyStats, i);
    float  denom = stats.z;
    if (denom <= 0.0 || !trainIsFinite(denom))
    {
        rojoRHI::store<uint>(root.flagsBuf, i, 0u);
        return;
    }

    float4 po = rojoRHI::load<float4>(root.posOpacity, i);
    float4 ls = rojoRHI::load<float4>(root.logScale, i);
    if (!isFiniteFloat4(po) || !isFiniteFloat3(ls.xyz) || po.w < root.minOpacityLogit)
    {
        rojoRHI::store<uint>(root.flagsBuf, i, 0u);
        return;
    }

    float meanGrad    = stats.x / denom;
    float meanAbsGrad = stats.y / denom;
    float score       = meanGrad;

    if ((root.modeFlags & TRAIN_DENSIFY_FLAG_ABS_GRAD) != 0u)
    {
        // InstantGS consistency-weighted absGrad:
        // r = ||gradSum|| / max(absGradSum, 1e-8), w = 0.8 + 25 * (1 - r)^15.
        float r         = clamp(meanGrad / max(meanAbsGrad, 1e-8), 0.0, 1.0);
        float oneMinusR = 1.0 - r;
        float p2        = oneMinusR * oneMinusR;
        float p4        = p2 * p2;
        float p8        = p4 * p4;
        float p15       = p8 * p4 * p2 * oneMinusR;
        float weight    = 0.8 + 25.0 * p15;
        score           = meanAbsGrad * weight;
    }

    uint action = 0u;
    if (trainIsFinite(score) && score >= root.gradThreshold)
    {
        float maxLogS  = max(ls.x, max(ls.y, ls.z));
        float maxScale = exp(clamp(maxLogS, -12.0, 10.0));
        // Small splats -> clone (1); large splats -> long-axis split (2).
        action = (maxScale <= root.splitScaleThreshold) ? 1u : 2u;
    }
    rojoRHI::store<uint>(root.flagsBuf, i, action);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainExecuteCloneSplit(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i = dispatchThreadId.x;
    if (i >= root.splatCount)
    {
        return;
    }
    uint action = rojoRHI::load<uint>(root.flagsBuf, i);
    if (action == 0u)
    {
        return;
    }

    uint childIdx = rojoRHI::atomicAdd(root.activeCount, 0u, 1u);
    if (childIdx >= root.capacity)
    {
        return;
    }

    float4 po = rojoRHI::load<float4>(root.posOpacity, i);
    float4 ls = rojoRHI::load<float4>(root.logScale, i);
    float4 q  = normalizeQuatSafe(rojoRHI::load<float4>(root.quat, i));
    float4 dc = rojoRHI::load<float4>(root.shDC, i);

    if (action == 1u)
    {
        // Clone: duplicate parameters into childIdx and reset child moments.
        rojoRHI::store<float4>(root.posOpacity, childIdx, po);
        rojoRHI::store<float4>(root.logScale, childIdx, ls);
        rojoRHI::store<float4>(root.quat, childIdx, q);
        rojoRHI::store<float4>(root.shDC, childIdx, dc);
        copyShRest(root.shRest, childIdx, i);
        zeroChildMoments(root, childIdx);
    }
    else
    {
        // Anisotropic long-axis split (InstantGS / Improved-GS):
        // Displace parent & child by +/- 0.5 * majorScale * majorAxis, shrink major axis by splitShrinkLog
        // while gently tapering minor axes (0.25 * splitShrinkLog) to preserve surface coverage, and scale
        // child/parent opacity by 0.8x to prevent double-opacity darkening at the split seam.
        float3x3 R = quatToMatrix(q);
        float3   majorAxis;
        float    majorLogS;
        float3   shrinkVec;
        float    minorShrink = 0.25 * root.splitShrinkLog;
        if (ls.x >= ls.y && ls.x >= ls.z)
        {
            majorAxis = float3(R[0][0], R[1][0], R[2][0]);
            majorLogS = ls.x;
            shrinkVec = float3(root.splitShrinkLog, minorShrink, minorShrink);
        }
        else if (ls.y >= ls.z)
        {
            majorAxis = float3(R[0][1], R[1][1], R[2][1]);
            majorLogS = ls.y;
            shrinkVec = float3(minorShrink, root.splitShrinkLog, minorShrink);
        }
        else
        {
            majorAxis = float3(R[0][2], R[1][2], R[2][2]);
            majorLogS = ls.z;
            shrinkVec = float3(minorShrink, minorShrink, root.splitShrinkLog);
        }
        float  majorScale = exp(clamp(majorLogS, -12.0, 10.0));
        float3 delta      = 0.5 * majorScale * majorAxis;
        float3 shrunkLs   = ls.xyz - shrinkVec;
        float  splitP     = clamp(trainSigmoid(po.w) * 0.8, 1e-6, 1.0 - 1e-6);
        float  splitLogit = log(splitP / (1.0 - splitP));

        // Update parent in-place (-delta) and reset its position/scale momentum while keeping opacity moment.
        rojoRHI::store<float4>(root.posOpacity, i, float4(po.xyz - delta, splitLogit));
        rojoRHI::store<float4>(root.logScale, i, float4(shrunkLs, 0.0));
        uint parentGeomBase = i * TRAIN_ADAM_GEOM_WORDS;
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 0u, 0u);
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 1u, 0u);
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 2u, 0u);
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 4u, 0u);
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 5u, 0u);
        rojoRHI::store<uint>(root.adamGeom, parentGeomBase + 6u, 0u);

        // Write child (+delta) and zero all child moments.
        rojoRHI::store<float4>(root.posOpacity, childIdx, float4(po.xyz + delta, splitLogit));
        rojoRHI::store<float4>(root.logScale, childIdx, float4(shrunkLs, 0.0));
        rojoRHI::store<float4>(root.quat, childIdx, q);
        rojoRHI::store<float4>(root.shDC, childIdx, dc);
        copyShRest(root.shRest, childIdx, i);
        zeroChildMoments(root, childIdx);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainComputePruneScores(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i = dispatchThreadId.x;

    uint rawCount  = rojoRHI::load<uint>(root.activeCount, 0u);
    uint postCount = min(rawCount, root.capacity);
    if (i == 0u)
    {
        rojoRHI::store<uint>(root.histogram, HIST_META_POST_COUNT, postCount);
    }
    if (i >= postCount)
    {
        return;
    }

    float4 po = rojoRHI::load<float4>(root.posOpacity, i);
    float4 ls = rojoRHI::load<float4>(root.logScale, i);
    float4 q  = rojoRHI::load<float4>(root.quat, i);
    float4 dc = rojoRHI::load<float4>(root.shDC, i);

    float maxLogS = max(ls.x, max(ls.y, ls.z));
    bool  finite  = isFiniteFloat4(po) && isFiniteFloat3(ls.xyz) && isFiniteFloat4(q) && isFiniteFloat3(dc.xyz);
    bool  hardDead = (!finite) || (po.w < root.minOpacityLogit) || (maxLogS > root.maxLogScale);

    if (hardDead)
    {
        rojoRHI::store<uint>(root.pruneScores, i, PRUNE_SCORE_HARD_DEAD);
        return;
    }

    rojoRHI::atomicAdd(root.histogram, HIST_META_HARD_KEPT, 1u);

    // Protect freshly created children (and freshly cloned/split parents) from quantile pruning this step.
    bool isProtected = (i >= root.splatCount) || (rojoRHI::load<uint>(root.flagsBuf, i) != 0u);
    if (isProtected)
    {
        rojoRHI::store<uint>(root.pruneScores, i, PRUNE_SCORE_PROTECTED);
        return;
    }

    float score = 0.0;
    if ((root.modeFlags & TRAIN_DENSIFY_FLAG_ADAM_PRUNE) != 0u)
    {
        // Optimizer-guided Fisher/Hessian proxy: score_i = v_hat_opacity / max((1 - p_i)^2, 1e-6).
        uint  opWord    = rojoRHI::load<uint>(root.adamGeom, i * TRAIN_ADAM_GEOM_WORDS + ADAM_GEOM_OPACITY_WORD);
        uint  splatStep = rojoRHI::load<uint>(root.adamGeom, i * TRAIN_ADAM_GEOM_WORDS + ADAM_GEOM_STEP_WORD);
        float sqrtV     = max(unpackMomentHalf2(opWord).y, 0.0);
        float v         = sqrtV * sqrtV;
        float vHat      = v;
        if (splatStep > 0u)
        {
            float denomBias = max(1.0 - pow(DENSIFY_DEFAULT_BETA2, float(splatStep)), 1e-6);
            vHat = v / denomBias;
        }
        float p         = trainSigmoid(po.w);
        float oneMinusP = 1.0 - p;
        score           = vHat / max(oneMinusP * oneMinusP, 1e-6);
    }
    else
    {
        score = trainSigmoid(po.w);
    }

    if (!trainIsFinite(score) || score < 0.0)
    {
        score = 0.0;
    }
    // Non-negative finite IEEE-754 floats map monotonically to [0x00000000, 0x7F7FFFFF] (< PRUNE_SCORE_PROTECTED).
    rojoRHI::store<uint>(root.pruneScores, i, asuint(score));
    rojoRHI::atomicAdd(root.histogram, HIST_META_ELIGIBLE, 1u);
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainQuantileHistogram(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i         = dispatchThreadId.x;
    uint postCount = rojoRHI::load<uint>(root.histogram, HIST_META_POST_COUNT);
    if (i >= postCount)
    {
        return;
    }
    uint key = rojoRHI::load<uint>(root.pruneScores, i);
    if (key >= PRUNE_SCORE_PROTECTED)
    {
        return;
    }

    uint shift = root.passShift;
    if (shift == 21u)
    {
        uint bin = (key >> 21u) & 0x7FFu;
        rojoRHI::atomicAdd(root.histogram, bin, 1u);
    }
    else if (shift == 10u)
    {
        uint prefix = rojoRHI::load<uint>(root.histogram, HIST_META_PREFIX);
        if ((key & 0xFFE00000u) == prefix)
        {
            uint bin = (key >> 10u) & 0x7FFu;
            rojoRHI::atomicAdd(root.histogram, bin, 1u);
        }
    }
    else
    {
        uint prefix = rojoRHI::load<uint>(root.histogram, HIST_META_PREFIX);
        if ((key & 0xFFFFFC00u) == prefix)
        {
            uint bin = key & 0x3FFu;
            rojoRHI::atomicAdd(root.histogram, bin, 1u);
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void trainQuantileSelectBin()
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint shift     = root.passShift;
    uint prefix    = 0u;
    uint remaining = 0u;
    uint numBins   = (shift == 0u) ? 1024u : 2048u;

    if (shift == 21u)
    {
        uint eligible = rojoRHI::load<uint>(root.histogram, HIST_META_ELIGIBLE);
        uint hardKept = rojoRHI::load<uint>(root.histogram, HIST_META_HARD_KEPT);
        // Always keep at least 1 surviving splat when any splat passed hard prune.
        uint maxSafePrune = (hardKept > 1u) ? (hardKept - 1u) : 0u;
        uint target       = min(root.targetPruneCount, min(eligible, maxSafePrune));
        rojoRHI::store<uint>(root.histogram, HIST_META_TARGET_PRUNE, target);
        remaining = target;
        prefix    = 0u;
    }
    else
    {
        prefix    = rojoRHI::load<uint>(root.histogram, HIST_META_PREFIX);
        remaining = rojoRHI::load<uint>(root.histogram, HIST_META_REMAINING);
    }

    uint selectedBin = numBins - 1u;
    for (uint b = 0u; b < numBins; ++b)
    {
        uint c = rojoRHI::load<uint>(root.histogram, b);
        if (remaining <= c)
        {
            selectedBin = b;
            break;
        }
        remaining -= c;
    }

    prefix |= (selectedBin << shift);
    rojoRHI::store<uint>(root.histogram, HIST_META_PREFIX, prefix);
    rojoRHI::store<uint>(root.histogram, HIST_META_REMAINING, remaining);

    if (shift == 0u)
    {
        rojoRHI::store<uint>(root.histogram, HIST_META_TIE_BUDGET, remaining);
        rojoRHI::store<uint>(root.histogram, HIST_META_TIE_COUNTER, 0u);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMarkPruneKeep(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i         = dispatchThreadId.x;
    uint postCount = rojoRHI::load<uint>(root.histogram, HIST_META_POST_COUNT);
    if (i >= postCount)
    {
        return;
    }

    uint key         = rojoRHI::load<uint>(root.pruneScores, i);
    uint targetPrune = rojoRHI::load<uint>(root.histogram, HIST_META_TARGET_PRUNE);
    uint threshold   = rojoRHI::load<uint>(root.histogram, HIST_META_PREFIX);
    uint tieBudget   = rojoRHI::load<uint>(root.histogram, HIST_META_TIE_BUDGET);

    bool keep = false;
    if (key == PRUNE_SCORE_HARD_DEAD)
    {
        keep = false;
    }
    else if (key == PRUNE_SCORE_PROTECTED || targetPrune == 0u)
    {
        keep = true;
    }
    else if (key < threshold)
    {
        keep = false;
    }
    else if (key > threshold)
    {
        keep = true;
    }
    else
    {
        uint slot = rojoRHI::atomicAdd(root.histogram, HIST_META_TIE_COUNTER, 1u);
        keep = (slot >= tieBudget);
    }

    rojoRHI::store<uint>(root.flagsBuf, i, keep ? 1u : 0u);
    if (keep)
    {
        rojoRHI::atomicAdd(root.activeCount, 1u, 1u);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainCollectCompaction(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint i         = dispatchThreadId.x;
    uint postCount = rojoRHI::load<uint>(root.histogram, HIST_META_POST_COUNT);
    if (i >= postCount)
    {
        return;
    }

    uint keptCount = rojoRHI::load<uint>(root.activeCount, 1u);
    uint keep      = rojoRHI::load<uint>(root.flagsBuf, i);

    // Dead holes in [0, keptCount) pair 1-to-1 with surviving movers in [keptCount, postCount).
    if (i < keptCount && keep == 0u)
    {
        uint holeSlot = rojoRHI::atomicAdd(root.activeCount, 2u, 1u);
        rojoRHI::store<uint>(root.remapA, holeSlot, i);
    }
    else if (i >= keptCount && keep != 0u)
    {
        uint moverSlot = rojoRHI::atomicAdd(root.activeCount, 3u, 1u);
        rojoRHI::store<uint>(root.remapB, moverSlot, i);
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainExecuteCompaction(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainDensifyRoot root = rojoRHI::root<TrainDensifyRoot>();
    uint idx = dispatchThreadId.x;

    // Update activeCount[0] to final compacted live count even when swapCount == 0.
    if (idx == 0u)
    {
        uint keptCount = rojoRHI::load<uint>(root.activeCount, 1u);
        rojoRHI::store<uint>(root.activeCount, 0u, keptCount);
    }

    uint holes     = rojoRHI::load<uint>(root.activeCount, 2u);
    uint movers    = rojoRHI::load<uint>(root.activeCount, 3u);
    uint swapCount = min(holes, movers);
    if (idx >= swapCount)
    {
        return;
    }

    uint dst = rojoRHI::load<uint>(root.remapA, idx);
    uint src = rojoRHI::load<uint>(root.remapB, idx);

    // Disjoint src >= keptCount > dst guarantees race-free in-place compaction across all buffers.
    rojoRHI::store<float4>(root.posOpacity, dst, rojoRHI::load<float4>(root.posOpacity, src));
    rojoRHI::store<float4>(root.logScale, dst, rojoRHI::load<float4>(root.logScale, src));
    rojoRHI::store<float4>(root.quat, dst, rojoRHI::load<float4>(root.quat, src));
    rojoRHI::store<float4>(root.shDC, dst, rojoRHI::load<float4>(root.shDC, src));
    copyShRest(root.shRest, dst, src);

    uint dstGeomBase = dst * (TRAIN_ADAM_GEOM_WORDS / 4u);
    uint srcGeomBase = src * (TRAIN_ADAM_GEOM_WORDS / 4u);
    [unroll]
    for (uint k = 0u; k < (TRAIN_ADAM_GEOM_WORDS / 4u); ++k)
    {
        rojoRHI::store<uint4>(root.adamGeom, dstGeomBase + k, rojoRHI::load<uint4>(root.adamGeom, srcGeomBase + k));
    }

    rojoRHI::store<uint2>(root.adamShDC, dst, rojoRHI::load<uint2>(root.adamShDC, src));
    uint dstShBase = dst * TRAIN_ADAM_SH_REST_UINT2S;
    uint srcShBase = src * TRAIN_ADAM_SH_REST_UINT2S;
    for (uint k = 0u; k < TRAIN_ADAM_SH_REST_UINT2S; ++k)
    {
        rojoRHI::store<uint2>(root.adamShRest, dstShBase + k, rojoRHI::load<uint2>(root.adamShRest, srcShBase + k));
    }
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
        // Scalar FP16 (m, sqrt(v)) Adam step.
        float p = rojoRHI::load<float>(root.params, i);
        float g = rojoRHI::load<float>(root.grads, i);
        uint  m = rojoRHI::load<uint>(root.moments, i);
        p = adamStepScalar(p, g, m, root.lr, root.beta1, root.beta2, root.eps, root.invBiasCorr1, root.invSqrtBiasCorr2);
        rojoRHI::store<float>(root.params, i, p);
        rojoRHI::store<uint>(root.moments, i, m);
    }
    else if (root.mode == 1u)
    {
        // Shared RGB sqrt(v) FP16 Adam step.
        float4 p = rojoRHI::load<float4>(root.params, i);
        float4 g = rojoRHI::load<float4>(root.grads, i);
        uint2  m = rojoRHI::load<uint2>(root.moments, i);
        p.xyz = adamStepRgbSharedV(p.xyz, g.xyz, m, root.lr, root.beta1, root.beta2, root.eps, root.invBiasCorr1, root.invSqrtBiasCorr2);
        rojoRHI::store<float4>(root.params, i, p);
        rojoRHI::store<uint2>(root.moments, i, m);
    }
    else if (root.mode == 2u)
    {
        // Scalar opacity Adam step with binary-entropy regularization (weight passed in asfloat(root.pad0)).
        float p = rojoRHI::load<float>(root.params, i);
        float g = rojoRHI::load<float>(root.grads, i);
        uint  m = rojoRHI::load<uint>(root.moments, i);
        float weight = asfloat(root.pad0);
        p = adamStepOpacityReg(p, g, m, root.lr, root.beta1, root.beta2, root.eps, root.invBiasCorr1, root.invSqrtBiasCorr2, weight);
        rojoRHI::store<float>(root.params, i, p);
        rojoRHI::store<uint>(root.moments, i, m);
    }
    else if (root.mode == 3u)
    {
        // Log-scale float4.xyz Adam step with exponential scale regularization (weight passed in asfloat(root.pad0)).
        float4 p = rojoRHI::load<float4>(root.params, i);
        float4 g = rojoRHI::load<float4>(root.grads, i);
        uint4  m = rojoRHI::load<uint4>(root.moments, i);
        float  weight = asfloat(root.pad0);
        p.xyz = adamStepScaleReg(p.xyz, g.xyz, m.x, m.y, m.z, root.lr, root.beta1, root.beta2, root.eps,
                                 root.invBiasCorr1, root.invSqrtBiasCorr2, weight);
        rojoRHI::store<float4>(root.params, i, p);
        rojoRHI::store<uint4>(root.moments, i, m);
    }
    else
    {
        // Quaternion float4 Adam step with unit-norm re-normalization.
        float4 p = rojoRHI::load<float4>(root.params, i);
        float4 g = rojoRHI::load<float4>(root.grads, i);
        uint4  m = rojoRHI::load<uint4>(root.moments, i);
        p = adamStepQuatRenorm(p, g, m.x, m.y, m.z, m.w, root.lr, root.beta1, root.beta2, root.eps,
                               root.invBiasCorr1, root.invSqrtBiasCorr2);
        rojoRHI::store<float4>(root.params, i, p);
        rojoRHI::store<uint4>(root.moments, i, m);
    }
}

// ---- Zero-VRAM GPU 24-bit Morton Spatial Reorder (reuses RadixSorter pairs + grad2D scratch) ----

groupshared float4 sMortonSum[TRAIN_GROUP_SIZE];

uint expandBits8(uint v)
{
    v &= 0xFFu;
    v = (v | (v << 8u)) & 0x0000F00Fu;
    v = (v | (v << 4u)) & 0x000C30C3u;
    v = (v | (v << 2u)) & 0x00249249u;
    return v;
}

uint morton24(uint3 q)
{
    return expandBits8(q.x) | (expandBits8(q.y) << 1u) | (expandBits8(q.z) << 2u);
}

// Single-workgroup strided mean & RMS radius estimator (zero atomicMin/Max, zero CPU readback, zero extra VRAM).
[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMortonComputeBounds(uint3 groupThreadId : SV_GroupThreadID)
{
    TrainMortonRoot root = rojoRHI::root<TrainMortonRoot>();
    uint tid    = groupThreadId.x;
    uint stride = max(1u, root.splatCount / 4096u);

    float3 sumPos = float3(0.0, 0.0, 0.0);
    float  count  = 0.0;
    for (uint i = tid * stride; i < root.splatCount; i += TRAIN_GROUP_SIZE * stride)
    {
        float3 p = rojoRHI::load<float4>(root.posOpacity, i).xyz;
        if (isFiniteFloat3(p) && abs(p.x) < 1e15 && abs(p.y) < 1e15 && abs(p.z) < 1e15)
        {
            sumPos += p;
            count  += 1.0;
        }
    }
    sMortonSum[tid] = float4(sumPos, count);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = TRAIN_GROUP_SIZE / 2u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            sMortonSum[tid] += sMortonSum[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float  totalCount = sMortonSum[0].w;
    float3 center     = (totalCount > 0.0) ? (sMortonSum[0].xyz / totalCount) : float3(0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();

    float sumSq = 0.0;
    for (uint i = tid * stride; i < root.splatCount; i += TRAIN_GROUP_SIZE * stride)
    {
        float3 p = rojoRHI::load<float4>(root.posOpacity, i).xyz;
        if (isFiniteFloat3(p) && abs(p.x) < 1e15 && abs(p.y) < 1e15 && abs(p.z) < 1e15)
        {
            float3 d = p - center;
            float  r2 = dot(d, d);
            if (trainIsFinite(r2))
            {
                sumSq += r2;
            }
        }
    }
    sMortonSum[tid] = float4(sumSq, 0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = TRAIN_GROUP_SIZE / 2u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            sMortonSum[tid].x += sMortonSum[tid + s].x;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        float rms    = (totalCount > 0.0) ? sqrt(max(sMortonSum[0].x / totalCount, 0.0)) : 1.0;
        float extent = max(rms * 0.5, 1e-3);
        if (!trainIsFinite(extent))
        {
            extent = 1.0;
        }
        rojoRHI::store<float4>(root.boundsBuf, HIST_META_MORTON_BOUNDS / 4u, float4(center, extent));
    }
}

// Smooth nonlinear mapping R^3 -> (0, 1)^3 -> 24-bit Morton key (8 bits/axis, 3 radix sort passes).
[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMortonComputeKeys(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainMortonRoot root = rojoRHI::root<TrainMortonRoot>();
    uint i = dispatchThreadId.x;
    if (i == 0u)
    {
        rojoRHI::store<uint>(root.countBuf, 0u, root.splatCount);
    }
    if (i >= root.splatCount)
    {
        return;
    }

    float4 bounds = rojoRHI::load<float4>(root.boundsBuf, HIST_META_MORTON_BOUNDS / 4u);
    float3 p      = rojoRHI::load<float4>(root.posOpacity, i).xyz;
    uint   key    = 0x00FFFFFFu;
    if (isFiniteFloat3(p))
    {
        float3 d = (p - bounds.xyz) / max(bounds.w, 1e-3);
        float3 u = 0.5 + 0.5 * (d / (float3(1.0, 1.0, 1.0) + abs(d)));
        uint3  q = uint3(clamp(u * 255.0 + float3(0.5, 0.5, 0.5), float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0)));
        key      = morton24(q);
    }
    rojoRHI::store<uint2>(root.pairs, i, uint2(key, i));
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMortonGather(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainMortonRoot root = rojoRHI::root<TrainMortonRoot>();
    uint dst = dispatchThreadId.x;
    if (dst >= root.splatCount)
    {
        return;
    }

    uint src     = min(rojoRHI::load<uint2>(root.pairs, dst).y, root.splatCount - 1u);
    uint srcBase = src * root.strideU32 + root.chunkOffsetU32;
    uint dstBase = dst * root.chunkWordsU32;

    if (((root.strideU32 | root.chunkOffsetU32 | root.chunkWordsU32) & 3u) == 0u)
    {
        uint vecWords = root.chunkWordsU32 >> 2u;
        uint srcVec   = srcBase >> 2u;
        uint dstVec   = dstBase >> 2u;
        for (uint k = 0u; k < vecWords; ++k)
        {
            rojoRHI::store<uint4>(root.scratchBuf, dstVec + k, rojoRHI::load<uint4>(root.dataBuf, srcVec + k));
        }
    }
    else
    {
        for (uint k = 0u; k < root.chunkWordsU32; ++k)
        {
            rojoRHI::store<uint>(root.scratchBuf, dstBase + k, rojoRHI::load<uint>(root.dataBuf, srcBase + k));
        }
    }
}

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainMortonCopyBack(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainMortonRoot root = rojoRHI::root<TrainMortonRoot>();
    uint dst = dispatchThreadId.x;
    if (dst >= root.splatCount)
    {
        return;
    }

    uint srcBase = dst * root.chunkWordsU32;
    uint dstBase = dst * root.strideU32 + root.chunkOffsetU32;

    if (((root.strideU32 | root.chunkOffsetU32 | root.chunkWordsU32) & 3u) == 0u)
    {
        uint vecWords = root.chunkWordsU32 >> 2u;
        uint srcVec   = srcBase >> 2u;
        uint dstVec   = dstBase >> 2u;
        for (uint k = 0u; k < vecWords; ++k)
        {
            rojoRHI::store<uint4>(root.dataBuf, dstVec + k, rojoRHI::load<uint4>(root.scratchBuf, srcVec + k));
        }
    }
    else
    {
        for (uint k = 0u; k < root.chunkWordsU32; ++k)
        {
            rojoRHI::store<uint>(root.dataBuf, dstBase + k, rojoRHI::load<uint>(root.scratchBuf, srcBase + k));
        }
    }
}
