// Atomic-free per-splat backward projection (Cholesky -> EWA -> factored 2x3 K -> SH) + fused FP16 Adam step.
// Owned by Track 1 (train-kernels-author); imports TrainAdam.slang (Track 2). Wave 0 stub.

import RojoRHI;
import SplatProjection;
import TrainTypes;
import TrainAdam;

[shader("compute")]
[numthreads(TRAIN_GROUP_SIZE, 1, 1)]
void trainBackwardStep(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainBackwardStepRoot root = rojoRHI::root<TrainBackwardStepRoot>();
    uint splatIndex = dispatchThreadId.x;
    if (splatIndex >= root.splatCount)
    {
        return;
    }
    uint hits = rojoRHI::load<uint>(root.grad2D, splatIndex * GRAD2D_STRIDE + GRAD2D_TILE_HITS);
    if (hits == 0u)
    {
        return;
    }
    if ((root.flags & TRAIN_BWD_FLAG_DUMP_GRADS) != 0u)
    {
        TrainParamGrad zeroGrad = {};
        rojoRHI::store<TrainParamGrad>(root.debugGrads, splatIndex, zeroGrad);
    }
    else if ((root.flags & TRAIN_BWD_FLAG_SKIP_ADAM) == 0u)
    {
        // Touch TrainAdam symbol so module linkage is verified at Wave 0.
        uint m0 = rojoRHI::load<uint>(root.adamGeom, splatIndex * TRAIN_ADAM_GEOM_WORDS);
        float4 po = rojoRHI::load<float4>(root.posOpacity, splatIndex);
        po.x = adamStepScalar(po.x, 0.0, m0, root.lrPos, root.beta1, root.beta2, root.eps, 1.0, 1.0);
        rojoRHI::store<float4>(root.posOpacity, splatIndex, po);
        rojoRHI::store<uint>(root.adamGeom, splatIndex * TRAIN_ADAM_GEOM_WORDS, m0);
    }
}
