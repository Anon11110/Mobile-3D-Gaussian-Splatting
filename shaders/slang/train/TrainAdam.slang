// Portable FP16 (m, sqrt(v)) Adam optimizer & regularization module for msplat-train.
// Owned by Track 2 (train-optim-author). Imported by TrainBackwardStep.slang (Track 1) and TrainDensify.slang.
// Uses packHalf2x16 / unpackHalf2x16ToFloat ONLY (zero Float16 SPIR-V capability).

import RojoRHI;
import TrainTypes;

// Single scalar parameter FP16 (m, sqrt(v)) Adam update.
// packedMoment stores packHalf2x16(m, sqrt(v)); storing sqrt(v) keeps v in [3.6e-9, 4.3e9] strictly normal in FP16.
float adamStepScalar(float param, float grad, inout uint packedMoment,
                     float lr, float beta1, float beta2, float eps,
                     float invBiasCorr1, float invSqrtBiasCorr2)
{
    float2 mv = unpackMomentHalf2(packedMoment);
    float m = beta1 * mv.x + (1.0 - beta1) * grad;
    float vPrev = mv.y * mv.y;
    float v = beta2 * vPrev + (1.0 - beta2) * (grad * grad);
    float sqrtV = sqrt(max(v, 0.0));
    packedMoment = packMomentHalf2(m, sqrtV);

    float mHat = m * invBiasCorr1;
    float sqrtVHat = sqrtV * invSqrtBiasCorr2;
    return param - lr * mHat / (sqrtVHat + eps);
}

// 3-channel RGB FP16 Adam update with shared RGB sqrt(v) (8 bytes per RGB triplet: m_r, m_g, m_b, sqrt_v_rgb).
float3 adamStepRgbSharedV(float3 param, float3 grad, inout uint2 packedMoment,
                          float lr, float beta1, float beta2, float eps,
                          float invBiasCorr1, float invSqrtBiasCorr2)
{
    float2 rg = unpackHalf2x16ToFloat(packedMoment.x);
    float2 bs = unpackHalf2x16ToFloat(packedMoment.y);
    float3 mPrev = float3(rg.x, rg.y, bs.x);
    float sqrtVPrev = max(bs.y, 0.0);

    float3 m = beta1 * mPrev + (1.0 - beta1) * grad;
    float g2Mean = dot(grad, grad) * (1.0 / 3.0);
    float v = beta2 * (sqrtVPrev * sqrtVPrev) + (1.0 - beta2) * g2Mean;
    float sqrtV = sqrt(max(v, 0.0));

    packedMoment.x = packHalf2x16(clamp(m.xy, float2(-TRAIN_MAX_HALF), float2(TRAIN_MAX_HALF)));
    packedMoment.y = packHalf2x16(float2(clamp(m.z, -TRAIN_MAX_HALF, TRAIN_MAX_HALF),
                                         clamp(sqrtV, 0.0, TRAIN_MAX_HALF)));

    float3 mHat = m * invBiasCorr1;
    float sqrtVHat = sqrtV * invSqrtBiasCorr2;
    return param - lr * mHat / (sqrtVHat + eps);
}

// Binary-entropy opacity regularization gradient w.r.t. opacityLogit:
// H(o) = -o*log(o) - (1-o)*log(1-o), dH/d(logit) = o*(1-o)*log((1-o)/o) = -o*(1-o)*logit.
float opacityEntropyRegGrad(float opacityLogit, float weight)
{
    if (weight <= 0.0)
    {
        return 0.0;
    }
    float x = clamp(opacityLogit, -20.0, 20.0);
    float o = 1.0 / (1.0 + exp(-x));
    return -weight * o * (1.0 - o) * x;
}

// Mild isotropic/L2 scale regularization gradient w.r.t. logScale.
float3 scaleRegGrad(float3 logScale, float weight)
{
    if (weight <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 s = exp(clamp(logScale, float3(-12.0), float3(6.0)));
    return weight * (s * s);
}
