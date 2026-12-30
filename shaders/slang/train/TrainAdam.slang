// Portable FP16 (m, sqrt(v)) Adam optimizer & regularization module for msplat-train.
// Owned by Track 2 (train-optim-author). Imported by TrainBackwardStep.slang (Track 1) and TrainDensify.slang.
// Uses packHalf2x16 / unpackHalf2x16ToFloat ONLY (zero Float16 SPIR-V capability).

import RojoRHI;
import TrainTypes;

// Single scalar parameter FP16 (m, sqrt(v)) Adam update.
// packedMoment stores packHalf2x16(m, sqrt(v)) * TRAIN_MOMENT_SCALE (2^13), keeping sqrt(v) strictly normal down to ~7.45e-9 (v in ~[5.5e-17, 64]) in FP16.
float adamStepScalar(float param, float grad, inout uint packedMoment,
                     float lr, float beta1, float beta2, float eps,
                     float invBiasCorr1, float invSqrtBiasCorr2)
{
    if (!trainIsFinite(grad))
    {
        return param;
    }
    float2 mv = unpackMomentHalf2(packedMoment);
    float m = beta1 * mv.x + (1.0 - beta1) * grad;
    float vPrev = mv.y * mv.y;
    float v = beta2 * vPrev + (1.0 - beta2) * (grad * grad);
    float sqrtV = sqrt(max(v, 0.0));
    packedMoment = packMomentHalf2(m, sqrtV);

    float mHat = m * invBiasCorr1;
    float sqrtVHat = sqrtV * invSqrtBiasCorr2;
    float updated = param - lr * mHat / (sqrtVHat + eps);
    return trainIsFinite(updated) ? updated : param;
}

// 3-channel RGB FP16 Adam update with shared RGB sqrt(v) (8 bytes per RGB triplet: m_r, m_g, m_b, sqrt_v_rgb).
float3 adamStepRgbSharedV(float3 param, float3 grad, inout uint2 packedMoment,
                          float lr, float beta1, float beta2, float eps,
                          float invBiasCorr1, float invSqrtBiasCorr2)
{
    if (!trainIsFinite(grad.x) || !trainIsFinite(grad.y) || !trainIsFinite(grad.z))
    {
        return param;
    }
    float2 rg = unpackHalf2x16ToFloat(packedMoment.x) * TRAIN_INV_MOMENT_SCALE;
    float2 bs = unpackHalf2x16ToFloat(packedMoment.y) * TRAIN_INV_MOMENT_SCALE;
    float3 mPrev = float3(rg.x, rg.y, bs.x);
    float sqrtVPrev = max(bs.y, 0.0);

    float3 m = beta1 * mPrev + (1.0 - beta1) * grad;
    float g2Mean = dot(grad, grad) * (1.0 / 3.0);
    float v = beta2 * (sqrtVPrev * sqrtVPrev) + (1.0 - beta2) * g2Mean;
    float sqrtV = sqrt(max(v, 0.0));

    packedMoment.x = packHalf2x16(clamp(m.xy * TRAIN_MOMENT_SCALE, float2(-TRAIN_MAX_HALF), float2(TRAIN_MAX_HALF)));
    packedMoment.y = packHalf2x16(float2(clamp(m.z * TRAIN_MOMENT_SCALE, -TRAIN_MAX_HALF, TRAIN_MAX_HALF),
                                         clamp(sqrtV * TRAIN_MOMENT_SCALE, 0.0, TRAIN_MAX_HALF)));

    float3 mHat = m * invBiasCorr1;
    float sqrtVHat = sqrtV * invSqrtBiasCorr2;
    float3 updated = param - lr * mHat / (sqrtVHat + eps);
    if (!trainIsFinite(updated.x) || !trainIsFinite(updated.y) || !trainIsFinite(updated.z))
    {
        return param;
    }
    return updated;
}

// Binary-entropy opacity regularization gradient w.r.t. opacityLogit:
// H(o) = -o*log(o) - (1-o)*log(1-o), dH/d(logit) = o*(1-o)*(-logit).
// Safely skips saturated opacities (p <= 1e-6 or p >= 1 - 1e-6).
float opacityEntropyRegGrad(float opacityLogit, float weight)
{
    if (weight <= 0.0 || !trainIsFinite(opacityLogit))
    {
        return 0.0;
    }
    float x = clamp(opacityLogit, -20.0, 20.0);
    float o = 1.0 / (1.0 + exp(-x));
    if (o <= 1e-6 || o >= 1.0 - 1e-6)
    {
        return 0.0;
    }
    return -weight * o * (1.0 - o) * x;
}

// Exponential scale regularization gradient w.r.t. logScale: d/d(logS) [lambda * exp(logS)] = lambda * exp(logS).
float3 scaleRegGrad(float3 logScale, float weight)
{
    if (weight <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 s = exp(clamp(logScale, float3(-12.0), float3(6.0)));
    return weight * s;
}

// 2DGS-inspired flat-surfel L1 shortest-axis scale regularization gradient w.r.t. logScale:
// L_flat = flatWeight * min(s.x, s.y, s.z) where s = exp(clamp(logScale, -12, 10)).
// Applies gradient flatWeight * s[k*] ONLY on k* = argmin(s.x, s.y, s.z), gated by min(s) > flatMinScale
// to prevent degenerate collapse to -inf / NaN.
float3 flatScaleRegGrad(float3 logScale, float flatWeight, float flatMinScale)
{
    if (flatWeight <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 s = exp(clamp(logScale, float3(-12.0), float3(10.0)));
    float sMin = min(s.x, min(s.y, s.z));
    if (sMin <= flatMinScale)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 gFlat = float3(0.0, 0.0, 0.0);
    if (s.x <= s.y && s.x <= s.z)
    {
        gFlat.x = flatWeight * s.x;
    }
    else if (s.y <= s.z)
    {
        gFlat.y = flatWeight * s.y;
    }
    else
    {
        gFlat.z = flatWeight * s.z;
    }
    return gFlat;
}

// Safe unit quaternion re-normalization (x, y, z, w) with identity fallback on degenerate/non-finite input.
float4 normalizeQuatSafe(float4 q)
{
    float n2 = dot(q, q);
    if (!trainIsFinite(n2) || n2 < 1e-20)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    return q * rsqrt(n2);
}

// Convenience fused opacity Adam update with binary-entropy regularization.
float adamStepOpacityReg(float opacityLogit, float grad, inout uint packedMoment,
                         float lr, float beta1, float beta2, float eps,
                         float invBiasCorr1, float invSqrtBiasCorr2, float entropyWeight)
{
    float totalGrad = grad + opacityEntropyRegGrad(opacityLogit, entropyWeight);
    return adamStepScalar(opacityLogit, totalGrad, packedMoment, lr, beta1, beta2, eps,
                          invBiasCorr1, invSqrtBiasCorr2);
}

// Convenience fused logScale Adam update with exponential scale regularization.
float3 adamStepScaleReg(float3 logScale, float3 grad, inout uint m0, inout uint m1, inout uint m2,
                        float lr, float beta1, float beta2, float eps,
                        float invBiasCorr1, float invSqrtBiasCorr2, float scaleWeight)
{
    float3 totalGrad = grad + scaleRegGrad(logScale, scaleWeight);
    float3 outScale;
    outScale.x = adamStepScalar(logScale.x, totalGrad.x, m0, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    outScale.y = adamStepScalar(logScale.y, totalGrad.y, m1, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    outScale.z = adamStepScalar(logScale.z, totalGrad.z, m2, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    return outScale;
}

// Convenience fused quaternion Adam update with post-step unit-norm projection.
float4 adamStepQuatRenorm(float4 quat, float4 grad, inout uint m0, inout uint m1, inout uint m2, inout uint m3,
                          float lr, float beta1, float beta2, float eps,
                          float invBiasCorr1, float invSqrtBiasCorr2)
{
    float4 updated;
    updated.x = adamStepScalar(quat.x, grad.x, m0, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    updated.y = adamStepScalar(quat.y, grad.y, m1, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    updated.z = adamStepScalar(quat.z, grad.z, m2, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    updated.w = adamStepScalar(quat.w, grad.w, m3, lr, beta1, beta2, eps, invBiasCorr1, invSqrtBiasCorr2);
    return normalizeQuatSafe(updated);
}
