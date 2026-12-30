// Atomic-free per-splat backward projection + SH backward + fused FP16 (m, sqrt(v)) Adam update.
// Vectorized 16-byte loads/stores: grad2D (3 x uint4), adamGeom (3 x uint4), shRest (3/6/12 x float4).
// Imports TrainAdam.slang (zero Float16 SPIR-V capability).

import RojoRHI;
import SplatProjection;
import TrainTypes;
import TrainAdam;

// Evaluates scalar SH basis B_k(dir) and spatial gradient dB_k/d(dir) for k in [0..14],
// matching evaluateTrainSH / SplatProjection.slang exactly.
void shBasisAndGrad(uint k, float3 dir, out float basis, out float3 dBasis)
{
    float x = dir.x, y = dir.y, z = dir.z;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, yz = y * z, xz = x * z;

    switch (k)
    {
        // Degree 1
        case 0u:  basis = -SH_C1 * y; dBasis = float3(0.0, -SH_C1, 0.0); break;
        case 1u:  basis =  SH_C1 * z; dBasis = float3(0.0, 0.0,  SH_C1); break;
        case 2u:  basis = -SH_C1 * x; dBasis = float3(-SH_C1, 0.0, 0.0); break;
        // Degree 2
        case 3u:  basis = SH_C2_0 * xy; dBasis = SH_C2_0 * float3(y, x, 0.0); break;
        case 4u:  basis = SH_C2_1 * yz; dBasis = SH_C2_1 * float3(0.0, z, y); break;
        case 5u:  basis = SH_C2_2 * (2.0 * zz - xx - yy); dBasis = SH_C2_2 * float3(-2.0 * x, -2.0 * y, 4.0 * z); break;
        case 6u:  basis = SH_C2_3 * xz; dBasis = SH_C2_3 * float3(z, 0.0, x); break;
        case 7u:  basis = SH_C2_4 * (xx - yy); dBasis = SH_C2_4 * float3(2.0 * x, -2.0 * y, 0.0); break;
        // Degree 3
        case 8u:  basis = SH_C3_0 * y * (3.0 * xx - yy); dBasis = SH_C3_0 * float3(6.0 * xy, 3.0 * xx - 3.0 * yy, 0.0); break;
        case 9u:  basis = SH_C3_1 * xy * z; dBasis = SH_C3_1 * float3(yz, xz, xy); break;
        case 10u: basis = SH_C3_2 * y * (4.0 * zz - xx - yy); dBasis = SH_C3_2 * float3(-2.0 * xy, 4.0 * zz - xx - 3.0 * yy, 8.0 * yz); break;
        case 11u: basis = SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy); dBasis = SH_C3_3 * float3(-6.0 * xz, -6.0 * yz, 6.0 * zz - 3.0 * xx - 3.0 * yy); break;
        case 12u: basis = SH_C3_4 * x * (4.0 * zz - xx - yy); dBasis = SH_C3_4 * float3(4.0 * zz - 3.0 * xx - yy, -2.0 * xy, 8.0 * xz); break;
        case 13u: basis = SH_C3_5 * z * (xx - yy); dBasis = SH_C3_5 * float3(2.0 * xz, -2.0 * yz, xx - yy); break;
        case 14u: basis = SH_C3_6 * x * (xx - 3.0 * yy); dBasis = SH_C3_6 * float3(3.0 * xx - 3.0 * yy, -6.0 * xy, 0.0); break;
        default:  basis = 0.0; dBasis = float3(0.0, 0.0, 0.0); break;
    }
}

uint activeShRestCoeffCount(uint shDegree)
{
    if (shDegree == 0u) return 0u;
    if (shDegree == 1u) return 3u;
    if (shDegree == 2u) return 8u;
    return 15u;
}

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

    bool dumpGrads = (root.flags & TRAIN_BWD_FLAG_DUMP_GRADS) != 0u;

    // 1. Vectorized 3 x uint4 loads of grad2D (48 B, 16-byte aligned); check hits in g2.w first to skip dead splats.
    uint gBase4 = splatIndex * 3u;
    uint4 g2 = rojoRHI::load<uint4>(root.grad2D, gBase4 + 2u);
    if (g2.w == 0u)
    {
        if (dumpGrads)
        {
            TrainParamGrad zeroGrad = {};
            rojoRHI::store<TrainParamGrad>(root.debugGrads, splatIndex, zeroGrad);
        }
        return;
    }

    TrainGaussian2D g = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIndex);
    if ((g.flags & TRAIN_FLAG_VISIBLE) == 0u)
    {
        if (dumpGrads)
        {
            TrainParamGrad zeroGrad = {};
            rojoRHI::store<TrainParamGrad>(root.debugGrads, splatIndex, zeroGrad);
        }
        return;
    }

    uint4 g0 = rojoRHI::load<uint4>(root.grad2D, gBase4 + 0u);
    uint4 g1 = rojoRHI::load<uint4>(root.grad2D, gBase4 + 1u);

    float invScale = root.invGradScale;
    float4 f0 = float4(asint(g0)) * invScale;
    float4 f1 = float4(asint(g1)) * invScale;
    float3 f2 = float3(asint(g2.xyz)) * invScale;

    float3 g_rgb = f0.xyz;
    float  g_o   = f0.w;
    float  m_u   = f1.x;
    float  m_v   = f1.y;
    float  a_u   = f1.z;
    float  a_y   = f1.w;
    float  m_uu  = f2.x;
    float  m_uv  = f2.y;
    float  m_vv  = f2.z;

    // 2. Exact algebraic map from (m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv) -> screenPos, absGrad, Sigma_filt.
    float g_sx   = TRAIN_TWO_LN2 * (g.s * m_u);
    float g_sy   = TRAIN_TWO_LN2 * (g.w * m_u + g.t * m_v);
    float abs_sx = TRAIN_TWO_LN2 * (g.s * a_u);
    float abs_sy = TRAIN_TWO_LN2 * (length(float2(g.w, g.t)) * a_y);

    // dL/dSigma_filt = 2 * (ln 2)^2 * L^T * [[m_uu, m_uv], [m_uv, m_vv]] * L (b gets factor 2 for symmetry).
    float dL_da_filt = TRAIN_TWO_LN2_SQ * (g.s * g.s * m_uu);
    float dL_db_filt = 2.0 * TRAIN_TWO_LN2_SQ * g.s * (g.w * m_uu + g.t * m_uv);
    float dL_dc_filt = TRAIN_TWO_LN2_SQ * (g.w * g.w * m_uu + 2.0 * g.w * g.t * m_uv + g.t * g.t * m_vv);

    // 3. Reload unconstrained FP32 master params & recompute K = J_pix * W * R * diag(scale) in registers.
    float4 posOp    = rojoRHI::load<float4>(root.posOpacity, splatIndex);
    float4 logScRaw = rojoRHI::load<float4>(root.logScale, splatIndex);
    float4 quatRaw  = rojoRHI::load<float4>(root.quat, splatIndex);
    float4 shDC     = rojoRHI::load<float4>(root.shDC, splatIndex);

    float3 pos = posOp.xyz;
    float opacityLogit = posOp.w;
    float baseOpacity = trainSigmoid(opacityLogit);
    float dL_dopacityLogit = (opacityLogit > -20.0 && opacityLogit < 20.0) ? (g_o * (1.0 - baseOpacity)) : 0.0;

    float invQNorm = rsqrt(max(dot(quatRaw, quatRaw), 1e-24));
    float4 q = quatRaw * invQNorm;
    float3 lsClamped = clamp(logScRaw.xyz, float3(root.minLogScale), float3(root.maxLogScale));
    float3 scale = exp(lsClamped);

    float4x4 view = matrixFromColumns(root.view0, root.view1, root.view2, root.view3);
    float3 viewPos = mul(view, float4(pos, 1.0)).xyz;
    float rz = 1.0 / viewPos.z;
    float2 lim = 1.3 * 0.5 * root.viewport / max(abs(root.focal), float2(1e-6, 1e-6));
    float ux = viewPos.x * rz;
    float uy = viewPos.y * rz;
    float tx = clamp(ux, -lim.x, lim.x);
    float ty = clamp(uy, -lim.y, lim.y);

    float3 W0 = view[0].xyz;
    float3 W1 = view[1].xyz;
    float3 W2 = view[2].xyz;
    float3 jw0 = (-root.focal.x * rz) * (W0 - tx * W2);
    float3 jw1 = (+root.focal.y * rz) * (W1 - ty * W2);
    float3x3 R = quatToMatrix(q);
    float3 k0 = mul(jw0, R) * scale;
    float3 k1 = mul(jw1, R) * scale;

    float aRaw = dot(k0, k0);
    float bRaw = dot(k0, k1);
    float cRaw = dot(k1, k1);

    // 4. Exact 5-line EWA +0.3 low-pass filter compensation Jacobian.
    float dL_da = dL_da_filt;
    float dL_db = dL_db_filt;
    float dL_dc = dL_dc_filt;
    if (root.enableSplatFilter != 0u)
    {
        float aFilt = aRaw + TRAIN_EWA_EPS;
        float bFilt = bRaw;
        float cFilt = cRaw + TRAIN_EWA_EPS;
        float detRaw  = max(aRaw * cRaw - bRaw * bRaw, 0.0);
        float detFilt = max(aFilt * cFilt - bFilt * bFilt, 1e-20);
        float invDetRaw  = (detRaw > 1e-12) ? (1.0 / detRaw) : 0.0;
        float invDetFilt = 1.0 / max(detFilt, 1e-12);
        float r = 0.5 * g_o;
        dL_da += r * (cRaw * invDetRaw - cFilt * invDetFilt);
        dL_db += 2.0 * r * (-bRaw * invDetRaw + bFilt * invDetFilt);
        dL_dc += r * (aRaw * invDetRaw - aFilt * invDetFilt);
    }

    // 5. Factored 2x3 K = [k0^T; k1^T] backward -> logScale, quat (x, y, z, w), and world pos.
    float3 dL_dk0 = (2.0 * dL_da) * k0 + dL_db * k1;
    float3 dL_dk1 = (2.0 * dL_dc) * k1 + dL_db * k0;

    // 5a. dL/dlogScale (masked to 0 when clamped at minLogScale/maxLogScale).
    float3 dL_dlogScale = dL_dk0 * k0 + dL_dk1 * k1;
    if (logScRaw.x <= root.minLogScale || logScRaw.x >= root.maxLogScale) dL_dlogScale.x = 0.0;
    if (logScRaw.y <= root.minLogScale || logScRaw.y >= root.maxLogScale) dL_dlogScale.y = 0.0;
    if (logScRaw.z <= root.minLogScale || logScRaw.z >= root.maxLogScale) dL_dlogScale.z = 0.0;

    // 5b. dL/dR[r][c] = scale[c] * (dL_dk0[c] * jw0[r] + dL_dk1[c] * jw1[r]) -> dL/dquat (x, y, z, w).
    float3 s0 = scale * dL_dk0;
    float3 s1 = scale * dL_dk1;
    float3 dR0 = jw0.x * s0 + jw1.x * s1;
    float3 dR1 = jw0.y * s0 + jw1.y * s1;
    float3 dR2 = jw0.z * s0 + jw1.z * s1;

    float qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    float s01 = dR0.y + dR1.x;
    float s02 = dR0.z + dR2.x;
    float s12 = dR1.z + dR2.y;
    float k21_12 = dR2.y - dR1.z;
    float k02_20 = dR0.z - dR2.x;
    float k10_01 = dR1.x - dR0.y;

    float4 dL_dq = float4(
        2.0 * (qy * s01 + qz * s02 + qw * k21_12) - 4.0 * qx * (dR1.y + dR2.z),
        2.0 * (qx * s01 + qz * s12 + qw * k02_20) - 4.0 * qy * (dR0.x + dR2.z),
        2.0 * (qx * s02 + qy * s12 + qw * k10_01) - 4.0 * qz * (dR0.x + dR1.y),
        2.0 * (qx * k21_12 + qy * k02_20 + qz * k10_01)
    );
    float4 dL_dquatRaw = (dL_dq - dot(dL_dq, q) * q) * invQNorm;

    // 5c. dL/djw0, dL/djw1 + screenPos (g_sx, g_sy) -> dL/dviewPos -> dL/dpos.
    float3 dL_djw0 = mul(R, s0);
    float3 dL_djw1 = mul(R, s1);

    float dL_dtx = (root.focal.x * rz) * dot(dL_djw0, W2);
    float dL_dty = (-root.focal.y * rz) * dot(dL_djw1, W2);
    float dL_dux = (abs(ux) <= lim.x) ? dL_dtx : 0.0;
    float dL_duy = (abs(uy) <= lim.y) ? dL_dty : 0.0;

    float radial = aRaw * dL_da + bRaw * dL_db + cRaw * dL_dc;
    float dL_dvx = (dL_dux - root.focal.x * g_sx) * rz;
    float dL_dvy = (dL_duy + root.focal.y * g_sy) * rz;
    float dL_dvz = -2.0 * rz * radial
                   + (-dL_dux * ux - dL_duy * uy + root.focal.x * g_sx * ux - root.focal.y * g_sy * uy) * rz;

    float3 dL_dpos = dL_dvx * W0 + dL_dvy * W1 + dL_dvz * W2;

    // 6. Vectorized SH backward (3/6/12 x float4 loads, cached in shVal[] to avoid reloading during Adam).
    float3 dRGB = float3(
        ((g.flags & TRAIN_FLAG_POS_R) != 0u) ? g_rgb.x : 0.0,
        ((g.flags & TRAIN_FLAG_POS_G) != 0u) ? g_rgb.y : 0.0,
        ((g.flags & TRAIN_FLAG_POS_B) != 0u) ? g_rgb.z : 0.0
    );
    float3 dL_dshDC = TRAIN_SH_C0 * dRGB;

    uint shCoeffs = activeShRestCoeffCount(root.activeShDegree);
    uint shBase4 = splatIndex * 12u;

    float3 shVal[TRAIN_SH_REST_COEFFS];
    float3 dShRestLocal[TRAIN_SH_REST_COEFFS];
    [unroll]
    for (uint k = 0u; k < TRAIN_SH_REST_COEFFS; ++k)
    {
        shVal[k] = float3(0.0, 0.0, 0.0);
        dShRestLocal[k] = float3(0.0, 0.0, 0.0);
    }

    float3 shV2Tail = float3(0.0, 0.0, 0.0);
    float3 shV11Tail = float3(0.0, 0.0, 0.0);
    if (root.activeShDegree >= 1u)
    {
        float4 v0 = rojoRHI::load<float4>(root.shRest, shBase4 + 0u);
        float4 v1 = rojoRHI::load<float4>(root.shRest, shBase4 + 1u);
        float4 v2 = rojoRHI::load<float4>(root.shRest, shBase4 + 2u);
        shVal[0] = v0.xyz;
        shVal[1] = float3(v0.w, v1.xy);
        shVal[2] = float3(v1.zw, v2.x);
        shV2Tail = v2.yzw;

        if (root.activeShDegree >= 2u)
        {
            float4 v3 = rojoRHI::load<float4>(root.shRest, shBase4 + 3u);
            float4 v4 = rojoRHI::load<float4>(root.shRest, shBase4 + 4u);
            float4 v5 = rojoRHI::load<float4>(root.shRest, shBase4 + 5u);
            shVal[3] = v2.yzw;
            shVal[4] = v3.xyz;
            shVal[5] = float3(v3.w, v4.xy);
            shVal[6] = float3(v4.zw, v5.x);
            shVal[7] = v5.yzw;

            if (root.activeShDegree >= 3u)
            {
                float4 v6  = rojoRHI::load<float4>(root.shRest, shBase4 + 6u);
                float4 v7  = rojoRHI::load<float4>(root.shRest, shBase4 + 7u);
                float4 v8  = rojoRHI::load<float4>(root.shRest, shBase4 + 8u);
                float4 v9  = rojoRHI::load<float4>(root.shRest, shBase4 + 9u);
                float4 v10 = rojoRHI::load<float4>(root.shRest, shBase4 + 10u);
                float4 v11 = rojoRHI::load<float4>(root.shRest, shBase4 + 11u);
                shVal[8]  = v6.xyz;
                shVal[9]  = float3(v6.w, v7.xy);
                shVal[10] = float3(v7.zw, v8.x);
                shVal[11] = v8.yzw;
                shVal[12] = v9.xyz;
                shVal[13] = float3(v9.w, v10.xy);
                shVal[14] = float3(v10.zw, v11.x);
                shV11Tail = v11.yzw;
            }
        }
    }

    if (shCoeffs > 0u)
    {
        float3 diff = root.cameraPos.xyz - pos;
        float invDirLen = rsqrt(max(dot(diff, diff), 1e-24));
        float3 viewDir = diff * invDirLen;

        float3 dL_ddir = float3(0.0, 0.0, 0.0);
        for (uint k = 0u; k < shCoeffs; ++k)
        {
            float basis;
            float3 dBasis;
            shBasisAndGrad(k, viewDir, basis, dBasis);
            dShRestLocal[k] = basis * dRGB;
            dL_ddir += dBasis * dot(shVal[k], dRGB);
        }

        // viewDir = normalize(cameraPos - pos) => d(viewDir)/d(pos) = -(I - dir*dir^T) / ||cameraPos - pos||
        dL_dpos -= (dL_ddir - dot(dL_ddir, viewDir) * viewDir) * invDirLen;
    }

    // 7. Accumulate screen-space gradient stats for Stage 2 absGrad densification.
    if ((root.flags & TRAIN_BWD_FLAG_ACCUM_DENSIFY) != 0u)
    {
        float4 stats = rojoRHI::load<float4>(root.densifyStats, splatIndex);
        float2 ndcG    = float2(g_sx * root.ndcGradScaleX, g_sy * root.ndcGradScaleY);
        float2 ndcAbsG = float2(abs_sx * root.ndcGradScaleX, abs_sy * root.ndcGradScaleY);
        stats.x += length(ndcG);
        stats.y += length(ndcAbsG);
        stats.z += 1.0;
        rojoRHI::store<float4>(root.densifyStats, splatIndex, stats);
    }

    // 7b. Optional regularization gradients (opacity entropy, isotropic scale, and 2DGS flat-surfel shortest-axis L1).
    if ((root.flags & TRAIN_BWD_FLAG_ENABLE_REG) != 0u)
    {
        dL_dopacityLogit += opacityEntropyRegGrad(opacityLogit, root.opacityRegWeight);
        dL_dlogScale     += scaleRegGrad(logScRaw.xyz, root.scaleRegWeight);
        dL_dlogScale     += flatScaleRegGrad(logScRaw.xyz, root.flatScaleRegWeight, root.flatScaleMin);
    }

    // 8. Optional raw analytical gradient dump (used by finite-difference unit tests).
    if (dumpGrads)
    {
        TrainParamGrad outGrad = {};
        outGrad.dPosOpacity = float4(dL_dpos, dL_dopacityLogit);
        outGrad.dLogScale   = float4(dL_dlogScale, 0.0);
        outGrad.dQuat       = dL_dquatRaw;
        outGrad.dShDC       = float4(dL_dshDC, 0.0);
        [unroll]
        for (uint k = 0u; k < TRAIN_SH_REST_COEFFS; ++k)
        {
            outGrad.dShRest[k * 3u + 0u] = dShRestLocal[k].x;
            outGrad.dShRest[k * 3u + 1u] = dShRestLocal[k].y;
            outGrad.dShRest[k * 3u + 2u] = dShRestLocal[k].z;
        }
        rojoRHI::store<TrainParamGrad>(root.debugGrads, splatIndex, outGrad);
    }

    // 9. Fused sparse FP16 (m, sqrt(v)) Adam update with vectorized 3 x uint4 adamGeom & 3/6/12 x float4 shRest.
    if ((root.flags & TRAIN_BWD_FLAG_SKIP_ADAM) == 0u)
    {
        uint geomBase4 = splatIndex * 3u;
        uint4 ag0 = rojoRHI::load<uint4>(root.adamGeom, geomBase4 + 0u);
        uint4 ag1 = rojoRHI::load<uint4>(root.adamGeom, geomBase4 + 1u);
        uint4 ag2 = rojoRHI::load<uint4>(root.adamGeom, geomBase4 + 2u);

        uint splatStep = ag2.w + 1u;
        float invBc1     = 1.0 / max(1.0 - pow(root.beta1, float(splatStep)), 1e-7);
        float invSqrtBc2 = rsqrt(max(1.0 - pow(root.beta2, float(splatStep)), 1e-7));

        uint m0 = ag0.x, m1 = ag0.y, m2 = ag0.z, m3 = ag0.w;
        posOp.x = adamStepScalar(posOp.x, dL_dpos.x,        m0, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.y = adamStepScalar(posOp.y, dL_dpos.y,        m1, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.z = adamStepScalar(posOp.z, dL_dpos.z,        m2, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.w = adamStepScalar(posOp.w, dL_dopacityLogit, m3, root.lrOpacity, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        rojoRHI::store<float4>(root.posOpacity, splatIndex, posOp);
        rojoRHI::store<uint4>(root.adamGeom, geomBase4 + 0u, uint4(m0, m1, m2, m3));

        uint m4 = ag1.x, m5 = ag1.y, m6 = ag1.z, m7 = ag1.w;
        logScRaw.x = clamp(adamStepScalar(logScRaw.x, dL_dlogScale.x, m4, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        logScRaw.y = clamp(adamStepScalar(logScRaw.y, dL_dlogScale.y, m5, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        logScRaw.z = clamp(adamStepScalar(logScRaw.z, dL_dlogScale.z, m6, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        rojoRHI::store<float4>(root.logScale, splatIndex, logScRaw);

        uint m8 = ag2.x, m9 = ag2.y, m10 = ag2.z;
        quatRaw.x = adamStepScalar(quatRaw.x, dL_dquatRaw.x, m7,  root.lrQuat, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        quatRaw.y = adamStepScalar(quatRaw.y, dL_dquatRaw.y, m8,  root.lrQuat, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        quatRaw.z = adamStepScalar(quatRaw.z, dL_dquatRaw.z, m9,  root.lrQuat, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        quatRaw.w = adamStepScalar(quatRaw.w, dL_dquatRaw.w, m10, root.lrQuat, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        float newQNormSq = dot(quatRaw, quatRaw);
        if (newQNormSq > 1e-20)
        {
            quatRaw *= rsqrt(newQNormSq);
        }
        rojoRHI::store<float4>(root.quat, splatIndex, quatRaw);
        rojoRHI::store<uint4>(root.adamGeom, geomBase4 + 1u, uint4(m4, m5, m6, m7));
        rojoRHI::store<uint4>(root.adamGeom, geomBase4 + 2u, uint4(m8, m9, m10, splatStep));

        uint2 dcMom = rojoRHI::load<uint2>(root.adamShDC, splatIndex);
        shDC.xyz = adamStepRgbSharedV(shDC.xyz, dL_dshDC, dcMom, root.lrShDC, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        rojoRHI::store<float4>(root.shDC, splatIndex, shDC);
        rojoRHI::store<uint2>(root.adamShDC, splatIndex, dcMom);

        if (shCoeffs > 0u)
        {
            uint shMomBase = splatIndex * TRAIN_ADAM_SH_REST_UINT2S;
            for (uint k = 0u; k < shCoeffs; ++k)
            {
                uint2 shMom = rojoRHI::load<uint2>(root.adamShRest, shMomBase + k);
                shVal[k] = adamStepRgbSharedV(shVal[k], dShRestLocal[k], shMom, root.lrShRest,
                                              root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
                rojoRHI::store<uint2>(root.adamShRest, shMomBase + k, shMom);
            }

            rojoRHI::store<float4>(root.shRest, shBase4 + 0u, float4(shVal[0], shVal[1].x));
            rojoRHI::store<float4>(root.shRest, shBase4 + 1u, float4(shVal[1].yz, shVal[2].xy));
            if (root.activeShDegree == 1u)
            {
                rojoRHI::store<float4>(root.shRest, shBase4 + 2u, float4(shVal[2].z, shV2Tail));
            }
            else
            {
                rojoRHI::store<float4>(root.shRest, shBase4 + 2u, float4(shVal[2].z, shVal[3]));
                rojoRHI::store<float4>(root.shRest, shBase4 + 3u, float4(shVal[4], shVal[5].x));
                rojoRHI::store<float4>(root.shRest, shBase4 + 4u, float4(shVal[5].yz, shVal[6].xy));
                rojoRHI::store<float4>(root.shRest, shBase4 + 5u, float4(shVal[6].z, shVal[7]));

                if (root.activeShDegree >= 3u)
                {
                    rojoRHI::store<float4>(root.shRest, shBase4 + 6u,  float4(shVal[8], shVal[9].x));
                    rojoRHI::store<float4>(root.shRest, shBase4 + 7u,  float4(shVal[9].yz, shVal[10].xy));
                    rojoRHI::store<float4>(root.shRest, shBase4 + 8u,  float4(shVal[10].z, shVal[11]));
                    rojoRHI::store<float4>(root.shRest, shBase4 + 9u,  float4(shVal[12], shVal[13].x));
                    rojoRHI::store<float4>(root.shRest, shBase4 + 10u, float4(shVal[13].yz, shVal[14].xy));
                    rojoRHI::store<float4>(root.shRest, shBase4 + 11u, float4(shVal[14].z, shV11Tail));
                }
            }
        }
    }
}
