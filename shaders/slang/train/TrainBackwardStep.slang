// Atomic-free per-splat backward projection + SH backward + fused FP16 (m, sqrt(v)) Adam update.
// Reads the 12 fixed-point int32 fields from grad2D (skipping invisible splats with hitCount == 0),
// converts dimensionless Cholesky (u, v) moments into exact screen/covariance gradients via 2*ln(2) and
// 2*(ln 2)^2 * L^T M L, applies the exact 5-line EWA +0.3 compensation Jacobian, backprops through
// factored 2x3 K = J_pix * W * R * diag(scale) and SH degrees 0..3 (including view-dir dL/dpos),
// accumulates densifyStats, optionally dumps raw gradients to debugGrads, and executes fused Adam.
// Owned by Track 1 (train-kernels-author); imports TrainAdam.slang (Track 2).

import RojoRHI;
import SplatProjection;
import TrainTypes;
import TrainAdam;

float3 loadShCoeffStep(rojoRHI::Addr shRest, uint splatBase, uint coeff)
{
    uint idx = splatBase + coeff * 3u;
    return float3(
        rojoRHI::load<float>(shRest, idx + 0u),
        rojoRHI::load<float>(shRest, idx + 1u),
        rojoRHI::load<float>(shRest, idx + 2u)
    );
}

void storeShCoeffStep(rojoRHI::Addr shRest, uint splatBase, uint coeff, float3 val)
{
    uint idx = splatBase + coeff * 3u;
    rojoRHI::store<float>(shRest, idx + 0u, val.x);
    rojoRHI::store<float>(shRest, idx + 1u, val.y);
    rojoRHI::store<float>(shRest, idx + 2u, val.z);
}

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
    uint gBase = splatIndex * GRAD2D_STRIDE;
    uint hits = rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_TILE_HITS);
    if (hits == 0u)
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

    // 1. Dequantize the 11 fixed-point dimensionless Cholesky (u, v) moments.
    float invScale = root.invGradScale;
    float3 g_rgb = float3(
        float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_RGB_R))) * invScale,
        float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_RGB_G))) * invScale,
        float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_RGB_B))) * invScale
    );
    float g_o  = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_OPACITY))) * invScale;
    float m_u  = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_MU)))      * invScale;
    float m_v  = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_MV)))      * invScale;
    float a_u  = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_AU)))      * invScale;
    float a_y  = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_AY)))      * invScale;
    float m_uu = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_MUU)))     * invScale;
    float m_uv = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_MUV)))     * invScale;
    float m_vv = float(asint(rojoRHI::load<uint>(root.grad2D, gBase + GRAD2D_MVV)))     * invScale;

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
    float3 dR0 = jw0.x * s0 + jw1.x * s1; // row 0 of dL/dR
    float3 dR1 = jw0.y * s0 + jw1.y * s1; // row 1 of dL/dR
    float3 dR2 = jw0.z * s0 + jw1.z * s1; // row 2 of dL/dR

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

    // 6. SH backward (applying forward ReLU clamp mask bits 0..2) + view-dir gradient into dL/dpos.
    float3 dRGB = float3(
        ((g.flags & TRAIN_FLAG_POS_R) != 0u) ? g_rgb.x : 0.0,
        ((g.flags & TRAIN_FLAG_POS_G) != 0u) ? g_rgb.y : 0.0,
        ((g.flags & TRAIN_FLAG_POS_B) != 0u) ? g_rgb.z : 0.0
    );
    float3 dL_dshDC = TRAIN_SH_C0 * dRGB;

    uint shCoeffs = activeShRestCoeffCount(root.activeShDegree);
    uint shBase = splatIndex * TRAIN_SH_REST_STRIDE;

    float3 diff = root.cameraPos.xyz - pos;
    float invDirLen = rsqrt(max(dot(diff, diff), 1e-24));
    float3 viewDir = diff * invDirLen;

    float3 dL_ddir = float3(0.0, 0.0, 0.0);
    float3 dShRestLocal[TRAIN_SH_REST_COEFFS];
    [unroll]
    for (uint k = 0u; k < TRAIN_SH_REST_COEFFS; ++k)
    {
        dShRestLocal[k] = float3(0.0, 0.0, 0.0);
    }

    for (uint k = 0u; k < shCoeffs; ++k)
    {
        float basis;
        float3 dBasis;
        shBasisAndGrad(k, viewDir, basis, dBasis);
        dShRestLocal[k] = basis * dRGB;
        float3 coeffVal = loadShCoeffStep(root.shRest, shBase, k);
        dL_ddir += dBasis * dot(coeffVal, dRGB);
    }

    // viewDir = normalize(cameraPos - pos) => d(viewDir)/d(pos) = -(I - dir*dir^T) / ||cameraPos - pos||
    if (shCoeffs > 0u)
    {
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

    // 9. Fused sparse FP16 (m, sqrt(v)) Adam update + optional opacity/scale regularization.
    if ((root.flags & TRAIN_BWD_FLAG_SKIP_ADAM) == 0u)
    {
        if ((root.flags & TRAIN_BWD_FLAG_ENABLE_REG) != 0u)
        {
            dL_dopacityLogit += opacityEntropyRegGrad(opacityLogit, root.opacityRegWeight);
            dL_dlogScale     += scaleRegGrad(logScRaw.xyz, root.scaleRegWeight);
        }

        uint geomBase = splatIndex * TRAIN_ADAM_GEOM_WORDS;
        uint splatStep = rojoRHI::load<uint>(root.adamGeom, geomBase + 11u) + 1u;
        rojoRHI::store<uint>(root.adamGeom, geomBase + 11u, splatStep);

        float invBc1     = 1.0 / max(1.0 - pow(root.beta1, float(splatStep)), 1e-7);
        float invSqrtBc2 = rsqrt(max(1.0 - pow(root.beta2, float(splatStep)), 1e-7));

        uint m0 = rojoRHI::load<uint>(root.adamGeom, geomBase + 0u);
        uint m1 = rojoRHI::load<uint>(root.adamGeom, geomBase + 1u);
        uint m2 = rojoRHI::load<uint>(root.adamGeom, geomBase + 2u);
        uint m3 = rojoRHI::load<uint>(root.adamGeom, geomBase + 3u);
        posOp.x = adamStepScalar(posOp.x, dL_dpos.x,        m0, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.y = adamStepScalar(posOp.y, dL_dpos.y,        m1, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.z = adamStepScalar(posOp.z, dL_dpos.z,        m2, root.lrPos,     root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        posOp.w = adamStepScalar(posOp.w, dL_dopacityLogit, m3, root.lrOpacity, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        rojoRHI::store<float4>(root.posOpacity, splatIndex, posOp);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 0u, m0);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 1u, m1);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 2u, m2);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 3u, m3);

        uint m4 = rojoRHI::load<uint>(root.adamGeom, geomBase + 4u);
        uint m5 = rojoRHI::load<uint>(root.adamGeom, geomBase + 5u);
        uint m6 = rojoRHI::load<uint>(root.adamGeom, geomBase + 6u);
        logScRaw.x = clamp(adamStepScalar(logScRaw.x, dL_dlogScale.x, m4, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        logScRaw.y = clamp(adamStepScalar(logScRaw.y, dL_dlogScale.y, m5, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        logScRaw.z = clamp(adamStepScalar(logScRaw.z, dL_dlogScale.z, m6, root.lrScale, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2), root.minLogScale, root.maxLogScale);
        rojoRHI::store<float4>(root.logScale, splatIndex, logScRaw);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 4u, m4);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 5u, m5);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 6u, m6);

        uint m7  = rojoRHI::load<uint>(root.adamGeom, geomBase + 7u);
        uint m8  = rojoRHI::load<uint>(root.adamGeom, geomBase + 8u);
        uint m9  = rojoRHI::load<uint>(root.adamGeom, geomBase + 9u);
        uint m10 = rojoRHI::load<uint>(root.adamGeom, geomBase + 10u);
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
        rojoRHI::store<uint>(root.adamGeom, geomBase + 7u,  m7);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 8u,  m8);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 9u,  m9);
        rojoRHI::store<uint>(root.adamGeom, geomBase + 10u, m10);

        uint2 dcMom = rojoRHI::load<uint2>(root.adamShDC, splatIndex);
        shDC.xyz = adamStepRgbSharedV(shDC.xyz, dL_dshDC, dcMom, root.lrShDC, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
        rojoRHI::store<float4>(root.shDC, splatIndex, shDC);
        rojoRHI::store<uint2>(root.adamShDC, splatIndex, dcMom);

        uint shMomBase = splatIndex * TRAIN_ADAM_SH_REST_UINT2S;
        for (uint k = 0u; k < shCoeffs; ++k)
        {
            uint2 shMom = rojoRHI::load<uint2>(root.adamShRest, shMomBase + k);
            float3 coeff = loadShCoeffStep(root.shRest, shBase, k);
            coeff = adamStepRgbSharedV(coeff, dShRestLocal[k], shMom, root.lrShRest, root.beta1, root.beta2, root.eps, invBc1, invSqrtBc2);
            storeShCoeffStep(root.shRest, shBase, k, coeff);
            rojoRHI::store<uint2>(root.adamShRest, shMomBase + k, shMom);
        }
    }
}
