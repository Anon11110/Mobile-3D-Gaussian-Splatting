// Differentiable 32x16 super-tile backward rasterizer — portable TGSM binary-tree reduction fallback.
// Zero wave ops (zero GroupNonUniform* SPIR-V capabilities), zero Float16, ~9.2 KB TGSM (<= 16 KB Android floor).
// Evaluates 4x32 threads of 2x2 pixel quads across the four 16x8 sub-tiles, reduces each 32-thread sub-tile in
// parallel (5-step tree), and scatters with subClamp = 0.25 * tileGradClamp for exact parity with TrainBackwardTileWave.

import RojoRHI;
import TrainTypes;

static const uint  BWD_PORT_BATCH     = 64u;
static const uint  BWD_FLAG_NO_ABSGRD = 1u << 0;
static const float MIN_LOG2_ALPHA     = -7.994353436858858;  // log2(1 / 255)
static const float LOG2_MAX_ALPHA     = -0.01449956969511509; // log2(0.99)

groupshared uint   sBwdPacked[BWD_PORT_BATCH];
groupshared float4 sBwdPosSW[BWD_PORT_BATCH];
groupshared float2 sBwdTLogOp[BWD_PORT_BATCH];
groupshared float4 sBwdColNw[BWD_PORT_BATCH];
groupshared float  sBwdNt[BWD_PORT_BATCH];
groupshared float  sPortableRed[TRAIN_TILE_THREADS][GRAD2D_STRIDE];
groupshared uint   sSubMaxLast[4];

void accumPixelBackwardPort(
    bool active, float log2Alpha, float u, float v,
    float3 color, float nw, float nt, float3 dL_dC, bool wantAbsGrad,
    inout float T, inout float rec,
    inout float3 g_rgb, inout float g_o,
    inout float m_u, inout float m_v,
    inout float a_u, inout float a_y,
    inout float m_uu, inout float m_uv, inout float m_vv,
    inout bool hit)
{
    if (!active || log2Alpha < MIN_LOG2_ALPHA)
    {
        return;
    }
    bool clamped = (log2Alpha > LOG2_MAX_ALPHA);
    float alpha = exp2(min(log2Alpha, LOG2_MAX_ALPHA));
    T = min(T * rcp(1.0 - alpha), 1.0);
    float wContrib = alpha * T;

    g_rgb += wContrib * dL_dC;
    float delta = dot(color, dL_dC) - rec;
    rec = fma(alpha, delta, rec);

    float d_p = clamped ? 0.0 : (wContrib * delta);
    float mu = u * d_p;
    float mv = v * d_p;
    g_o  += d_p;
    m_u  += mu;
    m_v  += mv;
    if (wantAbsGrad)
    {
        a_u += abs(mu);
        a_y += abs((nw * u + nt * v) * d_p);
    }
    m_uu += u * mu;
    m_uv += u * mv;
    m_vv += v * mv;
    hit = true;
}

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainBackwardTilePortable(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    TrainBackwardTileRoot root = rojoRHI::root<TrainBackwardTileRoot>();
    uint4 args = rojoRHI::load<uint4>(root.tileArgs, 0u);
    uint rank = group.y * args.x + group.x;
    if (rank >= args.w)
    {
        return;
    }

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    int2 range = rojoRHI::load<int2>(root.tileRanges, tileId);
    if (range.x < 0 || range.y <= range.x)
    {
        return;
    }

    uint subId = lid >> 5;
    uint subX  = subId & 1u;
    uint subY  = subId >> 1;
    uint lane  = lid & 31u;
    uint tx    = lane & 7u;
    uint ty    = lane >> 3;
    uint mySubBit = 1u << subId;

    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint2 pix00 = uint2(tileX * TRAIN_SUPERTILE_WIDTH + subX * TRAIN_SUBTILE_WIDTH + tx * 2u,
                        tileY * TRAIN_SUPERTILE_HEIGHT + subY * TRAIN_SUBTILE_HEIGHT + ty * 2u);
    float2 pix00Center = float2(float(pix00.x) + 0.5, float(pix00.y) + 0.5);

    bool inX0 = pix00.x < root.size.x;
    bool inX1 = (pix00.x + 1u) < root.size.x;
    bool inY0 = pix00.y < root.size.y;
    bool inY1 = (pix00.y + 1u) < root.size.y;

    uint last00 = 0u, last10 = 0u, last01 = 0u, last11 = 0u;
    float t00 = 1.0, t10 = 1.0, t01 = 1.0, t11 = 1.0;
    float3 dL00 = float3(0.0, 0.0, 0.0), dL10 = float3(0.0, 0.0, 0.0);
    float3 dL01 = float3(0.0, 0.0, 0.0), dL11 = float3(0.0, 0.0, 0.0);

    if (inY0)
    {
        uint row0 = pix00.y * root.size.x;
        if (inX0)
        {
            uint px = row0 + pix00.x;
            last00 = rojoRHI::load<uint>(root.pixelLastContrib, px);
            t00    = rojoRHI::load<float4>(root.outColor, px).w;
            dL00   = rojoRHI::load<float4>(root.dL_dPixels, px).xyz;
        }
        if (inX1)
        {
            uint px = row0 + pix00.x + 1u;
            last10 = rojoRHI::load<uint>(root.pixelLastContrib, px);
            t10    = rojoRHI::load<float4>(root.outColor, px).w;
            dL10   = rojoRHI::load<float4>(root.dL_dPixels, px).xyz;
        }
    }
    if (inY1)
    {
        uint row1 = (pix00.y + 1u) * root.size.x;
        if (inX0)
        {
            uint px = row1 + pix00.x;
            last01 = rojoRHI::load<uint>(root.pixelLastContrib, px);
            t01    = rojoRHI::load<float4>(root.outColor, px).w;
            dL01   = rojoRHI::load<float4>(root.dL_dPixels, px).xyz;
        }
        if (inX1)
        {
            uint px = row1 + pix00.x + 1u;
            last11 = rojoRHI::load<uint>(root.pixelLastContrib, px);
            t11    = rojoRHI::load<float4>(root.outColor, px).w;
            dL11   = rojoRHI::load<float4>(root.dL_dPixels, px).xyz;
        }
    }

    float3 bg = root.bgColor.xyz;
    float rec00 = dot(bg, dL00);
    float rec10 = dot(bg, dL10);
    float rec01 = dot(bg, dL01);
    float rec11 = dot(bg, dL11);

    if (lid < 4u)
    {
        sSubMaxLast[lid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint quadMaxLast = max(max(last00, last10), max(last01, last11));
    if (quadMaxLast > 0u)
    {
        InterlockedMax(sSubMaxLast[subId], quadMaxLast);
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileLen = uint(range.y - range.x);
    uint subMax0 = min(sSubMaxLast[0], tileLen);
    uint subMax1 = min(sSubMaxLast[1], tileLen);
    uint subMax2 = min(sSubMaxLast[2], tileLen);
    uint subMax3 = min(sSubMaxLast[3], tileLen);
    uint tileActiveCount = max(max(subMax0, subMax1), max(subMax2, subMax3));
    if (tileActiveCount == 0u)
    {
        return;
    }

    float subClamp = root.tileGradClamp * 0.25;
    bool wantAbsGrad = (root.flags & BWD_FLAG_NO_ABSGRD) == 0u;
    uint subBase = subId << 5;

    int lastBatchOffset = int(((tileActiveCount - 1u) / BWD_PORT_BATCH) * BWD_PORT_BATCH);
    for (int batchOffset = lastBatchOffset; batchOffset >= 0; batchOffset -= int(BWD_PORT_BATCH))
    {
        int batchCount = min(int(BWD_PORT_BATCH), int(tileActiveCount) - batchOffset);
        if (int(lid) < batchCount)
        {
            uint packedVal = rojoRHI::load<uint>(root.sortedSplats, uint(range.x + batchOffset + int(lid)));
            uint splatIdx = packedVal & TRAIN_SPLAT_INDEX_MASK;
            TrainGaussian2D g = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIdx);

            float2 wt = float2(g.w, g.t);
            float invWt = wantAbsGrad ? rsqrt(max(dot(wt, wt), 1e-24)) : 0.0;
            sBwdPacked[lid] = packedVal;
            sBwdPosSW[lid]  = float4(g.screenPos.x, g.screenPos.y, g.s, g.w);
            sBwdTLogOp[lid] = float2(g.t, log2(max(g.opacity, 1e-20)));
            sBwdColNw[lid]  = float4(g.colorDepth.xyz, wt.x * invWt);
            sBwdNt[lid]     = wt.y * invWt;
        }
        GroupMemoryBarrierWithGroupSync();

        for (int j = batchCount - 1; j >= 0; --j)
        {
            uint localIdx = uint(batchOffset + j);
            uint packedVal = sBwdPacked[j];
            uint activeSubMask = packedVal >> TRAIN_SUBTILE_SHIFT;
            if (localIdx >= subMax0) activeSubMask &= ~1u;
            if (localIdx >= subMax1) activeSubMask &= ~2u;
            if (localIdx >= subMax2) activeSubMask &= ~4u;
            if (localIdx >= subMax3) activeSubMask &= ~8u;
            if (activeSubMask == 0u)
            {
                continue;
            }

            bool subActive = (activeSubMask & mySubBit) != 0u;
            float3 g_rgb = float3(0.0, 0.0, 0.0);
            float  g_o   = 0.0;
            float  m_u   = 0.0;
            float  m_v   = 0.0;
            float  a_u   = 0.0;
            float  a_y   = 0.0;
            float  m_uu  = 0.0;
            float  m_uv  = 0.0;
            float  m_vv  = 0.0;
            bool   hit   = false;

            if (subActive && (localIdx < quadMaxLast))
            {
                float4 posSW  = sBwdPosSW[j];
                float2 tLogOp = sBwdTLogOp[j];
                float dy0 = pix00Center.y - posSW.y;
                float v0  = tLogOp.x * dy0;
                float v1  = v0 + tLogOp.x;
                float pk0 = fma(-v0, v0, tLogOp.y);
                float pk1 = fma(-v1, v1, tLogOp.y);
                if (max(pk0, pk1) >= MIN_LOG2_ALPHA)
                {
                    float dx0 = pix00Center.x - posSW.x;
                    float gs  = posSW.z;
                    float gw  = posSW.w;
                    float u00 = fma(gs, dx0, gw * dy0);
                    float u10 = u00 + gs;
                    float u01 = u00 + gw;
                    float u11 = u01 + gs;

                    float la00 = fma(-u00, u00, pk0);
                    float la10 = fma(-u10, u10, pk0);
                    float la01 = fma(-u01, u01, pk1);
                    float la11 = fma(-u11, u11, pk1);
                    if (max(max(la00, la10), max(la01, la11)) >= MIN_LOG2_ALPHA)
                    {
                        float4 colNw = sBwdColNw[j];
                        float3 color = colNw.xyz;
                        float  nw    = colNw.w;
                        float  nt    = sBwdNt[j];

                        accumPixelBackwardPort(localIdx < last00, la00, u00, v0, color, nw, nt, dL00, wantAbsGrad,
                                               t00, rec00, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                        accumPixelBackwardPort(localIdx < last10, la10, u10, v0, color, nw, nt, dL10, wantAbsGrad,
                                               t10, rec10, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                        accumPixelBackwardPort(localIdx < last01, la01, u01, v1, color, nw, nt, dL01, wantAbsGrad,
                                               t01, rec01, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                        accumPixelBackwardPort(localIdx < last11, la11, u11, v1, color, nw, nt, dL11, wantAbsGrad,
                                               t11, rec11, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                    }
                }
            }

            if (subActive)
            {
                sPortableRed[lid][0]  = g_rgb.x;
                sPortableRed[lid][1]  = g_rgb.y;
                sPortableRed[lid][2]  = g_rgb.z;
                sPortableRed[lid][3]  = g_o;
                sPortableRed[lid][4]  = m_u;
                sPortableRed[lid][5]  = m_v;
                sPortableRed[lid][6]  = a_u;
                sPortableRed[lid][7]  = a_y;
                sPortableRed[lid][8]  = m_uu;
                sPortableRed[lid][9]  = m_uv;
                sPortableRed[lid][10] = m_vv;
                sPortableRed[lid][11] = hit ? 1.0 : 0.0;
            }
            GroupMemoryBarrierWithGroupSync();

            // 5-step binary tree reduction per 32-thread 16x8 sub-tile in parallel (zero wave ops).
            [unroll]
            for (uint stride = 16u; stride >= 1u; stride >>= 1)
            {
                if (subActive && lane < stride)
                {
                    uint dst = subBase + lane;
                    uint src = dst + stride;
                    [unroll]
                    for (uint f = 0u; f < GRAD2D_STRIDE; ++f)
                    {
                        sPortableRed[dst][f] += sPortableRed[src][f];
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }

            if (subActive && lane < GRAD2D_STRIDE && sPortableRed[subBase][GRAD2D_TILE_HITS] > 0.0)
            {
                float subSum = sPortableRed[subBase][lane];
                uint splatIdx = packedVal & TRAIN_SPLAT_INDEX_MASK;
                uint outAddr = splatIdx * GRAD2D_STRIDE + lane;
                if (lane < GRAD2D_TILE_HITS)
                {
                    int q = int(round(clamp(subSum, -subClamp, subClamp) * root.gradScale));
                    if (q != 0)
                    {
                        rojoRHI::atomicAdd(root.grad2D, outAddr, asuint(q));
                    }
                }
                else
                {
                    rojoRHI::atomicAdd(root.grad2D, outAddr, 1u);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
