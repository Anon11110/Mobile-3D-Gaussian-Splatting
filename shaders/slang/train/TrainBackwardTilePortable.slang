// Differentiable 16x8 tile backward rasterizer — portable TGSM binary-tree reduction fallback.
// Zero wave ops (zero GroupNonUniform* SPIR-V capabilities), zero Float16, ~12.8 KB TGSM (<= 16 KB Android floor).
// Matches TrainBackwardTileWave.slang math identically for full cross-backend parity.
// Owned by Track 1 (train-kernels-author).

import RojoRHI;
import TrainTypes;

groupshared uint            sBwdSplatIdx[TRAIN_TILE_THREADS];
groupshared TrainGaussian2D sBwdGauss[TRAIN_TILE_THREADS];
groupshared float           sPortableRed[TRAIN_TILE_THREADS][GRAD2D_STRIDE];
groupshared uint            sMaxLastContrib;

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

    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint lx = lid & (TRAIN_TILE_WIDTH - 1u);
    uint ly = lid / TRAIN_TILE_WIDTH;
    uint2 pix = uint2(tileX * TRAIN_TILE_WIDTH + lx, tileY * TRAIN_TILE_HEIGHT + ly);
    bool inBounds = (pix.x < root.size.x) && (pix.y < root.size.y);
    float2 pixCenter = float2(float(pix.x) + 0.5, float(pix.y) + 0.5);

    uint lastContrib = 0u;
    float T = 1.0;
    float3 dL_dC = float3(0.0, 0.0, 0.0);
    if (inBounds)
    {
        uint px = pix.y * root.size.x + pix.x;
        lastContrib = rojoRHI::load<uint>(root.pixelLastContrib, px);
        T = rojoRHI::load<float4>(root.outColor, px).w;
        dL_dC = rojoRHI::load<float4>(root.dL_dPixels, px).xyz;
    }
    float rec = dot(root.bgColor.xyz, dL_dC);

    if (lid == 0u)
    {
        sMaxLastContrib = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lastContrib > 0u)
    {
        InterlockedMax(sMaxLastContrib, lastContrib);
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileActiveCount = min(sMaxLastContrib, uint(range.y - range.x));
    if (tileActiveCount == 0u)
    {
        return;
    }

    int lastBatchOffset = int(((tileActiveCount - 1u) / TRAIN_TILE_THREADS) * TRAIN_TILE_THREADS);
    for (int batchOffset = lastBatchOffset; batchOffset >= 0; batchOffset -= int(TRAIN_TILE_THREADS))
    {
        int batchCount = min(int(TRAIN_TILE_THREADS), int(tileActiveCount) - batchOffset);
        if (int(lid) < batchCount)
        {
            uint splatIdx = rojoRHI::load<uint>(root.sortedSplats, uint(range.x + batchOffset + int(lid)));
            sBwdSplatIdx[lid] = splatIdx;
            sBwdGauss[lid] = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIdx);
        }
        GroupMemoryBarrierWithGroupSync();

        for (int j = batchCount - 1; j >= 0; --j)
        {
            TrainGaussian2D g = sBwdGauss[j];
            uint localIdx = uint(batchOffset + j);

            float3 g_rgb = float3(0.0, 0.0, 0.0);
            float  g_o   = 0.0;
            float  m_u   = 0.0;
            float  m_v   = 0.0;
            float  a_u   = 0.0;
            float  a_y   = 0.0;
            float  m_uu  = 0.0;
            float  m_uv  = 0.0;
            float  m_vv  = 0.0;
            float  hit   = 0.0;

            if (inBounds && localIdx < lastContrib)
            {
                float dx = pixCenter.x - g.screenPos.x;
                float dy = pixCenter.y - g.screenPos.y;
                float u = fma(g.s, dx, g.w * dy);
                float v = g.t * dy;
                float alphaRaw = g.opacity * exp2(-(u * u + v * v));
                if (alphaRaw >= TRAIN_MIN_ALPHA)
                {
                    bool clamped = (alphaRaw > TRAIN_MAX_ALPHA);
                    float alpha = min(alphaRaw, TRAIN_MAX_ALPHA);
                    T = min(T / max(1.0 - alpha, 1e-6), 1.0);
                    float wContrib = alpha * T;

                    g_rgb = wContrib * dL_dC;
                    float delta = dot(g.colorDepth.xyz, dL_dC) - rec;
                    rec = fma(alpha, delta, rec);

                    float d_p = clamped ? 0.0 : (wContrib * delta);
                    g_o  = d_p;
                    m_u  = u * d_p;
                    m_v  = v * d_p;
                    a_u  = abs(m_u);
                    float2 wt = float2(g.w, g.t);
                    float invWt = rsqrt(max(dot(wt, wt), 1e-24));
                    a_y  = abs((wt.x * invWt * u + wt.y * invWt * v) * d_p);
                    m_uu = u * m_u;
                    m_uv = u * m_v;
                    m_vv = v * m_v;
                    hit  = 1.0;
                }
            }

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
            sPortableRed[lid][11] = hit;
            GroupMemoryBarrierWithGroupSync();

            // 7-step binary tree reduction over 128 threads (zero wave ops).
            [unroll]
            for (uint stride = TRAIN_TILE_THREADS >> 1; stride >= 1u; stride >>= 1)
            {
                if (lid < stride)
                {
                    [unroll]
                    for (uint f = 0u; f < GRAD2D_STRIDE; ++f)
                    {
                        sPortableRed[lid][f] += sPortableRed[lid + stride][f];
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }

            if (lid < GRAD2D_STRIDE)
            {
                float tileSum = sPortableRed[0][lid];
                uint splatIdx = sBwdSplatIdx[j];
                uint outAddr = splatIdx * GRAD2D_STRIDE + lid;
                if (lid < GRAD2D_TILE_HITS)
                {
                    int q = int(round(clamp(tileSum, -root.tileGradClamp, root.tileGradClamp) * root.gradScale));
                    if (q != 0)
                    {
                        rojoRHI::atomicAdd(root.grad2D, outAddr, asuint(q));
                    }
                }
                else if (tileSum > 0.0)
                {
                    rojoRHI::atomicAdd(root.grad2D, outAddr, 1u);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
