// Differentiable 16x8 tile backward rasterizer — WaveActiveSum accelerated path (Capabilities::waveOps == true).
// Separate file from TrainBackwardTilePortable.slang so non-wave devices never load GroupNonUniform capabilities.
// Accumulates scale-invariant dimensionless Cholesky (u, v) moments + pixel-wise absGrad, reduces across waves
// in uniform control flow via RojoRHI v1.5.0's covered WaveActiveSum, and scatters 12 clamped int32 fixed-point
// values via rojoRHI::atomicAdd into grad2D. (~8.2 KB TGSM << 16 KB floor).
// Owned by Track 1 (train-kernels-author).

import RojoRHI;
import TrainTypes;

static const uint MAX_WAVES_PER_TILE = 16u; // Supports wave sizes >= 8 (8, 16, 32, 64, 128)

groupshared uint            sBwdSplatIdx[TRAIN_TILE_THREADS];
groupshared TrainGaussian2D sBwdGauss[TRAIN_TILE_THREADS];
groupshared float           sWaveRed[2][MAX_WAVES_PER_TILE][GRAD2D_STRIDE];
groupshared uint            sMaxLastContrib;

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainBackwardTileWave(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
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

    uint waveSize = max(WaveGetLaneCount(), 8u);
    uint waveIdx = lid / waveSize;
    uint numWaves = min((TRAIN_TILE_THREADS + waveSize - 1u) / waveSize, MAX_WAVES_PER_TILE);
    uint redParity = 0u;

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

        // Reverse order through the batch in uniform control flow across all 128 lanes.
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

            // Uniform WaveActiveSum across all lanes of each wave (3 float4 ops for all 11 moments + hit flag).
            float4 sum0 = WaveActiveSum(float4(g_rgb.x, g_rgb.y, g_rgb.z, g_o));
            float4 sum1 = WaveActiveSum(float4(m_u, m_v, a_u, a_y));
            float4 sum2 = WaveActiveSum(float4(m_uu, m_uv, m_vv, hit));

            if (WaveIsFirstLane() && waveIdx < MAX_WAVES_PER_TILE)
            {
                sWaveRed[redParity][waveIdx][0]  = sum0.x;
                sWaveRed[redParity][waveIdx][1]  = sum0.y;
                sWaveRed[redParity][waveIdx][2]  = sum0.z;
                sWaveRed[redParity][waveIdx][3]  = sum0.w;
                sWaveRed[redParity][waveIdx][4]  = sum1.x;
                sWaveRed[redParity][waveIdx][5]  = sum1.y;
                sWaveRed[redParity][waveIdx][6]  = sum1.z;
                sWaveRed[redParity][waveIdx][7]  = sum1.w;
                sWaveRed[redParity][waveIdx][8]  = sum2.x;
                sWaveRed[redParity][waveIdx][9]  = sum2.y;
                sWaveRed[redParity][waveIdx][10] = sum2.z;
                sWaveRed[redParity][waveIdx][11] = sum2.w;
            }
            GroupMemoryBarrierWithGroupSync();

            // 12 threads sum across waves in parallel and issue 1 clamped fixed-point int32 atomicAdd per field.
            if (lid < GRAD2D_STRIDE)
            {
                float tileSum = 0.0;
                for (uint wIdx = 0u; wIdx < numWaves; ++wIdx)
                {
                    tileSum += sWaveRed[redParity][wIdx][lid];
                }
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
            redParity ^= 1u;
        }
        // Protect sBwdSplatIdx / sBwdGauss before next reverse batch overwrites them.
        GroupMemoryBarrierWithGroupSync();
    }
}
