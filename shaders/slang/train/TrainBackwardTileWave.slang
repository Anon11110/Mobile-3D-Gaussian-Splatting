// Differentiable 32x16 super-tile backward rasterizer — barrier-free wave-accelerated path (Capabilities::waveOps).
// Separate file from TrainBackwardTilePortable.slang so non-wave devices never load GroupNonUniform capabilities.
// Partitions 128 threads into wave-contiguous 2x2 pixel quads across the four 16x8 sub-tiles (exact 4x32 on Wave32,
// and wave-size-agnostic across Wave4..Wave128 and partial waves per RojoRHI v1.5.0 wave spec).
// Walks reverse batches of 64 splats with ZERO per-splat workgroup barriers (only 2 barriers per 64-splat batch),
// zero-atomic Wave32 subMask build, log2(opacity)-fused early vertical/quad reject (zero exp2 on misses),
// WaveActiveCountBits(hit) early skip BEFORE the float WaveActiveSums, optional absGrad skip when !accumDensify,
// and straight-line 12-lane parallel atomicAdd scatter (with WaveIsFirstLane fallback when wavePop < 12).
// Uses ONLY RojoRHI's 7 covered wave ops, zero Float16, ~4.2 KB TGSM (<< 16 KB Android Vulkan 1.3 floor).

import RojoRHI;
import TrainTypes;

static const uint  BWD_BATCH_SIZE     = 64u;
static const uint  BWD_FLAG_NO_ABSGRD = 1u << 0; // Skip absGrad (a_u, a_y) wave sums & atomics when !accumDensify
static const float MIN_LOG2_ALPHA     = -7.994353436858858;  // log2(1 / 255)
static const float LOG2_MAX_ALPHA     = -0.01449956969511509; // log2(0.99)

struct BwdTileGauss
{
    float4 posSW;       // (screenPos.x, screenPos.y, s, w)
    float4 tLogOpNwNt;  // (t, log2(opacity), nw, nt)
    float3 color;       // (r, g, b)
};

groupshared uint         sBwdPacked[BWD_BATCH_SIZE];
groupshared BwdTileGauss sBwdGauss[BWD_BATCH_SIZE];
groupshared uint         sBwdSubMask[2][4][2];
groupshared uint         sWaveSums[TRAIN_TILE_THREADS];
groupshared uint         sWaveMaxLast[TRAIN_TILE_THREADS];
groupshared uint         sWaveCounter;
groupshared uint         sTileMaxLast;

void accumPixelBackward(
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
    // alpha <= 0.99 => (1.0 - alpha) >= 0.01 strictly.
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

void scatterGradField(rojoRHI::Addr grad2D, uint addr, float val, float maxMag, float gradScale)
{
    int q = int(round(clamp(val, -maxMag, maxMag) * gradScale));
    if (q != 0)
    {
        rojoRHI::atomicAdd(grad2D, addr, asuint(q));
    }
}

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

    // Assign a wave-uniform wave index and a bijective wave-contiguous tid in [0, 127].
    sWaveSums[lid] = 0u;
    sWaveMaxLast[lid] = 0u;
    if (lid < 8u)
    {
        sBwdSubMask[0][lid >> 1][lid & 1u] = 0u;
    }
    if (lid == 0u)
    {
        sWaveCounter = 0u;
        sTileMaxLast = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint wave = 0u;
    if (WaveIsFirstLane())
    {
        InterlockedAdd(sWaveCounter, 1u, wave);
    }
    wave = WaveReadLaneFirst(wave);

    uint wavePop = WaveActiveSum(1u);
    uint laneInWave = WavePrefixSum(1u);
    if (WaveIsFirstLane())
    {
        sWaveSums[wave] = wavePop;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid == 0u)
    {
        uint numWaves = sWaveCounter;
        uint acc = 0u;
        for (uint i = 0u; i < numWaves; ++i)
        {
            uint count = sWaveSums[i];
            sWaveSums[i] = acc;
            acc += count;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Strictly workgroup-uniform: true iff the 128 threads form 4 exact 32-lane waves (tid == wave * 32 + laneInWave).
    bool fastMask32 = (sWaveCounter == 4u) && (sWaveSums[1] == 32u) && (sWaveSums[2] == 64u) && (sWaveSums[3] == 96u);
    uint tid = sWaveSums[wave] + laneInWave;
    uint subId = tid >> 5;
    uint mySubBit = 1u << subId;
    uint waveSubBits = (WaveActiveCountBits(subId == 0u) > 0u ? 1u : 0u) |
                       (WaveActiveCountBits(subId == 1u) > 0u ? 2u : 0u) |
                       (WaveActiveCountBits(subId == 2u) > 0u ? 4u : 0u) |
                       (WaveActiveCountBits(subId == 3u) > 0u ? 8u : 0u);

    uint subX = subId & 1u;
    uint subY = subId >> 1;
    uint subLane = tid & 31u;
    uint tx = subLane & 7u;
    uint ty = subLane >> 3;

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

    uint quadMaxLast = max(max(last00, last10), max(last01, last11));
    if (quadMaxLast > 0u)
    {
        InterlockedMax(sWaveMaxLast[wave], quadMaxLast);
        InterlockedMax(sTileMaxLast, quadMaxLast);
    }
    GroupMemoryBarrierWithGroupSync();

    uint tileLen = uint(range.y - range.x);
    uint tileActiveCount = min(sTileMaxLast, tileLen);
    if (tileActiveCount == 0u)
    {
        return;
    }

    uint waveMaxLast = min(sWaveMaxLast[wave], tileLen);
    float waveClamp = root.tileGradClamp * (float(wavePop) * (1.0 / float(TRAIN_TILE_THREADS)));
    float gradScale = root.gradScale;
    bool parallelScatter = (wavePop >= GRAD2D_STRIDE);
    bool wantAbsGrad = (root.flags & BWD_FLAG_NO_ABSGRD) == 0u;
    uint loadMaskWord = tid >> 5;
    uint loadMaskBit  = 1u << (tid & 31u);
    uint parity = 0u;

    int lastBatchOffset = int(((tileActiveCount - 1u) / BWD_BATCH_SIZE) * BWD_BATCH_SIZE);
    for (int batchOffset = lastBatchOffset; batchOffset >= 0; batchOffset -= int(BWD_BATCH_SIZE))
    {
        int batchCount = min(int(BWD_BATCH_SIZE), int(tileActiveCount) - batchOffset);
        bool inBatch = int(tid) < batchCount;
        uint subMask = 0u;
        if (inBatch)
        {
            uint packedVal = rojoRHI::load<uint>(root.sortedSplats, uint(range.x + batchOffset + int(tid)));
            subMask = packedVal >> TRAIN_SUBTILE_SHIFT;
            uint splatIdx = packedVal & TRAIN_SPLAT_INDEX_MASK;
            TrainGaussian2D g = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIdx);

            float2 wt = float2(g.w, g.t);
            float invWt = wantAbsGrad ? rsqrt(max(dot(wt, wt), 1e-24)) : 0.0;
            BwdTileGauss bgRec;
            bgRec.posSW      = float4(g.screenPos.x, g.screenPos.y, g.s, g.w);
            bgRec.tLogOpNwNt = float4(g.t, log2(max(g.opacity, 1e-20)), wt.x * invWt, wt.y * invWt);
            bgRec.color      = g.colorDepth.xyz;

            sBwdPacked[tid] = packedVal;
            sBwdGauss[tid]  = bgRec;
        }

        if (fastMask32)
        {
            if (wave < 2u)
            {
                uint m0 = WaveActiveSum(((subMask & 1u) != 0u) ? loadMaskBit : 0u);
                uint m1 = WaveActiveSum(((subMask & 2u) != 0u) ? loadMaskBit : 0u);
                uint m2 = WaveActiveSum(((subMask & 4u) != 0u) ? loadMaskBit : 0u);
                uint m3 = WaveActiveSum(((subMask & 8u) != 0u) ? loadMaskBit : 0u);
                if (WaveIsFirstLane())
                {
                    sBwdSubMask[parity][0][wave] = m0;
                    sBwdSubMask[parity][1][wave] = m1;
                    sBwdSubMask[parity][2][wave] = m2;
                    sBwdSubMask[parity][3][wave] = m3;
                }
            }
        }
        else if (inBatch)
        {
            if ((subMask & 1u) != 0u) InterlockedOr(sBwdSubMask[parity][0][loadMaskWord], loadMaskBit);
            if ((subMask & 2u) != 0u) InterlockedOr(sBwdSubMask[parity][1][loadMaskWord], loadMaskBit);
            if ((subMask & 4u) != 0u) InterlockedOr(sBwdSubMask[parity][2][loadMaskWord], loadMaskBit);
            if ((subMask & 8u) != 0u) InterlockedOr(sBwdSubMask[parity][3][loadMaskWord], loadMaskBit);
        }
        // Barrier 1 of batch: publish sBwdGauss, sBwdPacked, and sBwdSubMask[parity].
        GroupMemoryBarrierWithGroupSync();

        if (!fastMask32 && lid < 8u)
        {
            sBwdSubMask[parity ^ 1u][lid >> 1][lid & 1u] = 0u;
        }

        // Wave-uniform reverse walk with ZERO workgroup barriers across all 64 splats.
        if (uint(batchOffset) < waveMaxLast)
        {
            [unroll]
            for (int wIdx = 1; wIdx >= 0; --wIdx)
            {
                uint baseJ = uint(wIdx) * 32u;
                int maxValid = int(waveMaxLast) - batchOffset - int(baseJ);
                if (maxValid <= 0)
                {
                    continue;
                }

                uint waveMask = 0u;
                if ((waveSubBits & 1u) != 0u) waveMask |= sBwdSubMask[parity][0][wIdx];
                if ((waveSubBits & 2u) != 0u) waveMask |= sBwdSubMask[parity][1][wIdx];
                if ((waveSubBits & 4u) != 0u) waveMask |= sBwdSubMask[parity][2][wIdx];
                if ((waveSubBits & 8u) != 0u) waveMask |= sBwdSubMask[parity][3][wIdx];
                if (maxValid < 32)
                {
                    waveMask &= (1u << uint(maxValid)) - 1u;
                }

                while (waveMask != 0u)
                {
                    uint bit = firstbithigh(waveMask);
                    waveMask ^= (1u << bit);
                    uint j = baseJ + bit;
                    uint localIdx = uint(batchOffset) + j;

                    uint packedVal = sBwdPacked[j];
                    uint splatSubMask = packedVal >> TRAIN_SUBTILE_SHIFT;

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

                    if (((splatSubMask & mySubBit) != 0u) && (localIdx < quadMaxLast))
                    {
                        BwdTileGauss bgRec = sBwdGauss[j];
                        float dy0 = pix00Center.y - bgRec.posSW.y;
                        float gt  = bgRec.tLogOpNwNt.x;
                        float v0  = gt * dy0;
                        float v1  = v0 + gt;
                        float pk0 = fma(-v0, v0, bgRec.tLogOpNwNt.y);
                        float pk1 = fma(-v1, v1, bgRec.tLogOpNwNt.y);
                        if (max(pk0, pk1) >= MIN_LOG2_ALPHA)
                        {
                            float dx0 = pix00Center.x - bgRec.posSW.x;
                            float gs  = bgRec.posSW.z;
                            float gw  = bgRec.posSW.w;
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
                                float3 color = bgRec.color;
                                float  nw    = bgRec.tLogOpNwNt.z;
                                float  nt    = bgRec.tLogOpNwNt.w;

                                accumPixelBackward(localIdx < last00, la00, u00, v0, color, nw, nt, dL00, wantAbsGrad,
                                                   t00, rec00, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                                accumPixelBackward(localIdx < last10, la10, u10, v0, color, nw, nt, dL10, wantAbsGrad,
                                                   t10, rec10, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                                accumPixelBackward(localIdx < last01, la01, u01, v1, color, nw, nt, dL01, wantAbsGrad,
                                                   t01, rec01, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                                accumPixelBackward(localIdx < last11, la11, u11, v1, color, nw, nt, dL11, wantAbsGrad,
                                                   t11, rec11, g_rgb, g_o, m_u, m_v, a_u, a_y, m_uu, m_uv, m_vv, hit);
                            }
                        }
                    }

                    // 1-instruction ballot+popcnt skip when 0 lanes in this wave hit (avoids all float wave sums + atomics).
                    if (WaveActiveCountBits(hit) == 0u)
                    {
                        continue;
                    }

                    float4 sum0 = WaveActiveSum(float4(g_rgb.x, g_rgb.y, g_rgb.z, g_o));
                    float4 sum1;
                    if (wantAbsGrad)
                    {
                        sum1 = WaveActiveSum(float4(m_u, m_v, a_u, a_y));
                    }
                    else
                    {
                        float2 sum1xy = WaveActiveSum(float2(m_u, m_v));
                        sum1 = float4(sum1xy.x, sum1xy.y, 0.0, 0.0);
                    }
                    float3 sum2 = WaveActiveSum(float3(m_uu, m_uv, m_vv));

                    uint splatIdx = packedVal & TRAIN_SPLAT_INDEX_MASK;
                    uint baseAddr = splatIdx * GRAD2D_STRIDE;

                    if (parallelScatter)
                    {
                        if (laneInWave < GRAD2D_STRIDE)
                        {
                            uint outAddr = baseAddr + laneInWave;
                            if (laneInWave < GRAD2D_TILE_HITS)
                            {
                                float val = (laneInWave < 4u)
                                                ? ((laneInWave < 2u) ? (laneInWave == 0u ? sum0.x : sum0.y)
                                                                     : (laneInWave == 2u ? sum0.z : sum0.w))
                                                : ((laneInWave < 8u)
                                                       ? ((laneInWave < 6u) ? (laneInWave == 4u ? sum1.x : sum1.y)
                                                                            : (laneInWave == 6u ? sum1.z : sum1.w))
                                                       : ((laneInWave < 10u) ? (laneInWave == 8u ? sum2.x : sum2.y)
                                                                             : sum2.z));
                                scatterGradField(root.grad2D, outAddr, val, waveClamp, gradScale);
                            }
                            else
                            {
                                rojoRHI::atomicAdd(root.grad2D, outAddr, 1u);
                            }
                        }
                    }
                    else if (WaveIsFirstLane())
                    {
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_RGB_R,   sum0.x, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_RGB_G,   sum0.y, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_RGB_B,   sum0.z, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_OPACITY, sum0.w, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_MU,      sum1.x, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_MV,      sum1.y, waveClamp, gradScale);
                        if (wantAbsGrad)
                        {
                            scatterGradField(root.grad2D, baseAddr + GRAD2D_AU,  sum1.z, waveClamp, gradScale);
                            scatterGradField(root.grad2D, baseAddr + GRAD2D_AY,  sum1.w, waveClamp, gradScale);
                        }
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_MUU,     sum2.x, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_MUV,     sum2.y, waveClamp, gradScale);
                        scatterGradField(root.grad2D, baseAddr + GRAD2D_MVV,     sum2.z, waveClamp, gradScale);
                        rojoRHI::atomicAdd(root.grad2D, baseAddr + GRAD2D_TILE_HITS, 1u);
                    }
                }
            }
        }

        // Barrier 2 of batch: wait for all waves before overwriting sBwdGauss/sBwdPacked and using sBwdSubMask[parity^1].
        GroupMemoryBarrierWithGroupSync();
        parity ^= 1u;
    }
}
