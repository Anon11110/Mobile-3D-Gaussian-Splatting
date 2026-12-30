// Differentiable 32x16 super-tile forward rasterizer with 4-bit 16x8 sub-tile culling and 2x2 pixel coarsening.
// Full FP32 accumulation + exact exitT and pixelLastContrib; zero Float16, zero wave ops; ~2.4 KB TGSM (BATCH=64).

import RojoRHI;
import TrainTypes;

static const uint  FWD_BATCH_SIZE = 64u;
static const float MIN_LOG2_ALPHA = -7.994353436858858;  // log2(1 / 255)
static const float LOG2_MAX_ALPHA = -0.01449956969511509; // log2(0.99)

// SoA TGSM (~2.38 KB total: 64 * (16 + 8 + 12) B + 64 B + 8 B) -> color is only read when a quad hits!
groupshared float4 sFwdPosSW[FWD_BATCH_SIZE];   // (screenPos.x, screenPos.y, s, w)
groupshared float2 sFwdTLogOp[FWD_BATCH_SIZE];  // (t, log2(opacity))
groupshared float3 sFwdColor[FWD_BATCH_SIZE];   // (r, g, b)
groupshared uint   sFwdSubMask[2][4][2];        // Double-buffered 64-bit per-sub-tile active splat mask
groupshared uint   sFwdAnyAlive[2];

void evalForwardPixel(float log2Alpha, float3 color, uint contribIdx,
                      inout float3 acc, inout float T, inout uint lastContrib, inout bool alive)
{
    if (!alive || log2Alpha < MIN_LOG2_ALPHA)
    {
        return;
    }
    float alpha = exp2(min(log2Alpha, LOG2_MAX_ALPHA));
    float nextT = T * (1.0 - alpha);
    if (nextT < TRAIN_STOP_T)
    {
        alive = false;
        return;
    }
    acc += (alpha * T) * color;
    T = nextT;
    lastContrib = contribIdx;
}

// Each 16x8 threadgroup clears a 32x16 super-tile (2x2 pixels per thread) matching dispatch(tilesX, tilesY, 1).
[shader("compute")]
[numthreads(TRAIN_SUBTILE_WIDTH, TRAIN_SUBTILE_HEIGHT, 1)]
void trainClearOutput(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainForwardRoot root = rojoRHI::root<TrainForwardRoot>();
    uint x0 = dispatchThreadId.x * 2u;
    uint y0 = dispatchThreadId.y * 2u;
    float4 bg = float4(root.bgColor.xyz, 1.0);

    if (y0 < root.size.y)
    {
        uint row0 = y0 * root.size.x;
        if (x0 < root.size.x)
        {
            rojoRHI::store<float4>(root.outColor, row0 + x0, bg);
            rojoRHI::store<uint>(root.pixelLastContrib, row0 + x0, 0u);
        }
        if (x0 + 1u < root.size.x)
        {
            rojoRHI::store<float4>(root.outColor, row0 + x0 + 1u, bg);
            rojoRHI::store<uint>(root.pixelLastContrib, row0 + x0 + 1u, 0u);
        }
    }
    if (y0 + 1u < root.size.y)
    {
        uint row1 = (y0 + 1u) * root.size.x;
        if (x0 < root.size.x)
        {
            rojoRHI::store<float4>(root.outColor, row1 + x0, bg);
            rojoRHI::store<uint>(root.pixelLastContrib, row1 + x0, 0u);
        }
        if (x0 + 1u < root.size.x)
        {
            rojoRHI::store<float4>(root.outColor, row1 + x0 + 1u, bg);
            rojoRHI::store<uint>(root.pixelLastContrib, row1 + x0 + 1u, 0u);
        }
    }
}

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainForwardTile(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    TrainForwardRoot root = rojoRHI::root<TrainForwardRoot>();
    uint4 args = rojoRHI::load<uint4>(root.tileArgs, 0u);
    uint rank = group.y * args.x + group.x;
    if (rank >= args.w)
    {
        return;
    }

    uint subId = lid >> 5;   // 0..3: 16x8 sub-tiles (0,0), (1,0), (0,1), (1,1)
    uint subX  = subId & 1u;
    uint subY  = subId >> 1;
    uint lane  = lid & 31u;  // 0..31: 8x4 threads of 2x2 pixel quads
    uint tx    = lane & 7u;
    uint ty    = lane >> 3;

    uint localX0 = subX * TRAIN_SUBTILE_WIDTH  + tx * 2u;
    uint localY0 = subY * TRAIN_SUBTILE_HEIGHT + ty * 2u;

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint2 pix00 = uint2(tileX * TRAIN_SUPERTILE_WIDTH + localX0, tileY * TRAIN_SUPERTILE_HEIGHT + localY0);

    bool inX0 = pix00.x < root.size.x;
    bool inX1 = (pix00.x + 1u) < root.size.x;
    bool inY0 = pix00.y < root.size.y;
    bool inY1 = (pix00.y + 1u) < root.size.y;

    bool alive00 = inX0 && inY0;
    bool alive10 = inX1 && inY0;
    bool alive01 = inX0 && inY1;
    bool alive11 = inX1 && inY1;
    bool quadAlive = alive00 || alive10 || alive01 || alive11;

    float2 pix00Center = float2(float(pix00.x) + 0.5, float(pix00.y) + 0.5);
    int2 range = rojoRHI::load<int2>(root.tileRanges, tileId);

    float3 acc00 = float3(0.0, 0.0, 0.0), acc10 = float3(0.0, 0.0, 0.0);
    float3 acc01 = float3(0.0, 0.0, 0.0), acc11 = float3(0.0, 0.0, 0.0);
    float t00 = 1.0, t10 = 1.0, t01 = 1.0, t11 = 1.0;
    uint last00 = 0u, last10 = 0u, last01 = 0u, last11 = 0u;

    if (range.x >= 0 && range.y > range.x)
    {
        if (lid < 8u)
        {
            sFwdSubMask[0][lid >> 1][lid & 1u] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        uint maskWord = lid >> 5;
        uint maskBit  = 1u << (lid & 31u);
        uint parity = 0u;
        for (int batchStart = range.x; batchStart < range.y; batchStart += int(FWD_BATCH_SIZE))
        {
            if (lid < FWD_BATCH_SIZE)
            {
                int loadIdx = batchStart + int(lid);
                if (loadIdx < range.y)
                {
                    uint packedVal = rojoRHI::load<uint>(root.sortedSplats, uint(loadIdx));
                    uint subMask = packedVal >> TRAIN_SUBTILE_SHIFT;
                    uint splatIdx = packedVal & TRAIN_SPLAT_INDEX_MASK;
                    TrainGaussian2D g = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIdx);

                    sFwdPosSW[lid]  = float4(g.screenPos.x, g.screenPos.y, g.s, g.w);
                    sFwdTLogOp[lid] = float2(g.t, log2(max(g.opacity, 1e-20)));
                    sFwdColor[lid]  = g.colorDepth.xyz;

                    if ((subMask & 1u) != 0u) InterlockedOr(sFwdSubMask[parity][0][maskWord], maskBit);
                    if ((subMask & 2u) != 0u) InterlockedOr(sFwdSubMask[parity][1][maskWord], maskBit);
                    if ((subMask & 4u) != 0u) InterlockedOr(sFwdSubMask[parity][2][maskWord], maskBit);
                    if ((subMask & 8u) != 0u) InterlockedOr(sFwdSubMask[parity][3][maskWord], maskBit);
                }
            }
            if (lid == 0u)
            {
                sFwdAnyAlive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            if (lid < 8u)
            {
                sFwdSubMask[parity ^ 1u][lid >> 1][lid & 1u] = 0u;
            }

            if (quadAlive)
            {
                [unroll]
                for (uint wIdx = 0u; wIdx < 2u; ++wIdx)
                {
                    uint splatMask = sFwdSubMask[parity][subId][wIdx];
                    uint baseJ = wIdx * 32u;
                    while (splatMask != 0u)
                    {
                        uint bit = firstbitlow(splatMask);
                        splatMask &= splatMask - 1u;
                        uint j = baseJ + bit;

                        float4 posSW  = sFwdPosSW[j];
                        float2 tLogOp = sFwdTLogOp[j];
                        float dy0 = pix00Center.y - posSW.y;
                        float v0  = tLogOp.x * dy0;
                        float v1  = v0 + tLogOp.x;
                        float pk0 = fma(-v0, v0, tLogOp.y);
                        float pk1 = fma(-v1, v1, tLogOp.y);
                        if (max(pk0, pk1) < MIN_LOG2_ALPHA)
                        {
                            continue;
                        }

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
                        if (max(max(la00, la10), max(la01, la11)) < MIN_LOG2_ALPHA)
                        {
                            continue;
                        }

                        uint contribIdx = uint((batchStart - range.x) + int(j) + 1);
                        float3 col = sFwdColor[j];

                        evalForwardPixel(la00, col, contribIdx, acc00, t00, last00, alive00);
                        evalForwardPixel(la10, col, contribIdx, acc10, t10, last10, alive10);
                        evalForwardPixel(la01, col, contribIdx, acc01, t01, last01, alive01);
                        evalForwardPixel(la11, col, contribIdx, acc11, t11, last11, alive11);

                        if (!(alive00 || alive10 || alive01 || alive11))
                        {
                            quadAlive = false;
                            break;
                        }
                    }
                    if (!quadAlive)
                    {
                        break;
                    }
                }
                if (quadAlive)
                {
                    InterlockedOr(sFwdAnyAlive[parity], 1u);
                }
            }

            GroupMemoryBarrierWithGroupSync();
            if (sFwdAnyAlive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    float3 bg = root.bgColor.xyz;
    if (inY0)
    {
        uint row0 = pix00.y * root.size.x;
        if (inX0)
        {
            rojoRHI::store<float4>(root.outColor, row0 + pix00.x, float4(acc00 + t00 * bg, t00));
            rojoRHI::store<uint>(root.pixelLastContrib, row0 + pix00.x, last00);
        }
        if (inX1)
        {
            rojoRHI::store<float4>(root.outColor, row0 + pix00.x + 1u, float4(acc10 + t10 * bg, t10));
            rojoRHI::store<uint>(root.pixelLastContrib, row0 + pix00.x + 1u, last10);
        }
    }
    if (inY1)
    {
        uint row1 = (pix00.y + 1u) * root.size.x;
        if (inX0)
        {
            rojoRHI::store<float4>(root.outColor, row1 + pix00.x, float4(acc01 + t01 * bg, t01));
            rojoRHI::store<uint>(root.pixelLastContrib, row1 + pix00.x, last01);
        }
        if (inX1)
        {
            rojoRHI::store<float4>(root.outColor, row1 + pix00.x + 1u, float4(acc11 + t11 * bg, t11));
            rojoRHI::store<uint>(root.pixelLastContrib, row1 + pix00.x + 1u, last11);
        }
    }
}
