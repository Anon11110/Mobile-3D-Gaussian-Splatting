// Differentiable 16x8 tile forward rasterizer (full FP32 accumulation + exact exitT and pixelLastContrib).
// Zero Float16 and zero wave-op capabilities; ~6.1 KB TGSM (well below 16 KB Android Vulkan 1.3 floor).
// Owned by Track 1 (train-kernels-author).

import RojoRHI;
import TrainTypes;

groupshared TrainGaussian2D sFwdGauss[TRAIN_TILE_THREADS];
groupshared uint sFwdAnyAlive[2];

[shader("compute")]
[numthreads(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT, 1)]
void trainClearOutput(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainForwardRoot root = rojoRHI::root<TrainForwardRoot>();
    if (dispatchThreadId.x >= root.size.x || dispatchThreadId.y >= root.size.y)
    {
        return;
    }
    uint px = dispatchThreadId.y * root.size.x + dispatchThreadId.x;
    rojoRHI::store<float4>(root.outColor, px, float4(root.bgColor.xyz, 1.0));
    rojoRHI::store<uint>(root.pixelLastContrib, px, 0u);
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

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint lx = lid & (TRAIN_TILE_WIDTH - 1u);
    uint ly = lid / TRAIN_TILE_WIDTH;
    uint2 pix = uint2(tileX * TRAIN_TILE_WIDTH + lx, tileY * TRAIN_TILE_HEIGHT + ly);
    bool inBounds = (pix.x < root.size.x) && (pix.y < root.size.y);

    float2 pixCenter = float2(float(pix.x) + 0.5, float(pix.y) + 0.5);
    int2 range = rojoRHI::load<int2>(root.tileRanges, tileId);

    float3 acc = float3(0.0, 0.0, 0.0);
    float T = 1.0;
    uint lastContrib = 0u;
    bool alive = inBounds;

    if (range.x >= 0 && range.y > range.x)
    {
        uint parity = 0u;
        for (int batchStart = range.x; batchStart < range.y; batchStart += int(TRAIN_TILE_THREADS))
        {
            int loadIdx = batchStart + int(lid);
            if (loadIdx < range.y)
            {
                uint splatIdx = rojoRHI::load<uint>(root.sortedSplats, uint(loadIdx));
                sFwdGauss[lid] = rojoRHI::load<TrainGaussian2D>(root.gaussians, splatIdx);
            }
            if (lid == 0u)
            {
                sFwdAnyAlive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            int batchCount = min(int(TRAIN_TILE_THREADS), range.y - batchStart);
            if (alive)
            {
                for (int j = 0; j < batchCount; ++j)
                {
                    TrainGaussian2D g = sFwdGauss[j];
                    float dx = pixCenter.x - g.screenPos.x;
                    float dy = pixCenter.y - g.screenPos.y;
                    float u = fma(g.s, dx, g.w * dy);
                    float v = g.t * dy;
                    float alphaRaw = g.opacity * exp2(-(u * u + v * v));
                    if (alphaRaw < TRAIN_MIN_ALPHA)
                    {
                        continue;
                    }
                    float alpha = min(alphaRaw, TRAIN_MAX_ALPHA);
                    float nextT = T * (1.0 - alpha);
                    if (nextT < TRAIN_STOP_T)
                    {
                        alive = false;
                        break;
                    }
                    acc += (alpha * T) * g.colorDepth.xyz;
                    T = nextT;
                    lastContrib = uint((batchStart - range.x) + j + 1);
                }
                if (alive)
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

    if (inBounds)
    {
        uint px = pix.y * root.size.x + pix.x;
        rojoRHI::store<float4>(root.outColor, px, float4(acc + T * root.bgColor.xyz, T));
        rojoRHI::store<uint>(root.pixelLastContrib, px, lastContrib);
    }
}
