// Fused photometric loss (L1 + L2 + 3x3 separable Gaussian SSIM with TGSM halo) and scalar loss reduction.
// Owned by Track 2 (train-optim-author).
//
// Portability constraints:
//   - 16x8 = 128 threads/WG for trainLossTile, 128 threads/WG for trainLossReduce (Android Vulkan 1.3 floor)
//   - 10,480 B TGSM (trainLossTile) + 2,048 B TGSM (trainLossReduce) = 12,528 B (12.23 KiB <= 12.5 KB < 16 KB floor)
//   - 0 Float16, 0 StorageInputOutput16, 0 GroupNonUniform* wave ops

import RojoRHI;
import TrainTypes;

static const uint LOSS_HALO_W      = TRAIN_LOSS_TILE_W + 4u; // 20 (2 px halo on each side)
static const uint LOSS_HALO_H      = TRAIN_LOSS_TILE_H + 4u; // 12
static const uint LOSS_HALO_PIXELS = LOSS_HALO_W * LOSS_HALO_H; // 240
static const uint LOSS_WIN_W       = TRAIN_LOSS_TILE_W + 2u; // 18 (1 px halo for transpose 3x3)
static const uint LOSS_WIN_H       = TRAIN_LOSS_TILE_H + 2u; // 10
static const uint LOSS_WIN_PIXELS  = LOSS_WIN_W * LOSS_WIN_H; // 180

// Normalized separable 3x3 Gaussian window weights (InstantGS loss.cu: w0 + 2*w1 = 1.0).
static const float SSIM_W0 = 0.384397341753;
static const float SSIM_W1 = 0.3078013291235;

// Total TGSM: (6*240 + 3*180 + 128)*4 + 128*16 = 10,480 bytes (< 16 KB floor).
groupshared float  sPredR[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sPredG[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sPredB[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sGtR[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sGtG[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sGtB[LOSS_HALO_H][LOSS_HALO_W];
groupshared float  sD0[LOSS_WIN_H][LOSS_WIN_W];
groupshared float  sD1[LOSS_WIN_H][LOSS_WIN_W];
groupshared float  sD2[LOSS_WIN_H][LOSS_WIN_W];
groupshared float  sDssim[TRAIN_LOSS_TILE_H][TRAIN_LOSS_TILE_W];
groupshared float4 sTileSum[TRAIN_TILE_THREADS];

[ForceInline]
float loadPredHalo<let CH : uint>(uint hy, uint hx)
{
    if (CH == 0u) return sPredR[hy][hx];
    if (CH == 1u) return sPredG[hy][hx];
    return sPredB[hy][hx];
}

[ForceInline]
float loadGtHalo<let CH : uint>(uint hy, uint hx)
{
    if (CH == 0u) return sGtR[hy][hx];
    if (CH == 1u) return sGtG[hy][hx];
    return sGtB[hy][hx];
}

[ForceInline]
float conv3x3Win<let WHICH : uint>(uint cy, uint cx)
{
    float acc = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        float wy = (dy == 0) ? SSIM_W0 : SSIM_W1;
        uint  ry = uint(int(cy) + dy);
        float v0, v1, v2;
        if (WHICH == 0u)
        {
            v0 = sD0[ry][cx - 1u];
            v1 = sD0[ry][cx];
            v2 = sD0[ry][cx + 1u];
        }
        else if (WHICH == 1u)
        {
            v0 = sD1[ry][cx - 1u];
            v1 = sD1[ry][cx];
            v2 = sD1[ry][cx + 1u];
        }
        else
        {
            v0 = sD2[ry][cx - 1u];
            v1 = sD2[ry][cx];
            v2 = sD2[ry][cx + 1u];
        }
        acc += wy * (SSIM_W1 * (v0 + v2) + SSIM_W0 * v1);
    }
    return acc;
}

[ForceInline]
void evalSsimChannel<let CH : uint>(TrainLossRoot root, uint lx, uint ly, uint lid,
                                    int tileOriginX, int tileOriginY,
                                    float xVal, float yVal, float ssimGradScale,
                                    inout float dssimSum3, out float gradOut)
{
    // Stage A: compute per-window SSIM & (d0, d1, d2) across the 18x10 window grid.
    for (uint idx = lid; idx < LOSS_WIN_PIXELS; idx += TRAIN_TILE_THREADS)
    {
        uint wx = idx % LOSS_WIN_W;
        uint wy = idx / LOSS_WIN_W;
        int  gx = tileOriginX + int(wx) - 1;
        int  gy = tileOriginY + int(wy) - 1;

        float d0Val = 0.0;
        float d1Val = 0.0;
        float d2Val = 0.0;
        float dssimVal = 0.0;

        if (gx >= 0 && gx < int(root.width) && gy >= 0 && gy < int(root.height))
        {
            uint hx = wx + 1u;
            uint hy = wy + 1u;
            float mu1 = 0.0, e11 = 0.0, mu2 = 0.0, e22 = 0.0, e12 = 0.0;

            [unroll]
            for (int dy = -1; dy <= 1; ++dy)
            {
                float vy = (dy == 0) ? SSIM_W0 : SSIM_W1;
                uint  ry = uint(int(hy) + dy);
                float x0 = loadPredHalo<CH>(ry, hx - 1u);
                float x1 = loadPredHalo<CH>(ry, hx);
                float x2 = loadPredHalo<CH>(ry, hx + 1u);
                float y0 = loadGtHalo<CH>(ry, hx - 1u);
                float y1 = loadGtHalo<CH>(ry, hx);
                float y2 = loadGtHalo<CH>(ry, hx + 1u);

                mu1 += vy * (SSIM_W1 * (x0 + x2) + SSIM_W0 * x1);
                e11 += vy * (SSIM_W1 * (x0 * x0 + x2 * x2) + SSIM_W0 * (x1 * x1));
                mu2 += vy * (SSIM_W1 * (y0 + y2) + SSIM_W0 * y1);
                e22 += vy * (SSIM_W1 * (y0 * y0 + y2 * y2) + SSIM_W0 * (y1 * y1));
                e12 += vy * (SSIM_W1 * (x0 * y0 + x2 * y2) + SSIM_W0 * (x1 * y1));
            }

            float sig1  = e11 - mu1 * mu1;
            float sig2  = e22 - mu2 * mu2;
            float sig12 = e12 - mu1 * mu2;

            float C = 2.0 * mu1 * mu2 + root.ssimC1;
            float D = 2.0 * sig12 + root.ssimC2;
            float A = mu1 * mu1 + mu2 * mu2 + root.ssimC1;
            float B = sig1 + sig2 + root.ssimC2;

            float invAB    = 1.0 / (A * B);
            float ssimVal  = (C * D) * invAB;
            float cdInvAB2 = ssimVal * invAB;

            d0Val    = mu2 * (D - C) * invAB - mu1 * cdInvAB2 * (B - A);
            d1Val    = -cdInvAB2 * A;
            d2Val    = C * invAB;
            dssimVal = 1.0 - ssimVal;
        }

        sD0[wy][wx] = d0Val;
        sD1[wy][wx] = d1Val;
        sD2[wy][wx] = d2Val;
        if (wx >= 1u && wx <= TRAIN_LOSS_TILE_W && wy >= 1u && wy <= TRAIN_LOSS_TILE_H)
        {
            sDssim[wy - 1u][wx - 1u] = dssimVal;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Stage B: symmetric 3x3 transpose filter over (sD0, sD1, sD2) for interior 16x8 pixels.
    float f0 = conv3x3Win<0u>(ly + 1u, lx + 1u);
    float f1 = conv3x3Win<1u>(ly + 1u, lx + 1u);
    float f2 = conv3x3Win<2u>(ly + 1u, lx + 1u);
    gradOut  = ssimGradScale * (f0 + xVal * f1 + yVal * f2);

    dssimSum3 += sDssim[ly][lx];
    if (CH < 2u)
    {
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(TRAIN_LOSS_TILE_W, TRAIN_LOSS_TILE_H, 1)]
void trainLossTile(uint3 dispatchThreadId : SV_DispatchThreadID,
                   uint3 groupThreadId    : SV_GroupThreadID,
                   uint3 groupId          : SV_GroupID,
                   uint  lid              : SV_GroupIndex)
{
    TrainLossRoot root = rojoRHI::root<TrainLossRoot>();
    uint lx = groupThreadId.x;
    uint ly = groupThreadId.y;
    int  tileOriginX = int(groupId.x * TRAIN_LOSS_TILE_W);
    int  tileOriginY = int(groupId.y * TRAIN_LOSS_TILE_H);

    // 1. Load 20x12 halo tile (exact zero-padding outside image bounds).
    for (uint idx = lid; idx < LOSS_HALO_PIXELS; idx += TRAIN_TILE_THREADS)
    {
        uint hx = idx % LOSS_HALO_W;
        uint hy = idx / LOSS_HALO_W;
        int  gx = tileOriginX + int(hx) - 2;
        int  gy = tileOriginY + int(hy) - 2;
        float3 pred = float3(0.0, 0.0, 0.0);
        float3 gt   = float3(0.0, 0.0, 0.0);
        if (gx >= 0 && gx < int(root.width) && gy >= 0 && gy < int(root.height))
        {
            uint px = uint(gy) * root.width + uint(gx);
            pred = rojoRHI::load<float4>(root.predColor, px).xyz;
            gt   = unpackRgba8Unorm(rojoRHI::load<uint>(root.gtImage, px)).xyz;
        }
        sPredR[hy][hx] = pred.x;
        sPredG[hy][hx] = pred.y;
        sPredB[hy][hx] = pred.z;
        sGtR[hy][hx]   = gt.x;
        sGtG[hy][hx]   = gt.y;
        sGtB[hy][hx]   = gt.z;
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Per-pixel L1 & L2 (MSE) forward values and analytical gradients.
    bool   inBounds = (dispatchThreadId.x < root.width) && (dispatchThreadId.y < root.height);
    float3 predC = float3(sPredR[ly + 2u][lx + 2u], sPredG[ly + 2u][lx + 2u], sPredB[ly + 2u][lx + 2u]);
    float3 gtC   = float3(sGtR[ly + 2u][lx + 2u],   sGtG[ly + 2u][lx + 2u],   sGtB[ly + 2u][lx + 2u]);
    float3 diff  = predC - gtC;
    float  invN  = root.invPixelCount * (1.0 / 3.0);

    float  l1Px  = (abs(diff.x) + abs(diff.y) + abs(diff.z)) * (1.0 / 3.0);
    float  msePx = dot(diff, diff) * (1.0 / 3.0);

    float3 signDiff = float3(
        diff.x > 0.0 ? 1.0 : (diff.x < 0.0 ? -1.0 : 0.0),
        diff.y > 0.0 ? 1.0 : (diff.y < 0.0 ? -1.0 : 0.0),
        diff.z > 0.0 ? 1.0 : (diff.z < 0.0 ? -1.0 : 0.0));
    float3 dL = (root.lambdaL1 * invN) * signDiff;

    bool useL2 = ((root.lossFlags & TRAIN_LOSS_FLAG_L2) != 0u) && (root.lambdaL2 != 0.0);
    if (useL2)
    {
        dL += (2.0 * root.lambdaL2 * invN) * diff;
    }

    // 3. Separable 3x3 Gaussian SSIM forward + exact transpose backward inside TGSM.
    float dssimPx = 0.0;
    bool  useSsim = ((root.lossFlags & TRAIN_LOSS_FLAG_SSIM) != 0u) && (root.lambdaSsim != 0.0);
    if (useSsim)
    {
        float  dssimSum3 = 0.0;
        float3 dLSsim    = float3(0.0, 0.0, 0.0);
        float  ssimGradScale = -2.0 * root.lambdaSsim * invN;

        // Compile-time unrolled RGB channels eliminate dynamic channel indexing/branching.
        evalSsimChannel<0u>(root, lx, ly, lid, tileOriginX, tileOriginY, predC.x, gtC.x, ssimGradScale, dssimSum3, dLSsim.x);
        evalSsimChannel<1u>(root, lx, ly, lid, tileOriginX, tileOriginY, predC.y, gtC.y, ssimGradScale, dssimSum3, dLSsim.y);
        evalSsimChannel<2u>(root, lx, ly, lid, tileOriginX, tileOriginY, predC.z, gtC.z, ssimGradScale, dssimSum3, dLSsim.z);

        dssimPx = dssimSum3 * (1.0 / 3.0);
        dL += dLSsim;
    }

    // 4. Write per-pixel gradient dL/dRenderedRGB.
    if (inBounds)
    {
        uint px = dispatchThreadId.y * root.width + dispatchThreadId.x;
        rojoRHI::store<float4>(root.dL_dPixels, px, float4(dL, 0.0));
    }

    // 5. Portable binary-tree tile reduction (zero wave ops) for (totalLoss, l1, dssim, mse).
    float totalPx = root.lambdaL1 * l1Px + (useSsim ? root.lambdaSsim * dssimPx : 0.0) +
                    (useL2 ? root.lambdaL2 * msePx : 0.0);
    sTileSum[lid] = inBounds ? float4(totalPx, l1Px, dssimPx, msePx) : float4(0.0, 0.0, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = TRAIN_TILE_THREADS / 2u; stride > 0u; stride >>= 1u)
    {
        if (lid < stride)
        {
            sTileSum[lid] += sTileSum[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u)
    {
        uint tilesX = (root.width + TRAIN_LOSS_TILE_W - 1u) / TRAIN_LOSS_TILE_W;
        uint tileId = groupId.y * tilesX + groupId.x;
        if (tileId < root.tileCount)
        {
            rojoRHI::store<float4>(root.tileLoss, tileId, sTileSum[0]);
        }
    }
}

// 128 threads/WG reduction (2,048 B TGSM) matches the strict Android Vulkan 1.3 workgroup floor.
groupshared float4 sReduce[TRAIN_TILE_THREADS];

[shader("compute")]
[numthreads(TRAIN_TILE_THREADS, 1, 1)]
void trainLossReduce(uint lid : SV_GroupIndex)
{
    TrainLossRoot root = rojoRHI::root<TrainLossRoot>();
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint t = lid; t < root.tileCount; t += TRAIN_TILE_THREADS)
    {
        acc += rojoRHI::load<float4>(root.tileLoss, t);
    }
    sReduce[lid] = acc;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = TRAIN_TILE_THREADS / 2u; stride > 0u; stride >>= 1u)
    {
        if (lid < stride)
        {
            sReduce[lid] += sReduce[lid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u)
    {
        rojoRHI::store<float4>(root.totalLoss, 0u, sReduce[0] * root.invPixelCount);
    }
}
