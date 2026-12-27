// Tile-based compute rasterization (FP16 32x16 super-tile + 2x2 coarsening + 4-bit sub-tile mask, gated on
// Capabilities::float16):
// 128 threads/WG = four 32-lane SIMD-groups, each owning one 16x8 sub-tile via 2x2 coarsening (8x4 threads x 2x2
// pixels). Uses a 64-splat batch (~4.9 KB TGSM for high threadgroup occupancy and 64-splat early-exit/FP32-flush
// alignment, zero duplicate global loads), WaveActiveBallot on Metal / portable InterlockedOr elsewhere (zero
// GroupNonUniform* on Vulkan), dense live half2 pairing, branchless half4 blend with uR = uL + slope2, and
// register-resident FP32 accumulators (measured 2-5% faster than TGSM-spilled accumulators on M4 Pro).
// Kept in a file of its own because Slang emits file-level groupshared arrays in every Metal entry point and
// so its Float16 SPIR-V capability stays isolated from the FP32 fallback and preprocess entries.
// The C++ side is src/rojo/compute_raster.cpp.

import RojoRHI;

static const uint GROUP_SIZE = 128;
static const uint TILE_WIDTH = 32;
static const uint TILE_HEIGHT = 16;
static const uint SUBTILE_WIDTH = 16;
static const uint SUBTILE_HEIGHT = 8;
static const uint BATCH_SIZE = 64;
// Slot BATCH_SIZE (64) is a permanent dead sentinel paired with any lone odd active splat per 32-splat word.
// Stride 66 halves (132 bytes = 33 banks = 1 mod 32) prevents bank conflicts across the 4 rows of an 8x4 patch.
static const uint ROW_STRIDE = BATCH_SIZE + 2;

static const uint SUBTILE_MASK_SHIFT = 28;
static const uint SPLAT_INDEX_MASK = (1u << SUBTILE_MASK_SHIFT) - 1u;

static const float MIN_LOG2_ALPHA_F = -7.994353436858858; // log2(1 / 255)
static const half MIN_LOG2_ALPHA_H = half(-7.9943534);
static const half LOG2_MAX_ALPHA_H = half(-0.01449957);   // log2(0.99)
static const half HALF_COLOR_SCALE = half(16.0);          // Power-of-2 scale keeping T * alpha strictly normal in FP16
static const float INV_HALF_COLOR_SCALE = 1.0 / 16.0;
static const half STOP_T_SCALED = half(16.0 / 255.0);

struct Gaussian2DFp16
{
    float2 screenPos;
    half2 factorXY;
    half2 factorZOpacity;
    half2 colorRG;
    half2 colorBA;
};

struct RasterRoot
{
    rojoRHI::Addr gaussians;
    rojoRHI::Addr sortedPairs;
    rojoRHI::Addr ranges;
    rojoRHI::Addr tileOrder;
    rojoRHI::Addr tileArgs;
    uint2 size;
    uint tilesX;
    uint output;
    uint pad0;
    uint pad1;
};

// ~4.9 KB total threadgroup memory (allows up to 6 TGs/core = 768 threads/core on Apple9's 32 KB TGSM!).
groupshared half sPeak[TILE_HEIGHT][ROW_STRIDE];
groupshared half sOffset[TILE_HEIGHT][ROW_STRIDE];
groupshared half sSlope[ROW_STRIDE];
groupshared half2 sColorRG[BATCH_SIZE];
groupshared half2 sColorBNeg1[BATCH_SIZE];
#if defined(ROJORHI_TARGET_METAL)
groupshared uint sSubMask[4][2];
#else
groupshared uint sSubMask[2][4][2];
#endif
groupshared uint sAnyActive[2];

[shader("compute")]
[numthreads(GROUP_SIZE, 1, 1)]
void rasterizeFp16(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    RasterRoot root = rojoRHI::root<RasterRoot>();

    uint4 dispatchArgs = rojoRHI::load<uint4>(root.tileArgs, 0);
    uint rank = group.y * dispatchArgs.x + group.x;
    if (rank >= dispatchArgs.w)
    {
        return;
    }

    uint subId = lid >> 5;
    uint subX = subId & 1u;
    uint subY = subId >> 1;
    uint lane = lid & 31u;
    uint tx = lane & 7u;
    uint ty = lane >> 3;

    uint localX0 = subX * SUBTILE_WIDTH + tx * 2u;
    uint localY0 = subY * SUBTILE_HEIGHT + ty * 2u;
    uint localY1 = localY0 + 1u;

    uint tileId = rojoRHI::load<uint>(root.tileOrder, rank);
    uint tileX = tileId % root.tilesX;
    uint tileY = tileId / root.tilesX;
    uint2 pixel00 = uint2(tileX * TILE_WIDTH + localX0, tileY * TILE_HEIGHT + localY0);

    bool inX0 = pixel00.x < root.size.x;
    bool inX1 = (pixel00.x + 1u) < root.size.x;
    bool inY0 = pixel00.y < root.size.y;
    bool inY1 = (pixel00.y + 1u) < root.size.y;

    int2 range = rojoRHI::load<int2>(root.ranges, tileId);

    float3 acc00 = float3(0.0, 0.0, 0.0);
    float3 acc10 = float3(0.0, 0.0, 0.0);
    float3 acc01 = float3(0.0, 0.0, 0.0);
    float3 acc11 = float3(0.0, 0.0, 0.0);
    half2 rg00 = half2(0.0h, 0.0h), bt00 = half2(0.0h, (inX0 && inY0) ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg10 = half2(0.0h, 0.0h), bt10 = half2(0.0h, (inX1 && inY0) ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg01 = half2(0.0h, 0.0h), bt01 = half2(0.0h, (inX0 && inY1) ? HALF_COLOR_SCALE : half(0.0h));
    half2 rg11 = half2(0.0h, 0.0h), bt11 = half2(0.0h, (inX1 && inY1) ? HALF_COLOR_SCALE : half(0.0h));

    if (range.x >= 0 && range.y > range.x)
    {
        float tileCenterX = float(tileX * TILE_WIDTH) + 16.0;
        float tileOriginY = float(tileY * TILE_HEIGHT) + 0.5;
        half lx0 = half(float(localX0) - 15.5);
        half2 lx0_2 = half2(lx0, lx0);

        if (lid < TILE_HEIGHT)
        {
            sPeak[lid][BATCH_SIZE] = half(-100.0h);
            sOffset[lid][BATCH_SIZE] = half(0.0h);
        }
        if (lid == 0u)
        {
            sSlope[BATCH_SIZE] = half(0.0h);
        }
#if !defined(ROJORHI_TARGET_METAL)
        if (lid < 8u)
        {
            sSubMask[0][lid >> 1][lid & 1u] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
#endif

        uint parity = 0u;
        uint wIdx = lid >> 5;
#if !defined(ROJORHI_TARGET_METAL)
        uint laneBit = 1u << (lid & 31u);
#endif

        for (int batchStart = range.x; batchStart < range.y; batchStart += int(BATCH_SIZE))
        {
            if (lid < BATCH_SIZE)
            {
                int load = batchStart + int(lid);
                uint subMask = 0u;
                if (load < range.y)
                {
                    uint packedVal = rojoRHI::load<uint2>(root.sortedPairs, load).y;
                    subMask = packedVal >> SUBTILE_MASK_SHIFT;
                    uint splatIndex = packedVal & SPLAT_INDEX_MASK;

                    Gaussian2DFp16 g = rojoRHI::load<Gaussian2DFp16>(root.gaussians, splatIndex);
                    float2 fxy = float2(g.factorXY);
                    float2 fzo = float2(g.factorZOpacity);
                    float s = fxy.x;
                    float w = fxy.y;
                    float t = fzo.x;
                    float log2Op = fzo.y;

                    float dxCenter = tileCenterX - g.screenPos.x;
                    float dy0 = tileOriginY - g.screenPos.y;
                    float u0 = fma(s, dxCenter, w * dy0);
                    float v0 = t * dy0;
                    float halfRowSpan = 15.5 * s;

                    if ((subMask & 0x3u) != 0u)
                    {
                        [unroll]
                        for (uint r = 0u; r < SUBTILE_HEIGHT; ++r)
                        {
                            float fr = float(r);
                            float vr = fma(t, fr, v0);
                            float peak = fma(-vr, vr, log2Op);
                            float off = fma(w, fr, u0);
                            float uMin = max(0.0, abs(off) - halfRowSpan);
                            if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA_F)
                            {
                                sPeak[r][lid] = half(-100.0h);
                                sOffset[r][lid] = half(0.0h);
                            }
                            else
                            {
                                sPeak[r][lid] = half(max(peak, -65504.0));
                                sOffset[r][lid] = half(clamp(off, -65504.0, 65504.0));
                            }
                        }
                    }
                    if ((subMask & 0xCu) != 0u)
                    {
                        [unroll]
                        for (uint r = SUBTILE_HEIGHT; r < TILE_HEIGHT; ++r)
                        {
                            float fr = float(r);
                            float vr = fma(t, fr, v0);
                            float peak = fma(-vr, vr, log2Op);
                            float off = fma(w, fr, u0);
                            float uMin = max(0.0, abs(off) - halfRowSpan);
                            if (fma(-uMin, uMin, peak) < MIN_LOG2_ALPHA_F)
                            {
                                sPeak[r][lid] = half(-100.0h);
                                sOffset[r][lid] = half(0.0h);
                            }
                            else
                            {
                                sPeak[r][lid] = half(max(peak, -65504.0));
                                sOffset[r][lid] = half(clamp(off, -65504.0, 65504.0));
                            }
                        }
                    }
                    sSlope[lid] = g.factorXY.x;
                    sColorRG[lid] = g.colorRG;
                    sColorBNeg1[lid] = g.colorBA;
                }

#if defined(ROJORHI_TARGET_METAL)
                // Both staging waves (0 and 1) are 100% uniform inside `lid < 64`.
                uint b0 = WaveActiveBallot((subMask & 1u) != 0u).x;
                uint b1 = WaveActiveBallot((subMask & 2u) != 0u).x;
                uint b2 = WaveActiveBallot((subMask & 4u) != 0u).x;
                uint b3 = WaveActiveBallot((subMask & 8u) != 0u).x;
                if ((lid & 31u) == 0u)
                {
                    sSubMask[0][wIdx] = b0;
                    sSubMask[1][wIdx] = b1;
                    sSubMask[2][wIdx] = b2;
                    sSubMask[3][wIdx] = b3;
                }
#else
                if (subMask != 0u)
                {
                    if ((subMask & 1u) != 0u) InterlockedOr(sSubMask[parity][0][wIdx], laneBit);
                    if ((subMask & 2u) != 0u) InterlockedOr(sSubMask[parity][1][wIdx], laneBit);
                    if ((subMask & 4u) != 0u) InterlockedOr(sSubMask[parity][2][wIdx], laneBit);
                    if ((subMask & 8u) != 0u) InterlockedOr(sSubMask[parity][3][wIdx], laneBit);
                }
#endif
            }
            if (lid == 0u)
            {
                sAnyActive[parity] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

#if !defined(ROJORHI_TARGET_METAL)
            if (lid < 8u)
            {
                sSubMask[parity ^ 1u][lid >> 1][lid & 1u] = 0u;
            }
#endif

            bool threadAlive = max(max(bt00.y, bt10.y), max(bt01.y, bt11.y)) >= STOP_T_SCALED;
            if (threadAlive)
            {
#if defined(ROJORHI_TARGET_METAL)
                uint mA = sSubMask[subId][0];
                uint mB = sSubMask[subId][1];
#else
                uint mA = sSubMask[parity][subId][0];
                uint mB = sSubMask[parity][subId][1];
#endif
                if ((mA | mB) != 0u)
                {
                    [unroll]
                    for (uint subW = 0u; subW < 2u; ++subW)
                    {
                        uint m = (subW == 0u) ? mA : mB;
                        uint baseJ = subW * 32u;
                        while (m != 0u)
                        {
                            uint bit0 = firstbitlow(m);
                            m &= m - 1u;
                            uint j0 = baseJ + bit0;
                            uint j1 = BATCH_SIZE;
                            if (m != 0u)
                            {
                                uint bit1 = firstbitlow(m);
                                m &= m - 1u;
                                j1 = baseJ + bit1;
                            }

                            half2 slope2 = half2(sSlope[j0], sSlope[j1]);
                            half2 peakR0 = half2(sPeak[localY0][j0], sPeak[localY0][j1]);
                            half2 offR0 = half2(sOffset[localY0][j0], sOffset[localY0][j1]);
                            half2 peakR1 = half2(sPeak[localY1][j0], sPeak[localY1][j1]);
                            half2 offR1 = half2(sOffset[localY1][j0], sOffset[localY1][j1]);

                            half2 u0L = mad(slope2, lx0_2, offR0);
                            half2 u0R = u0L + slope2;
                            half2 p0L = mad(-u0L, u0L, peakR0);
                            half2 p0R = mad(-u0R, u0R, peakR0);

                            half2 u1L = mad(slope2, lx0_2, offR1);
                            half2 u1R = u1L + slope2;
                            half2 p1L = mad(-u1L, u1L, peakR1);
                            half2 p1R = mad(-u1R, u1R, peakR1);

                            half maxS0 = max(max(p0L.x, p0R.x), max(p1L.x, p1R.x));
                            half maxS1 = max(max(p0L.y, p0R.y), max(p1L.y, p1R.y));
                            bool any0 = maxS0 >= MIN_LOG2_ALPHA_H;
                            bool any1 = maxS1 >= MIN_LOG2_ALPHA_H;
                            if (!(any0 || any1))
                            {
                                continue;
                            }

                            if (any0)
                            {
                                half2 cRG = sColorRG[j0];
                                half2 cBT = sColorBNeg1[j0];
                                half4 pow0 = half4(p0L.x, p0R.x, p1L.x, p1R.x);
                                half4 T0 = half4(bt00.y, bt10.y, bt01.y, bt11.y);
                                half4 a0 = exp2(min(pow0, half4(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                bool4 live0 = (pow0 >= half4(MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H)) &&
                                              (T0 >= half4(STOP_T_SCALED, STOP_T_SCALED, STOP_T_SCALED, STOP_T_SCALED));
                                half4 w0 = select(live0, T0 * a0, half4(0.0h, 0.0h, 0.0h, 0.0h));
                                rg00 = mad(cRG, w0.xx, rg00); bt00 = mad(cBT, w0.xx, bt00);
                                rg10 = mad(cRG, w0.yy, rg10); bt10 = mad(cBT, w0.yy, bt10);
                                rg01 = mad(cRG, w0.zz, rg01); bt01 = mad(cBT, w0.zz, bt01);
                                rg11 = mad(cRG, w0.ww, rg11); bt11 = mad(cBT, w0.ww, bt11);
                            }

                            if (any1)
                            {
                                half2 cRG = sColorRG[j1];
                                half2 cBT = sColorBNeg1[j1];
                                half4 pow1 = half4(p0L.y, p0R.y, p1L.y, p1R.y);
                                half4 T1 = half4(bt00.y, bt10.y, bt01.y, bt11.y);
                                half4 a1 = exp2(min(pow1, half4(LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H, LOG2_MAX_ALPHA_H)));
                                bool4 live1 = (pow1 >= half4(MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H, MIN_LOG2_ALPHA_H)) &&
                                              (T1 >= half4(STOP_T_SCALED, STOP_T_SCALED, STOP_T_SCALED, STOP_T_SCALED));
                                half4 w1 = select(live1, T1 * a1, half4(0.0h, 0.0h, 0.0h, 0.0h));
                                rg00 = mad(cRG, w1.xx, rg00); bt00 = mad(cBT, w1.xx, bt00);
                                rg10 = mad(cRG, w1.yy, rg10); bt10 = mad(cBT, w1.yy, bt10);
                                rg01 = mad(cRG, w1.zz, rg01); bt01 = mad(cBT, w1.zz, bt01);
                                rg11 = mad(cRG, w1.ww, rg11); bt11 = mad(cBT, w1.ww, bt11);
                            }

                            if (max(max(bt00.y, bt10.y), max(bt01.y, bt11.y)) < STOP_T_SCALED)
                            {
                                threadAlive = false;
                                break;
                            }
                        }
                        if (!threadAlive)
                        {
                            break;
                        }
                    }

                    acc00 += float3(float2(rg00), float(bt00.x)); rg00 = half2(0.0h, 0.0h); bt00.x = half(0.0h);
                    acc10 += float3(float2(rg10), float(bt10.x)); rg10 = half2(0.0h, 0.0h); bt10.x = half(0.0h);
                    acc01 += float3(float2(rg01), float(bt01.x)); rg01 = half2(0.0h, 0.0h); bt01.x = half(0.0h);
                    acc11 += float3(float2(rg11), float(bt11.x)); rg11 = half2(0.0h, 0.0h); bt11.x = half(0.0h);
                }
            }

#if defined(ROJORHI_TARGET_METAL)
            if (WaveActiveAnyTrue(threadAlive) && (lid & 31u) == 0u)
            {
                InterlockedOr(sAnyActive[parity], 1u);
            }
#else
            if (threadAlive)
            {
                InterlockedOr(sAnyActive[parity], 1u);
            }
#endif

            GroupMemoryBarrierWithGroupSync();
            if (sAnyActive[parity] == 0u)
            {
                break;
            }
            parity ^= 1u;
        }
    }

    if (inX0 && inY0)
    {
        float t00 = float(bt00.y) * INV_HALF_COLOR_SCALE;
        rojoRHI::wTexture2D(root.output).Store(pixel00, float4(acc00 * INV_HALF_COLOR_SCALE, 1.0 - t00));
    }
    if (inX1 && inY0)
    {
        float t10 = float(bt10.y) * INV_HALF_COLOR_SCALE;
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 0u), float4(acc10 * INV_HALF_COLOR_SCALE, 1.0 - t10));
    }
    if (inX0 && inY1)
    {
        float t01 = float(bt01.y) * INV_HALF_COLOR_SCALE;
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(0u, 1u), float4(acc01 * INV_HALF_COLOR_SCALE, 1.0 - t01));
    }
    if (inX1 && inY1)
    {
        float t11 = float(bt11.y) * INV_HALF_COLOR_SCALE;
        rojoRHI::wTexture2D(root.output).Store(pixel00 + uint2(1u, 1u), float4(acc11 * INV_HALF_COLOR_SCALE, 1.0 - t11));
    }
}
