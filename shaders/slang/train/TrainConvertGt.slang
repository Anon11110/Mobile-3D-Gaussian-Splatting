// GPU GT image capture (ComputeRaster RGBA16F texture -> packed RGBA8 buffer) & 2x2 box-filter mip downsampler.
// Owned by Track 3 (train-data-cli-author). Wave 0 working implementation matching TrainConvertGtRoot.

import RojoRHI;
import TrainTypes;

[shader("compute")]
[numthreads(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT, 1)]
void trainConvertGtTexture(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainConvertGtRoot root = rojoRHI::root<TrainConvertGtRoot>();
    if (dispatchThreadId.x >= root.dstWidth || dispatchThreadId.y >= root.dstHeight)
    {
        return;
    }
    float4 sample = rojoRHI::texture2D(root.srcTexture).Load(int3(int(dispatchThreadId.x), int(dispatchThreadId.y), 0));
    float3 rgb = saturate(sample.rgb + (1.0 - sample.a) * root.bgColor.rgb);
    uint px = dispatchThreadId.y * root.dstWidth + dispatchThreadId.x;
    rojoRHI::store<uint>(root.dstBuffer, px, packRgba8Unorm(float4(rgb, 1.0)));
}

[shader("compute")]
[numthreads(TRAIN_TILE_WIDTH, TRAIN_TILE_HEIGHT, 1)]
void trainDownsampleGtBox(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    TrainConvertGtRoot root = rojoRHI::root<TrainConvertGtRoot>();
    if (dispatchThreadId.x >= root.dstWidth || dispatchThreadId.y >= root.dstHeight)
    {
        return;
    }
    uint sx0 = min(dispatchThreadId.x * 2u, root.srcWidth - 1u);
    uint sx1 = min(sx0 + 1u, root.srcWidth - 1u);
    uint sy0 = min(dispatchThreadId.y * 2u, root.srcHeight - 1u);
    uint sy1 = min(sy0 + 1u, root.srcHeight - 1u);

    float4 c00 = unpackRgba8Unorm(rojoRHI::load<uint>(root.srcBuffer, sy0 * root.srcWidth + sx0));
    float4 c10 = unpackRgba8Unorm(rojoRHI::load<uint>(root.srcBuffer, sy0 * root.srcWidth + sx1));
    float4 c01 = unpackRgba8Unorm(rojoRHI::load<uint>(root.srcBuffer, sy1 * root.srcWidth + sx0));
    float4 c11 = unpackRgba8Unorm(rojoRHI::load<uint>(root.srcBuffer, sy1 * root.srcWidth + sx1));

    float4 avg = 0.25 * (c00 + c10 + c01 + c11);
    uint dstPx = dispatchThreadId.y * root.dstWidth + dispatchThreadId.x;
    rojoRHI::store<uint>(root.dstBuffer, dstPx, packRgba8Unorm(float4(avg.rgb, 1.0)));
}
