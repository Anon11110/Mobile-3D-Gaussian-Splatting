// Single-pass TBDR chunked transmittance culling using RojoRHI colorAttachmentRead + Transient attachments.
// The entire chunk loop, saturation stencil marking, and final composite execute in one tile-local render pass.
// The C++ side is src/rojo/transmittance_raster.cpp.

import RojoRHI;
import SplatTypes;

// Matches ChunkSplatRoot in src/rojo/transmittance_raster.cpp.
struct TbdrChunkSplatRoot
{
    rojoRHI::Addr sortedIndices; // uint per visible splat, farthest first
    rojoRHI::Addr splats;        // RasterSplat
    rojoRHI::Addr count;
    rojoRHI::Addr drawArgs;
    uint chunk;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Matches TbdrSaturationRoot in src/rojo/transmittance_raster.cpp.
struct TbdrSaturationRoot
{
    float saturationThreshold;
    uint pad0;
    uint pad1;
    uint pad2;
};

// rojoRHI::DrawIndexedIndirectArgs
struct DrawIndexedArgs
{
    uint drawId;
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int baseVertex;
    uint firstInstance;
};

struct SplatVaryings
{
    float4 color : COLOR;
    noperspective float2 uv : TEXCOORD; // -1 to 1 across the opacity-tightened quad
    nointerpolation float negK : TEXCOORD1;
    float4 position : SV_Position;
};

// Targets color attachment 1 (the transient accumulation buffer) across Metal, Vulkan, and D3D12.
struct AccumOut
{
    [[vk::location(1)]] float4 color : SV_Target1;
};

[shader("vertex")]
SplatVaryings tbdrChunkVertex(rojoRHI::VertexIds ids)
{
    TbdrChunkSplatRoot root = rojoRHI::root<TbdrChunkSplatRoot>();

    // The indices are farthest first, read from the end so chunks draw nearest first.
    uint nearer = rojoRHI::load<DrawIndexedArgs>(root.drawArgs, root.chunk).firstInstance + rojoRHI::instanceIndex(ids);
    uint total = rojoRHI::load<uint>(root.count, 0);
    uint splatIndex = rojoRHI::load<uint>(root.sortedIndices, total - 1 - nearer);
    RasterSplat splat = rojoRHI::load<RasterSplat>(root.splats, splatIndex);

    float2 ndcBasis1 = unpackHalf2x16ToFloat(splat.ndcBasis12.x);
    float2 ndcBasis2 = unpackHalf2x16ToFloat(splat.ndcBasis12.y);
    float4 color = float4(unpackHalf2x16ToFloat(splat.colorRGBA.x), unpackHalf2x16ToFloat(splat.colorRGBA.y));

    uint vertex = rojoRHI::vertexIndex(ids);
    float2 corner = float2((vertex & 1) != 0 ? 1.0 : -1.0, (vertex & 2) != 0 ? 1.0 : -1.0);

    SplatVaryings output;
    output.position = float4(splat.centerNDC + corner.x * ndcBasis1 + corner.y * ndcBasis2, splat.depthNDC, 1.0);
    output.color = color;
    output.uv = corner;
    output.negK = splat.negK;
    return output;
}

// Writes premultiplied (rgb * alpha, alpha) into transient attachment 1, blended under what is there.
[shader("fragment")]
AccumOut tbdrChunkFragment(SplatVaryings input)
{
    float distSq = dot(input.uv, input.uv);
    if (distSq > 1.0)
    {
        discard;
    }

    float alpha = input.color.a * exp2(distSq * input.negK);
    AccumOut output;
    output.color = float4(input.color.rgb * alpha, alpha);
    return output;
}

// Fullscreen triangle covering the viewport.
[shader("vertex")]
float4 tbdrFullscreenVertex(rojoRHI::VertexIds ids) : SV_Position
{
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

// Reads on-chip accumulation attachment 1 directly. Writes no color; survivors mark stencil as saturated.
[shader("fragment")]
void tbdrMarkSaturatedFragment()
{
    TbdrSaturationRoot root = rojoRHI::root<TbdrSaturationRoot>();
    if (rojoRHI::readColorAttachment<1>().a >= root.saturationThreshold)
    {
        discard;
    }
}

// Reads on-chip accumulation attachment 1 directly and composites over swapchain/target attachment 0.
[shader("fragment")]
float4 tbdrCompositeFragment() : SV_Target0
{
    return rojoRHI::readColorAttachment<1>();
}
