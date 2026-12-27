// Draws each visible splat as a quad around its ellipse and shades it with a Gaussian falloff.

import RojoRHI;
import SplatTypes;

struct SplatRasterRoot
{
    rojoRHI::Addr sortedIndices; // uint per instance, farthest splat first
    rojoRHI::Addr splats;        // RasterSplat
};

struct SplatVaryings
{
    float4 color : COLOR;
    noperspective float2 uv : TEXCOORD; // -1 to 1 across the opacity-tightened quad
    nointerpolation float negK : TEXCOORD1;
    float4 position : SV_Position;
};

[shader("vertex")]
SplatVaryings splatVertex(rojoRHI::VertexIds ids)
{
    SplatRasterRoot root = rojoRHI::root<SplatRasterRoot>();
    uint splatIndex = rojoRHI::load<uint>(root.sortedIndices, rojoRHI::instanceIndex(ids));
    RasterSplat splat = rojoRHI::load<RasterSplat>(root.splats, splatIndex);

    float2 ndcBasis1 = unpackHalf2x16ToFloat(splat.ndcBasis12.x);
    float2 ndcBasis2 = unpackHalf2x16ToFloat(splat.ndcBasis12.y);
    float4 color = float4(unpackHalf2x16ToFloat(splat.colorRGBA.x), unpackHalf2x16ToFloat(splat.colorRGBA.y));

    // Triangle strip in "Z" order: bottom left, bottom right, top left, top right.
    // Bit 0 of the vertex index picks the side and bit 1 the height.
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 corner = float2((vertex & 1) != 0 ? 1.0 : -1.0, (vertex & 2) != 0 ? 1.0 : -1.0);

    // Precompute already divided by centerClip.w, applied the opacity shrink to ndcBasis1/2, and computed negK.
    SplatVaryings output;
    output.position = float4(splat.centerNDC + corner.x * ndcBasis1 + corner.y * ndcBasis2, splat.depthNDC, 1.0);
    output.color = color;
    output.uv = corner;
    output.negK = splat.negK;
    return output;
}

[shader("fragment")]
float4 splatFragment(SplatVaryings input) : SV_Target
{
    float distSq = dot(input.uv, input.uv);
    if (distSq > 1.0)
    {
        discard;
    }

    float alpha = input.color.a * exp2(distSq * input.negK);
    return float4(input.color.rgb, alpha);
}
