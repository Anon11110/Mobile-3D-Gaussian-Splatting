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
    noperspective float2 uv : TEXCOORD; // -1 to 1 across the quad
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

    // Opacity-adaptive radius tightening: shrink quad to where alpha * exp(-4 * |uv|^2) == 0.5/255.
    // 0.17328679514 = 2 * ln(2) / 8.
    float tOver8 = min(1.0, 0.17328679514 * log2(max(color.a * 510.0, 1.0)));
    float2 uv = corner * sqrt(tOver8);
    float2 ndcOffset = uv.x * ndcBasis1 + uv.y * ndcBasis2;

    SplatVaryings output;
    output.position = splat.centerClip + float4(ndcOffset * splat.centerClip.w, 0.0, 0.0);
    output.color = color;
    output.uv = uv;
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

    // The canonical radius is sqrt(8) standard deviations; -4.0 * log2(e) = -5.770780163555854.
    float alpha = input.color.a * exp2(-5.770780163555854 * distSq);
    return float4(input.color.rgb, alpha);
}
