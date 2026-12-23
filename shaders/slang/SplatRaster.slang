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

    // Triangle strip in "Z" order: bottom left, bottom right, top left, top right.
    // Bit 0 of the vertex index picks the side and bit 1 the height.
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 corner = float2((vertex & 1) != 0 ? 1.0 : -1.0, (vertex & 2) != 0 ? 1.0 : -1.0);

    float2 ndcOffset = corner.x * splat.ndcBasis1 + corner.y * splat.ndcBasis2;

    SplatVaryings output;
    output.position = splat.centerClip + float4(ndcOffset * splat.centerClip.w, 0.0, 0.0);
    output.color = splat.color;
    output.uv = corner;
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

    // The quad's edge is sqrt(8) standard deviations from the centre.
    float alpha = input.color.a * exp(-0.5 * distSq * 8.0);
    return float4(input.color.rgb, alpha);
}
