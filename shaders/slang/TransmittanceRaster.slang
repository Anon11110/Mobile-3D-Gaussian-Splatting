// Chunked transmittance culling: splats drawn nearest first into an accumulation texture whose colour is
// blended under what is there and whose alpha is the transmittance left, a stencil pass between chunks that
// marks saturated pixels, and the composite of the result. The C++ side is src/rojo/transmittance_raster.cpp.

import RojoRHI;
import SplatTypes;

// Matches ChunkArgsRoot in src/rojo/transmittance_raster.cpp.
struct ChunkArgsRoot
{
    rojoRHI::Addr count;    // One uint, the number of visible splats
    rojoRHI::Addr drawArgs; // One DrawIndexedArgs per chunk
    uint chunkCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Matches ChunkSplatRoot in src/rojo/transmittance_raster.cpp.
struct ChunkSplatRoot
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

// Matches AccumulationRoot in src/rojo/transmittance_raster.cpp.
struct AccumulationRoot
{
    uint accumulation; // View of the accumulation texture
    float saturationThreshold;
    uint pad0;
    uint pad1;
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

[shader("compute")]
[numthreads(1, 1, 1)]
void writeChunkArgs()
{
    ChunkArgsRoot root = rojoRHI::root<ChunkArgsRoot>();
    uint total = rojoRHI::load<uint>(root.count, 0);
    // Rounded up, without a sum that wraps for totals near the largest uint
    uint perChunk = total / root.chunkCount + uint(total % root.chunkCount != 0);
    for (uint chunk = 0; chunk < root.chunkCount; ++chunk)
    {
        uint first = min(chunk * perChunk, total);
        DrawIndexedArgs args = { 0, 4, min(perChunk, total - first), 0, 0, first };
        rojoRHI::store<DrawIndexedArgs>(root.drawArgs, chunk, args);
    }
}

struct SplatVaryings
{
    float4 color : COLOR;
    noperspective float2 uv : TEXCOORD; // -1 to 1 across the quad
    float4 position : SV_Position;
};

[shader("vertex")]
SplatVaryings chunkVertex(rojoRHI::VertexIds ids)
{
    ChunkSplatRoot root = rojoRHI::root<ChunkSplatRoot>();

    // The instance index starts at 0 in every draw, so the chunk's place comes from its arguments.
    // The indices are farthest first, and are read from the end.
    uint nearer = rojoRHI::load<DrawIndexedArgs>(root.drawArgs, root.chunk).firstInstance + rojoRHI::instanceIndex(ids);
    uint total = rojoRHI::load<uint>(root.count, 0);
    uint splatIndex = rojoRHI::load<uint>(root.sortedIndices, total - 1 - nearer);
    RasterSplat splat = rojoRHI::load<RasterSplat>(root.splats, splatIndex);

    // The same quad as SplatRaster.slang draws
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 corner = float2((vertex & 1) != 0 ? 1.0 : -1.0, (vertex & 2) != 0 ? 1.0 : -1.0);

    float2 ndcOffset = corner.x * splat.ndcBasis1 + corner.y * splat.ndcBasis2;

    SplatVaryings output;
    output.position = splat.centerClip + float4(ndcOffset * splat.centerClip.w, 0.0, 0.0);
    output.color = splat.color;
    output.uv = corner;
    return output;
}

// Premultiplied, for blending under: colour adds what the transmittance lets through, and the
// transmittance is multiplied by 1 - alpha.
[shader("fragment")]
float4 chunkFragment(SplatVaryings input) : SV_Target
{
    float distSq = dot(input.uv, input.uv);
    if (distSq > 1.0)
    {
        discard;
    }

    // The quad's edge is sqrt(8) standard deviations from the centre.
    float alpha = input.color.a * exp(-0.5 * distSq * 8.0);
    return float4(input.color.rgb * alpha, alpha);
}

// One triangle over the whole viewport
[shader("vertex")]
float4 fullscreenVertex(rojoRHI::VertexIds ids) : SV_Position
{
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

float4 loadAccumulation(AccumulationRoot root, float4 position)
{
    return rojoRHI::texture2D(root.accumulation).Load(int3(int2(position.xy), 0));
}

// Writes no colour. What it does not discard, the pipeline marks in the stencil.
[shader("fragment")]
void markSaturatedFragment(float4 position : SV_Position)
{
    AccumulationRoot root = rojoRHI::root<AccumulationRoot>();
    if (loadAccumulation(root, position).a >= root.saturationThreshold)
    {
        discard;
    }
}

// The accumulated colour, and the transmittance by which the blending scales what is behind it
[shader("fragment")]
float4 compositeFragment(float4 position : SV_Position) : SV_Target
{
    return loadAccumulation(rojoRHI::root<AccumulationRoot>(), position);
}
