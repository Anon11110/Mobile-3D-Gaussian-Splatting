// Single-pass TBDR chunked transmittance culling using RojoRHI colorAttachmentRead + Transient attachments.
// Wave P0 compiling stub — Track P2 implements full tile-local readColorAttachment<1>() markSaturated + composite.

import RojoRHI;

struct TbdrTransmittanceRoot
{
    float saturationThreshold;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

[shader("vertex")]
float4 tbdrFullscreenVertex(rojoRHI::VertexIds ids) : SV_Position
{
    uint vertex = rojoRHI::vertexIndex(ids);
    float2 uv = float2((vertex << 1) & 2, vertex & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 tbdrCompositeStub() : SV_Target
{
    TbdrTransmittanceRoot root = rojoRHI::root<TbdrTransmittanceRoot>();
    return float4(0.0, 0.0, 0.0, saturate(root.saturationThreshold));
}
