// Procedural AR opaque-mesh occluder (depth prepass + zero-overdraw lit shading pass).
// Wave P0 compiling stub — Track P2 implements full procedural AR occluder shading.

import RojoRHI;

struct OpaqueMeshVertex
{
    float4 posNormX; // xyz = position, w = normal.x
    float4 normYZUv; // xy = normal.yz, zw = uv
};

struct OpaqueMeshRoot
{
    rojoRHI::Addr vertices;
    float4 mvp0;
    float4 mvp1;
    float4 mvp2;
    float4 mvp3;
    float4 model0;
    float4 model1;
    float4 model2;
    float4 baseColor;
    float4 lightDir;
};

struct OpaqueVaryings
{
    float3 normal : NORMAL;
    float4 position : SV_Position;
};

[shader("vertex")]
OpaqueVaryings opaqueVertex(rojoRHI::VertexIds ids)
{
    OpaqueMeshRoot root = rojoRHI::root<OpaqueMeshRoot>();
    OpaqueMeshVertex v = rojoRHI::load<OpaqueMeshVertex>(root.vertices, rojoRHI::vertexIndex(ids));
    float4x4 mvp = float4x4(
        float4(root.mvp0.x, root.mvp1.x, root.mvp2.x, root.mvp3.x),
        float4(root.mvp0.y, root.mvp1.y, root.mvp2.y, root.mvp3.y),
        float4(root.mvp0.z, root.mvp1.z, root.mvp2.z, root.mvp3.z),
        float4(root.mvp0.w, root.mvp1.w, root.mvp2.w, root.mvp3.w));
    OpaqueVaryings o;
    o.position = mul(mvp, float4(v.posNormX.xyz, 1.0));
    o.normal = float3(v.posNormX.w, v.normYZUv.xy);
    return o;
}

[shader("fragment")]
float4 opaqueFragment(OpaqueVaryings input) : SV_Target
{
    OpaqueMeshRoot root = rojoRHI::root<OpaqueMeshRoot>();
    float ndl = saturate(dot(normalize(input.normal), normalize(root.lightDir.xyz)));
    return float4(root.baseColor.rgb * (0.25 + 0.75 * ndl), 1.0);
}
