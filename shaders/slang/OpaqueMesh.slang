// Procedural AR opaque-mesh occluder (depth-only prepass + zero-overdraw lit shading pass).
// The C++ side is src/rojo/depth_occluder.cpp.

import RojoRHI;

// Matches OpaqueMeshVertex in src/rojo/depth_occluder.cpp.
struct OpaqueMeshVertex
{
    float4 posNormX; // xyz = local position, w = normal.x
    float4 normYZUv; // xy = normal.yz, z = material (0 = dark slate pedestal/arch, 1 = anodized metallic sphere), w = height accent
};

// Matches OpaqueMeshRoot in src/rojo/depth_occluder.cpp.
// mvp0..3 store the 4 columns of the column-major MVP matrix; model0..2 store the 3 rows of the affine model matrix.
struct OpaqueMeshRoot
{
    rojoRHI::Addr vertices;
    uint padAddr0; // Explicit pad so float4 sits at byte offset 16 under scalar layout
    uint padAddr1;
    float4 mvp0;
    float4 mvp1;
    float4 mvp2;
    float4 mvp3;
    float4 model0;
    float4 model1;
    float4 model2;
    float4 baseColor;
    float4 lightDir;
    float4 cameraPos; // xyz = world camera position, w = timeSeconds
};

struct OpaqueVaryings
{
    float3 worldPos : TEXCOORD0;
    float3 normal : NORMAL;
    float2 material : TEXCOORD1;
    float4 position : SV_Position;
};

[shader("vertex")]
OpaqueVaryings opaqueVertex(rojoRHI::VertexIds ids)
{
    OpaqueMeshRoot root = rojoRHI::root<OpaqueMeshRoot>();
    OpaqueMeshVertex v = rojoRHI::load<OpaqueMeshVertex>(root.vertices, rojoRHI::vertexIndex(ids));
    float3 localPos = v.posNormX.xyz;
    float3 localNormal = float3(v.posNormX.w, v.normYZUv.xy);

    float4 clip = root.mvp0 * localPos.x + root.mvp1 * localPos.y + root.mvp2 * localPos.z + root.mvp3;
    float3 worldPos = float3(
        dot(root.model0, float4(localPos, 1.0)),
        dot(root.model1, float4(localPos, 1.0)),
        dot(root.model2, float4(localPos, 1.0)));
    float3 worldNormal = float3(
        dot(root.model0.xyz, localNormal),
        dot(root.model1.xyz, localNormal),
        dot(root.model2.xyz, localNormal));

    OpaqueVaryings o;
    o.position = clip;
    o.worldPos = worldPos;
    o.normal = worldNormal;
    o.material = v.normYZUv.zw;
    return o;
}

[shader("fragment")]
float4 opaqueFragment(OpaqueVaryings input) : SV_Target
{
    OpaqueMeshRoot root = rojoRHI::root<OpaqueMeshRoot>();
    float3 n = normalize(input.normal);
    // Double-sided shading supports arbitrary projection Y-flip without inside-out lighting.
    float3 v = normalize(root.cameraPos.xyz - input.worldPos);
    if (dot(n, v) < 0.0)
    {
        n = -n;
    }
    float3 lKey = normalize(root.lightDir.xyz);
    float3 lFill = normalize(float3(-0.65, 0.35, -0.55));
    float3 hKey = normalize(lKey + v);

    float ndlKey = saturate(dot(n, lKey));
    float ndlFill = saturate(dot(n, lFill));
    float ndv = saturate(dot(n, v));
    float ndh = saturate(dot(n, hKey));

    float matId = input.material.x;
    float heightAccent = saturate(input.material.y);

    // Two studio materials: dark anodized slate (pedestal/arch) and warm brushed titanium/copper (floating sphere).
    float3 slateBase = root.baseColor.rgb * lerp(0.55, 0.95, heightAccent);
    float3 metalBase = float3(0.84, 0.78, 0.70);
    float isMetal = smoothstep(0.35, 0.65, matId);
    float3 albedo = lerp(slateBase, metalBase, isMetal);

    // Hemisphere ambient (cool studio sky, warm ground bounce).
    float hemi = 0.5 + 0.5 * n.y;
    float3 ambient = lerp(float3(0.08, 0.07, 0.09), float3(0.22, 0.27, 0.36), hemi);

    // Diffuse + sharp studio specular + Fresnel rim light for clean AR separation from splats.
    float diff = (1.0 - 0.55 * isMetal) * (0.95 * ndlKey + 0.35 * ndlFill);
    float specPow = lerp(28.0, 96.0, isMetal);
    float specScale = lerp(0.30, 1.15, isMetal);
    float spec = pow(ndh, specPow) * specScale * ndlKey;

    float fresnel = pow(1.0 - ndv, 3.5);
    float3 rimColor = lerp(float3(0.32, 0.68, 1.00), float3(1.00, 0.88, 0.72), isMetal);
    float3 rim = rimColor * fresnel * lerp(0.45, 0.65, isMetal);

    float3 keyColor = float3(1.00, 0.97, 0.92);
    float3 color = albedo * (ambient + keyColor * diff) + keyColor * spec + rim;

    // Subtle tone compression to avoid harsh clipping against SDR splats.
    color = color / (1.0 + color * 0.25);
    return float4(saturate(color), 1.0);
}
