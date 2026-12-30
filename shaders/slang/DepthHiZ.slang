// 32x16 super-tile Hi-Z linear max-depth reduction from D32Float opaque depth buffer.
// 128 threads per super-tile, each reducing a 2x2 pixel quad, then tree-reducing in 512 B groupshared memory
// (zero Float16, zero wave ops for portable Metal 4 / Android Vulkan 1.3 / D3D12 execution).

import RojoRHI;

// Matches DepthHiZRoot in src/rojo/depth_occluder.cpp.
struct DepthHiZRoot
{
    rojoRHI::Addr tileMaxDepth; // float[tilesX * tilesY]
    uint padAddr0;              // Explicit pad so float4 sits at byte offset 16 under scalar layout
    uint padAddr1;
    float4 depthUnproject;      // {P[3][2], P[3][3], P[2][2], P[2][3]}
    uint2 size;
    uint tilesX;
    uint tilesY;
    uint depthView;
    uint pad0;
    uint pad1;
    uint pad2;
};

groupshared float sMaxZ[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void reduceTileMaxDepth(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    DepthHiZRoot root = rojoRHI::root<DepthHiZRoot>();
    if (group.x >= root.tilesX || group.y >= root.tilesY)
    {
        return;
    }

    uint tx = lid & 15u;
    uint ty = lid >> 4;
    uint baseX = group.x * 32u + tx * 2u;
    uint baseY = group.y * 16u + ty * 2u;

    float4 u = root.depthUnproject;
    float localMax = 0.0;
    bool anyValid = false;

    [unroll]
    for (uint dy = 0u; dy < 2u; ++dy)
    {
        uint py = baseY + dy;
        [unroll]
        for (uint dx = 0u; dx < 2u; ++dx)
        {
            uint px = baseX + dx;
            if (px < root.size.x && py < root.size.y)
            {
                anyValid = true;
                float d = rojoRHI::texture2D(root.depthView).Load(int3(int(px), int(py), 0)).x;
                float linearZ;
                if (d >= 1.0)
                {
                    linearZ = 1e30;
                }
                else
                {
                    float denom = u.z - d * u.w;
                    linearZ = abs(denom) > 1e-7 ? (u.x - d * u.y) / denom : 1e30;
                }
                localMax = max(localMax, linearZ);
            }
        }
    }

    sMaxZ[lid] = anyValid ? localMax : 0.0;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 64u; stride > 0u; stride >>= 1u)
    {
        if (lid < stride)
        {
            sMaxZ[lid] = max(sMaxZ[lid], sMaxZ[lid + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u)
    {
        uint tileId = group.y * root.tilesX + group.x;
        rojoRHI::store<float>(root.tileMaxDepth, tileId, sMaxZ[0] > 0.0 ? sMaxZ[0] : 1e30);
    }
}
