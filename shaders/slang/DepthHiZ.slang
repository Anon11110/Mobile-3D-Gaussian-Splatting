// 32x16 super-tile Hi-Z linear max-depth reduction from D32Float opaque depth buffer.
// Wave P0 compiling stub — Track P2 implements full 128-thread 2x2 quad reduction -> tileMaxLinearDepth[tileId].

import RojoRHI;

struct DepthHiZRoot
{
    rojoRHI::Addr tileMaxDepth; // float[tilesX * tilesY]
    float4 depthUnproject;      // {P[3][2], P[3][3], P[2][2], P[2][3]}
    uint2  size;
    uint   tilesX;
    uint   tilesY;
    uint   depthView;
    uint   pad0;
    uint   pad1;
    uint   pad2;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void reduceTileMaxDepth(uint lid : SV_GroupIndex, uint3 group : SV_GroupID)
{
    DepthHiZRoot root = rojoRHI::root<DepthHiZRoot>();
    if (lid == 0u && group.x < root.tilesX && group.y < root.tilesY)
    {
        uint tileId = group.y * root.tilesX + group.x;
        rojoRHI::store<float>(root.tileMaxDepth, tileId, 1e30);
    }
}
