// Records shared by the splat passes. C++ mirrors: src/rojo/splat_types.h.

// One visible splat (32 bytes), written by the precompute pass and read by the vertex shader.
// Half-float fields use packHalf2x16 / unpackHalf2x16ToFloat so Vulkan shaders need no shaderFloat16.
struct RasterSplat
{
    float4 centerClip; // Clip-space centre
    uint2 ndcBasis12;  // Packed half2(ndcBasis1), half2(ndcBasis2): ellipse axes in NDC at sqrt(8)*sigma
    uint2 colorRGBA;   // Packed half2(r, g), half2(b, alpha): alpha compensated for the splat filter
};
