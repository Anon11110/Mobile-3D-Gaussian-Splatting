// Records shared by the splat passes. C++ mirrors: src/rojo/splat_types.h.

// One visible splat (32 bytes), written by the precompute pass and read by the vertex shader.
// Half-float fields use packHalf2x16 / unpackHalf2x16ToFloat so Vulkan shaders need no shaderFloat16.
struct RasterSplat
{
    float2 centerNDC;  // Pre-divided centerClip.xy / centerClip.w
    float depthNDC;    // Pre-divided centerClip.z / centerClip.w (2.0 when culled in keepSplatOrder mode)
    float negK;        // -0.5 * t * log2(e) = -5.770780163555854 * tOver8, precomputed for the shrunk quad
    uint2 ndcBasis12;  // Packed half2(ndcBasis1), half2(ndcBasis2): ellipse axes in NDC, scaled by sqrt(tOver8)
    uint2 colorRGBA;   // Packed half2(r, g), half2(b, alpha): alpha compensated for the splat filter
};
