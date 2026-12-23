// Records shared by the splat passes. C++ mirrors: src/rojo/splat_types.h.

// One visible splat, written by the precompute pass and read by the vertex shader.
struct RasterSplat
{
    float4 centerClip; // Clip-space centre
    float2 ndcBasis1;  // Ellipse axes in NDC, already scaled and rotated
    float2 ndcBasis2;
    float4 color;      // RGBA, alpha compensated for the splat filter
};
