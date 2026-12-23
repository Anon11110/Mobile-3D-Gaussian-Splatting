// Draws what ComputeRaster.slang left in its output texture over the colour attachment. A file of its own:
// Slang declares a file's groupshared arrays in every Metal entry point, and Metal refuses that in a
// fragment function.

import RojoRHI;

// Matches CompositeRoot in src/rojo/compute_raster.cpp.
struct CompositeRoot
{
    uint output; // Sampled view
    uint pad0;
    uint pad1;
    uint pad2;
};

// The accumulated colour, and in alpha how much it covers what is behind it
[shader("fragment")]
float4 compositeFragment(float4 position : SV_Position) : SV_Target
{
    CompositeRoot root = rojoRHI::root<CompositeRoot>();
    return rojoRHI::texture2D(root.output).Load(int3(int2(position.xy), 0));
}
