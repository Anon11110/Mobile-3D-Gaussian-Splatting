#pragma once

#include "splat_renderer.h"
#include <cstdint>
#include <expected>
#include <filesystem>
#include <msplat/core/math/math.h>
#include <rojoRHI/RHI.h>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace msplat::rojo::renderer
{

inline constexpr std::string_view kUsage =
    "Usage: rojo-renderer [options]\n"
    "  --scene <file>              splat file (default assets/splats/flowers_1/flowers_1.ply); may be repeated\n"
    "  --camera px,py,pz,tx,ty,tz  camera position and target (default 0,0,3,0,0,0)\n"
    "  --size WxH                  window size, or image size with --capture (default 1280x720)\n"
    "  --frames N                  exit after N frames; with --capture, render N frames (default 1)\n"
    "  --orbit                     circle the target by one degree per frame\n"
    "  --capture <file.ppm>        open no window; write the last frame to the file\n"
    "  --ui                        with --capture, draw the panel into the image\n"
    "  --no-ui                     start with the panel hidden; H shows it\n"
    "  --technique NAME            hardware: blended quads, farthest first (default)\n"
    "                              transmittance: nearest first in chunks, skipping saturated pixels\n"
    "                              compute: tile by tile in compute shaders\n"
    "  --chunks N                  chunks of --technique transmittance, 1 to 8 (default 4)\n"
    "  --saturation-threshold X    transmittance below which a pixel is saturated, 0.001 to 1.001 (default 0.01)\n"
    "  --sh-lod-px X               adaptive SH degree LOD threshold in pixels, 0 disables (default 0)\n"
    "  --ppw-preset NAME           Mobile PPW preset: ultra (default), balanced, eco, max-ppw, or auto\n"
    "  --target-ms X               target GPU frame time in ms (0.5 to 1000); enables Auto-Budget governor\n"
    "  --foveation R1,R2           foveated 32x16 shading ring radii (0 <= R1 < R2 <= 2.5)\n"
    "  --no-foveation              disable foveated 32x16 shading\n"
    "  --foveation-vis             overlay subtle foveation ring tint for inspection\n"
    "  --ellipse-tightness X       tighten 2D ellipse bounds, 0.2 to 2.0 (default 1.0)\n"
    "  --stop-transmittance X      early transmittance stop threshold, 0.0001 to 0.5 (default 1/255)\n"
    "  --alpha-cull X              minimum splat alpha threshold, 0.0001 to 0.5 (default 1/255)\n"
    "  --hdr-compute-output        use RGBA16Float (8 B/px) compute output instead of SDR RGBA8Unorm\n"
    "  --demo-occluder             render procedural opaque AR depth occluder with Hi-Z culling\n"
    "  --sort NAME                 where the splats of hardware and transmittance are sorted\n"
    "                              gpu: radix sort in compute shaders (default)\n"
    "                              cpu: on a worker thread; a window may draw an order a few frames old\n"
    "  --sort-method NAME          of --sort gpu: prescan (default) or integrated, for the scan\n"
    "  --sort-variant NAME         shaders of --sort gpu: portable (default) or subgroup\n"
    "  --async                     precompute and sort on the compute queue with --sort gpu, while the frame\n"
    "                              before is drawn; a capture draws one frame more\n"
    "  --timings                   print the median GPU time of each pass at the end\n"
    "  --help                      print this and exit\n";

inline constexpr const char *kDefaultScene = "assets/splats/flowers_1/flowers_1.ply";

struct Options
{
	std::vector<std::filesystem::path> scenes{kDefaultScene};        // One model each
	bool                               sceneGiven = false;           // --scene was given, so scenes are those named
	math::vec3                         cameraPosition{0.0f, 0.0f, 3.0f};
	math::vec3                         cameraTarget{0.0f, 0.0f, 0.0f};
	rojoRHI::Extent2D                  size{1280, 720};
	uint32_t                           frames  = 0;        // 0: not given
	bool                               orbit   = false;
	bool                               ui      = false;        // --ui: draw the panel into the captured image
	bool                               noUi    = false;        // --no-ui: the window starts with the panel hidden
	bool                               help    = false;        // --help: print the usage and do nothing else
	bool                               timings = false;        // --timings: print the GPU times at the end
	std::filesystem::path              capture;                // Empty: draw to a window
	SplatSettings                      splats;                 // The technique, which the panel can change in a window
};

// The arguments after the program's name. The error says what is wrong with them.
std::expected<Options, std::string> ParseOptions(std::span<const char *const> arguments);

}        // namespace msplat::rojo::renderer
