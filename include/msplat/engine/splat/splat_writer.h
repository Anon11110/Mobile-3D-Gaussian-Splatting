#pragma once

#include <filesystem>
#include <msplat/engine/splat/splat_soa.h>
#include <string>

namespace msplat::engine
{

// Writes a standard little-endian binary 3DGS PLY file:
//   x, y, z, nx, ny, nz, f_dc_0..2, f_rest_0..44, opacity, scale_0..2, rot_0..3 (w, x, y, z).
// SplatSoA stores opacity as logit and scale as log-scale (matching SplatLoader::InnerLoadPly), so they are
// written directly without sigmoid/exp. When `undoConvertAxes` is true, mirrors Z and quaternion (x, y) to
// undo msplat::rojo::ConvertAxes so LoadSplats(SaveSplatPly(soa)) roundtrips and exports open in rojo-renderer.
bool SaveSplatPly(const std::filesystem::path &path, const SplatSoA &splats,
                  bool undoConvertAxes = true, std::string *errorOut = nullptr);

}        // namespace msplat::engine
