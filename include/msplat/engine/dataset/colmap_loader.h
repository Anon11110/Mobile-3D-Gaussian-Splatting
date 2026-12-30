#pragma once

#include <cstdint>
#include <filesystem>
#include <msplat/core/math/math.h>
#include <msplat/engine/splat/splat_soa.h>
#include <string>
#include <vector>

namespace msplat::engine
{

struct ColmapCamera
{
	uint32_t id            = 0;
	uint32_t modelId       = 0;        // 0=SIMPLE_PINHOLE, 1=PINHOLE, 2=SIMPLE_RADIAL, 3=RADIAL, 4=OPENCV
	uint32_t width         = 0;
	uint32_t height        = 0;
	double   fx            = 0.0;
	double   fy            = 0.0;
	double   cx            = 0.0;
	double   cy            = 0.0;
	bool     hasDistortion = false;
};

struct ColmapImage
{
	uint32_t id       = 0;
	uint32_t cameraId = 0;
	uint32_t width    = 0;
	uint32_t height   = 0;
	// Renderer-space column-major camera matrices matching SplatFrame / TrainCamera.
	float                 view[16]       = {};
	float                 projection[16] = {};
	float                 cameraPos[4]   = {};
	float                 focal[2]       = {};
	std::string           name;
	std::vector<uint32_t> pixelsRgba8;        // Packed RGBA8 (R=bits 0..7, G=8..15, B=16..23, A=24..31), top row first
};

struct ColmapDataset
{
	std::vector<ColmapImage> images;
	SplatSoA                 sparsePoints;        // Initialized from points3D.bin (3-NN logScale, logit opacity)
	uint32_t                 width       = 0;
	uint32_t                 height      = 0;
	float                    sceneExtent = 1.0f;
};

struct ColmapLoadOptions
{
	uint32_t targetWidth        = 0;        // 0 = native image dimensions (or auto-capped by maxDimension/maxTotalImageBytes)
	uint32_t targetHeight       = 0;        // 0 = native image dimensions
	uint32_t maxDimension       = 0;        // Optional aspect-preserving cap on max(W, H) when targetWidth/Height == 0
	uint64_t maxTotalImageBytes = 0;        // Optional aspect-preserving cap on numImages * W * H * 4 when targetWidth/Height == 0
	float    nearPlane          = 0.1f;
	float    farPlane           = 1000.0f;
	bool     loadImages         = true;        // False skips decoding image files (fast camera/math tests)
	bool     applyConvertAxes   = true;        // Mirrors Z so COLMAP matches LoadSplats / rojo-renderer coordinates
};

// Loads sparse/0/{cameras,images,points3D}.bin (falling back to sparse/ or datasetDir) and images/.
// Applies OpenCV -> SplatFrame coordinate conversion (diag(1,-1,-1)) and optional ConvertAxes Z-mirror
// so every loaded COLMAP scene shares the exact renderer coordinate frame and exports cleanly via SaveSplatPly.
bool LoadColmapDataset(const std::filesystem::path &datasetDir, ColmapDataset &out,
                       const ColmapLoadOptions &options = {}, std::string *errorOut = nullptr);

// Sets uniform isotropic logScale[i] = 0.5 * log(clamp(meanDistSq3NN, minDistSq, maxDistSq)) via CPU spatial hash.
void InitializeSplatScalesFrom3NN(SplatSoA &splats, float minDistSq = 1e-7f, float maxDistSq = 1e4f);

// Computes robust centroid and 5th-95th percentile bounding radius of `splats`.
void ComputeRobustSceneBounds(const SplatSoA &splats, math::vec3 &outCenter, float &outRadius);

// Decodes P6 PPM natively or PNG/JPEG/BMP/TGA via stb_image into packed RGBA8 uint32_t (top row first).
bool LoadImageRgba8(const std::filesystem::path &path, uint32_t &outWidth, uint32_t &outHeight,
                    std::vector<uint32_t> &outPixels, std::string *errorOut = nullptr);

// Writes packed RGBA8 uint32_t image (top row first) as binary P6 PPM.
bool WritePpmRgba8(const std::filesystem::path &path, uint32_t width, uint32_t height,
                   const uint32_t *pixels, std::string *errorOut = nullptr);

}        // namespace msplat::engine
