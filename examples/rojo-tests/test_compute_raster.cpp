// Compute raster: the preprocess pass against a CPU reference, the tile ranges, the order inside a tile, the
// image against the hardware path's, running out of room for instances, and the technique as SplatRenderer and
// rojo-renderer use it.

#include "capture.h"
#include "compute_raster.h"
#include "frame.h"
#include "splat_renderer.h"
#include "splat_scene.h"
#include "test_support.h"
#include "view.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/quaternion.hpp>
#include <iterator>
#include <limits>
#include <map>
#include <msplat/core/math/math.h>
#include <optional>
#include <random>
#include <set>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using namespace msplat::rojo::renderer;
using msplat::rojo::ComputeRaster;
using msplat::rojo::ComputeRasterSettings;
using msplat::rojo::Gaussian2D;
using msplat::rojo::SplatFrame;
using msplat::rojo::SplatInputs;
using msplat::rojo::SplatPrecompute;
using msplat::rojo::SplatRenderer;
using msplat::rojo::SplatScene;
using msplat::rojo::SplatSettings;
using msplat::rojo::SplatTechnique;
using msplat::rojo::TileInstances;

namespace
{

constexpr uint32_t kTileWidth     = ComputeRaster::kTileWidth;
constexpr uint32_t kTileHeight    = ComputeRaster::kTileHeight;
constexpr uint32_t kSubTileWidth  = ComputeRaster::kSubTileWidth;
constexpr uint32_t kSubTileHeight = ComputeRaster::kSubTileHeight;
constexpr uint32_t kUntouched     = 0xDEADBEEF;
constexpr uint32_t kShCoeffs      = 15;

uint32_t SplatIndex(uint32_t packedVal)
{
	return packedVal & ComputeRaster::kSplatIndexMask;
}

uint32_t SubTileMask(uint32_t packedVal)
{
	return packedVal >> ComputeRaster::kSubTileMaskShift;
}

using Image = std::vector<uint8_t>;        // Four channels, row 0 at the top

// ---- Splats and frames ----

const glm::vec3 kEye(0.5f, 0.75f, 4.0f);

glm::mat4 ViewMatrix()
{
	return glm::lookAt(kEye, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
}

// The settings of a target of `extent` pixels. `up` is the sign of projection[1][1].
SplatFrame MakeFrame(Extent2D extent, float up = 1.0f, const glm::mat4 &view = ViewMatrix(), float maxRadius = 2048.0f)
{
	const float width = float(extent.width), height = float(extent.height);
	glm::mat4   projection = glm::perspective(glm::radians(60.0f), width / height, 0.1f, 100.0f);
	projection[1][1] *= up;
	const glm::vec3 eye(glm::inverse(view)[3]);

	SplatFrame frame{
	    .cameraPos          = {eye.x, eye.y, eye.z, 1.0f},
	    .viewport           = {width, height},
	    .focal              = {projection[0][0] * width * 0.5f, projection[1][1] * height * 0.5f},
	    .splatScale         = 1.0f,
	    .alphaCullThreshold = 1.0f / 255.0f,
	    .maxSplatRadius     = maxRadius,
	    .enableSplatFilter  = 1,
	    .screenRotation     = {1.0f, 0.0f, 0.0f, 1.0f},
	    .basisViewport      = {1.0f / width, 1.0f / height},
	    .inverseFocalAdj    = 1.0f,
	    .sortAscending      = 0};
	std::memcpy(frame.view, &view[0][0], sizeof(frame.view));
	std::memcpy(frame.projection, &projection[0][0], sizeof(frame.projection));
	return frame;
}

struct Splat
{
	glm::vec3                        position;        // In mesh space
	glm::vec3                        scale{1.0f};
	glm::quat                        rotation{1.0f, 0.0f, 0.0f, 0.0f};
	glm::vec4                        color;
	std::array<glm::vec3, kShCoeffs> sh{};
	uint32_t                         mesh = 0;
};

// The input buffers, in the layout the renderer uploads.
struct Scene
{
	std::vector<msplat::rojo::PackedPosition>  positions;
	std::vector<msplat::rojo::PackedQuatScale> quatScale;
	std::vector<glm::uvec2>                    colors;
	std::vector<float>                         shRestFloat;        // Splat-major R..G..B.. (kShCoeffs * 3 per splat)
	std::vector<glm::mat4>                     modelMatrices{glm::mat4(1.0f)};

	std::vector<uint32_t> PackSh(uint32_t shDegree) const
	{
		return msplat::rojo::PackShRestMxInt8(shRestFloat, Count(), kShCoeffs * 3, shDegree);
	}

	uint32_t Count() const
	{
		return static_cast<uint32_t>(positions.size());
	}

	void Add(const Splat &splat)
	{
		const uint32_t colorBA = glm::packHalf2x16({splat.color.b, splat.color.a});
		positions.push_back({splat.position.x, splat.position.y, splat.position.z, (colorBA >> 16) | ((splat.mesh & 0xFFFFu) << 16)});
		quatScale.push_back(msplat::rojo::PackQuatScale(splat.scale, {splat.rotation.x, splat.rotation.y, splat.rotation.z, splat.rotation.w}));
		colors.emplace_back(glm::packHalf2x16({splat.color.r, splat.color.g}), colorBA);

		for (int channel = 0; channel < 3; ++channel)
		{
			for (uint32_t i = 0; i < kShCoeffs; ++i)
			{
				shRestFloat.push_back(splat.sh[i][channel]);
			}
		}
	}
};

// The world position that appears at `pixel` of the frame's target, `depth` in front of the camera.
glm::vec3 AtPixel(const SplatFrame &frame, glm::vec2 pixel, float depth)
{
	const glm::vec2 ndc(pixel.x / frame.viewport[0] * 2.0f - 1.0f, 1.0f - pixel.y / frame.viewport[1] * 2.0f);
	const glm::vec4 viewPosition(ndc.x * std::abs(depth) / frame.projection[0], ndc.y * std::abs(depth) / frame.projection[5], -depth, 1.0f);
	return glm::vec3(glm::inverse(glm::make_mat4(frame.view)) * viewPosition);
}

// A splat of about `sigma` pixels on every axis, at `pixel` and `depth`.
Splat Round(const SplatFrame &frame, glm::vec2 pixel, float depth, float sigma, glm::vec4 color)
{
	const float world = sigma * depth / std::abs(frame.focal[0]);
	return {.position = AtPixel(frame, pixel, depth), .scale = glm::vec3(world), .color = color};
}

// A splat that faces the camera, `major` by `minor` pixels, turned by `angle` in view space.
Splat Stroke(const SplatFrame &frame, glm::vec2 pixel, float depth, float major, float minor, float angle, glm::vec4 color)
{
	const float     perPixel = depth / std::abs(frame.focal[0]);
	const glm::mat3 toWorld  = glm::transpose(glm::mat3(glm::make_mat4(frame.view)));
	const glm::mat3 turn     = glm::mat3(glm::rotate(glm::mat4(1.0f), angle, glm::vec3(0.0f, 0.0f, 1.0f)));
	return {.position = AtPixel(frame, pixel, depth),
	        .scale    = glm::vec3(major, minor, minor) * perPixel,
	        .rotation = glm::normalize(glm::quat_cast(toWorld * turn)),
	        .color    = color};
}

// Splats all around the view: most visible, some past each of the culling tests, over three meshes.
Scene RandomScene(const SplatFrame &frame, uint32_t count, uint32_t seed)
{
	std::mt19937 random(seed);
	const auto   uniform = [&](float low, float high) { return std::uniform_real_distribution<float>(low, high)(random); };

	Scene      scene;
	const auto model = [](glm::vec3 offset, float angle, glm::vec3 axis, glm::vec3 scale) {
		return glm::translate(glm::mat4(1.0f), offset) * glm::rotate(glm::mat4(1.0f), angle, glm::normalize(axis)) * glm::scale(glm::mat4(1.0f), scale);
	};
	scene.modelMatrices     = {model({0.5f, -0.25f, 0.0f}, 0.7f, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}),
	                           model({-1.0f, 0.5f, 0.75f}, -1.3f, {1.0f, 1.0f, 0.0f}, {1.5f, 0.5f, 1.0f}),
	                           model({0.0f, 2.0f, -1.0f}, 2.4f, {0.3f, -0.5f, 0.8f}, {0.75f, 1.25f, 2.0f})};
	const glm::mat4 toWorld = glm::inverse(glm::make_mat4(frame.view));

	for (uint32_t i = 0; i < count; ++i)
	{
		Splat splat;
		splat.mesh = i % 3;
		// Mostly inside the view, with a tail to 2.2 in NDC; some near or behind the camera
		const float     depth = i % 11 == 5 ? uniform(-1.0f, 0.3f) : uniform(0.5f, 6.0f);
		const float     reach = i % 7 == 3 ? 2.2f : 1.0f;
		const glm::vec2 ndc(uniform(-reach, reach), uniform(-reach, reach));
		const glm::vec4 viewPosition(ndc.x * std::abs(depth) / frame.projection[0], ndc.y * std::abs(depth) / frame.projection[5], -depth, 1.0f);
		splat.position = glm::vec3(glm::inverse(scene.modelMatrices[splat.mesh]) * toWorld * viewPosition);

		splat.rotation   = glm::normalize(glm::quat(uniform(-1, 1), uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)));
		const float size = i % 13 == 1 ? 0.6f : 0.12f;
		splat.scale      = {uniform(0.2f, 1) * size, uniform(0.2f, 1) * size, uniform(0.2f, 1) * size};

		splat.color = {uniform(0, 1), uniform(0, 1), uniform(0, 1), i % 17 == 2 ? 0.001f : uniform(0.2f, 1)};
		for (glm::vec3 &coefficient : splat.sh)
		{
			coefficient = {uniform(-0.3f, 0.3f), uniform(-0.3f, 0.3f), uniform(-0.3f, 0.3f)};
		}
		scene.Add(splat);
	}
	return scene;
}

// ---- CPU reference ----

struct Expected
{
	glm::dvec2 screen;
	glm::dvec3 cov2d;
	glm::dvec3 conic;
	double     opacity;
	glm::dvec3 color;
	double     t;
	glm::dvec2 radii;        // Tight ellipse AABB half-extents (rx, ry), capped to maxSplatRadius
	double     depth;
};

// Real spherical harmonics of degrees 1 to 3, with the Condon-Shortley signs of 3D Gaussian splatting.
std::array<double, kShCoeffs> ShBasis(const glm::dvec3 &direction)
{
	const double x = direction.x, y = direction.y, z = direction.z;
	const auto   k = [](double numerator, double denominator) { return std::sqrt(numerator / (denominator * glm::pi<double>())); };
	return {-k(3, 4) * y,
	        k(3, 4) * z,
	        -k(3, 4) * x,
	        k(15, 4) * x * y,
	        -k(15, 4) * y * z,
	        k(5, 16) * (2 * z * z - x * x - y * y),
	        -k(15, 4) * x * z,
	        k(15, 16) * (x * x - y * y),
	        -k(35, 32) * y * (3 * x * x - y * y),
	        k(105, 4) * x * y * z,
	        -k(21, 32) * y * (4 * z * z - x * x - y * y),
	        k(7, 16) * z * (2 * z * z - 3 * x * x - 3 * y * y),
	        -k(21, 32) * x * (4 * z * z - x * x - y * y),
	        k(105, 16) * z * (x * x - y * y),
	        -k(35, 32) * x * (x * x - 3 * y * y)};
}

std::optional<Expected> Project(const Scene &scene, const SplatFrame &frame, uint32_t index, uint32_t shDegree)
{
	const glm::dmat4 view(glm::make_mat4(frame.view));
	const glm::dmat4 projection(glm::make_mat4(frame.projection));
	const auto      &pos = scene.positions[index];
	const glm::dmat4 model(scene.modelMatrices[pos.opacityMesh >> 16]);

	const glm::vec2 rg       = glm::unpackHalf2x16(scene.colors[index].x);
	const glm::vec2 ba       = glm::unpackHalf2x16(scene.colors[index].y);
	const double    rawAlpha = glm::unpackHalf2x16(pos.opacityMesh & 0xFFFFu).x;
	if (!(rawAlpha >= frame.alphaCullThreshold))
	{
		return std::nullopt;
	}
	const glm::dvec4 world        = model * glm::dvec4(double(pos.x), double(pos.y), double(pos.z), 1.0);
	const glm::dvec4 viewPosition = view * world;
	if (!(-viewPosition.z >= 0.1))
	{
		return std::nullopt;
	}
	const glm::dvec4 clip = projection * viewPosition;
	const glm::dvec2 ndc  = glm::dvec2(clip) / clip.w;
	if (!(std::abs(ndc.x) <= 1.5 && std::abs(ndc.y) <= 1.5))
	{
		return std::nullopt;
	}

	const auto &qs = scene.quatScale[index];
	if (!std::isfinite(qs.scaleX) || !std::isfinite(qs.scaleY) || !std::isfinite(qs.scaleZ))
	{
		return std::nullopt;
	}

	const double width = frame.viewport[0], height = frame.viewport[1];
	// Pixels, from the top left corner, y down
	const auto pixel = [&](const glm::dvec3 &point) {
		const glm::dvec4 c = projection * glm::dvec4(point, 1.0);
		return glm::dvec2((c.x / c.w + 1.0) * 0.5 * width, (1.0 - c.y / c.w) * 0.5 * height);
	};

	// The derivative of the pixel position by central differences. A centre that projects further than 1.3
	// half viewports from the image centre, along x or y, is moved in to that limit first.
	glm::dvec3 at(viewPosition);
	for (int k = 0; k < 2; ++k)
	{
		const double limit = 1.3 * 0.5 * frame.viewport[k] / std::abs(double(frame.focal[k])) * -at.z;
		at[k]              = std::clamp(at[k], -limit, limit);
	}
	const double step = 1e-5 * -at.z;
	glm::dmat3x2 jacobian;
	for (int axis = 0; axis < 3; ++axis)
	{
		glm::dvec3 offset(0.0);
		offset[axis]   = step;
		jacobian[axis] = (pixel(at + offset) - pixel(at - offset)) / (2.0 * step);
	}

	const glm::vec4  q = msplat::rojo::UnpackQuatSmallestThree(qs.quat);
	const glm::dquat dq(q.w, q.x, q.y, q.z);
	const glm::dmat3 rotScale = glm::mat3_cast(dq) * glm::dmat3(glm::dvec3(qs.scaleX, 0.0, 0.0), glm::dvec3(0.0, qs.scaleY, 0.0), glm::dvec3(0.0, 0.0, qs.scaleZ));
	const glm::dmat3 mesh     = rotScale * glm::transpose(rotScale);
	const glm::dmat3 toView   = glm::dmat3(view) * glm::dmat3(model);
	const glm::dmat2 screen   = jacobian * (toView * mesh * glm::transpose(toView)) * glm::transpose(jacobian);
	double           a        = screen[0][0];
	const double     b        = screen[1][0];
	double           c        = screen[1][1];

	double alphaScale = 1.0;
	if (frame.enableSplatFilter != 0)
	{
		const double before = std::max(a * c - b * b, 0.0);
		a += 0.3;
		c += 0.3;
		alphaScale = std::clamp(std::sqrt(before / std::max(a * c - b * b, 1e-20)), 0.0, 1.0);
	}
	if (ba.y * alphaScale < frame.alphaCullThreshold)
	{
		return std::nullopt;
	}
	if (a * c - b * b <= 1e-6)
	{
		a += 1e-6;
		c += 1e-6;
	}
	const double determinant = a * c - b * b;
	const double mid         = 0.5 * (a + c);
	const double spread      = std::sqrt(std::max(0.1, mid * mid - determinant));
	if (determinant <= 0.0 || mid - spread <= 0.0)
	{
		return std::nullopt;
	}

	const double opacity = ba.y * alphaScale;
	const double tBase   = std::min(8.0, 2.0 * std::log(std::max(opacity * 255.0, 1.0)));
	const double t       = tBase * double(frame.splatScale) * double(frame.splatScale);
	if (t <= 0.0)
	{
		return std::nullopt;
	}

	const glm::dvec3 direction = glm::normalize(glm::dvec3(frame.cameraPos[0], frame.cameraPos[1], frame.cameraPos[2]) - glm::dvec3(world));
	glm::dvec3       rgb(rg.x, rg.y, ba.x);
	uint32_t         effDegree = shDegree;
	if (frame.shLodPixels > 0.0f && shDegree > 0)
	{
		const double lambda1 = std::max(mid + spread, 1e-8);
		const double rPix    = std::min(std::sqrt(t * lambda1), double(frame.maxSplatRadius));
		if (rPix < 0.5 * double(frame.shLodPixels))
		{
			effDegree = 0;
		}
		else if (rPix < double(frame.shLodPixels))
		{
			effDegree = std::min(shDegree, 1u);
		}
		else if (rPix < 2.0 * double(frame.shLodPixels))
		{
			effDegree = std::min(shDegree, 2u);
		}
	}
	const auto basis = ShBasis(direction);
	if (effDegree > 0)
	{
		const std::vector<uint32_t> shRest = scene.PackSh(shDegree);
		for (uint32_t i = 0; i < (effDegree + 1) * (effDegree + 1) - 1; ++i)
		{
			for (int channel = 0; channel < 3; ++channel)
			{
				rgb[channel] += basis[i] * msplat::rojo::UnpackShRestMxInt8(shRest, shDegree, index, i, channel);
			}
		}
	}

	return Expected{.screen  = pixel(glm::dvec3(viewPosition)),
	                .cov2d   = glm::dvec3(a, b, c),
	                .conic   = glm::dvec3(c, -b, a) / determinant,
	                .opacity = opacity,
	                .color   = glm::max(rgb, glm::dvec3(0.0)),
	                .t       = t,
	                .radii   = {std::min(std::sqrt(t * a), double(frame.maxSplatRadius)), std::min(std::sqrt(t * c), double(frame.maxSplatRadius))},
	                .depth   = -viewPosition.z};
}

bool IsUntouched(const Gaussian2D &gaussian)
{
	uint32_t words[6];
	std::memcpy(words, &gaussian, sizeof(words));
	for (uint32_t word : words)
	{
		if (word != kUntouched)
		{
			return false;
		}
	}
	return true;
}

// (a, b, c) of a x^2 + 2 b x y + c y^2, as in Expected, from the pre-scaled Cholesky factor the shader keeps.
glm::dvec3 Conic(const Gaussian2D &gaussian)
{
	constexpr double kInvHalfLog2E = 1.0 / 0.7213475204444817;
	const glm::vec2  xy            = glm::unpackHalf2x16(gaussian.factorXY);
	const glm::vec2  zo            = glm::unpackHalf2x16(gaussian.factorZOpacity);
	const double     l11 = xy.x, l21 = xy.y, l22 = zo.x;
	return glm::dvec3(l11 * l11, l11 * l21, l21 * l21 + l22 * l22) * kInvHalfLog2E;
}

double Opacity(const Gaussian2D &gaussian)
{
	return std::exp2(double(glm::unpackHalf2x16(gaussian.factorZOpacity).y));
}

glm::dvec4 Color(const Gaussian2D &gaussian)
{
	const glm::vec2 rg = glm::unpackHalf2x16(gaussian.colorRG);
	const glm::vec2 ba = glm::unpackHalf2x16(gaussian.colorBA);
	return {rg.x, rg.y, ba.x, ba.y};
}

double SplatDepth(const Scene &scene, const SplatFrame &frame, uint32_t index)
{
	const glm::dmat4 view(glm::make_mat4(frame.view));
	const auto      &pos = scene.positions[index];
	const glm::dmat4 model(scene.modelMatrices[pos.opacityMesh >> 16]);
	return -(view * model * glm::dvec4(double(pos.x), double(pos.y), double(pos.z), 1.0)).z;
}

uint32_t QuantizeDepthRef(double depth, uint32_t depthBits, double depthScale = ComputeRaster::kDepthScale)
{
	const uint32_t quantBits = std::min(depthBits, 24u);
	const uint32_t maxKey    = (1u << quantBits) - 1u;
	const double   q         = depth / (depth + depthScale);
	return std::min<uint32_t>(static_cast<uint32_t>(std::llround(q * double(maxKey))), maxKey);
}

bool MatchesPackedDepthKey(uint32_t key, uint32_t depthBits, double expectedDepth)
{
	const uint32_t depthMask = depthBits >= 32 ? 0xFFFFFFFFu : ((1u << depthBits) - 1u);
	const uint32_t actual    = key & depthMask;
	const uint32_t expected  = QuantizeDepthRef(expectedDepth, depthBits);
	const uint32_t quantBits = std::min(depthBits, 24u);
	const uint32_t tolerance = std::max<uint32_t>(2u, 1u << (quantBits > 16 ? quantBits - 16 : 0));
	return actual >= (expected > tolerance ? expected - tolerance : 0u) && actual <= expected + tolerance;
}

uint32_t TilesX(uint32_t width)
{
	return (width + kTileWidth - 1) / kTileWidth;
}

uint32_t TilesY(uint32_t height)
{
	return (height + kTileHeight - 1) / kTileHeight;
}

// Whether the ellipse d^T conic d <= threshold overlaps the rectangle [x0, x1] x [y0, y1] (in pixels).
bool EllipseOverlapsRect(const Expected &expected, double x0, double x1, double y0, double y1, double threshold)
{
	const double rx0 = x0 - expected.screen.x;
	const double rx1 = x1 - expected.screen.x;
	const double ry0 = y0 - expected.screen.y;
	const double ry1 = y1 - expected.screen.y;
	if (rx0 <= 0.0 && 0.0 <= rx1 && ry0 <= 0.0 && 0.0 <= ry1)
	{
		return true;
	}
	const double qa   = expected.conic.x;
	const double qb   = expected.conic.y;
	const double qc   = expected.conic.z;
	const auto   form = [&](double x, double y) { return qa * x * x + 2.0 * qb * x * y + qc * y * y; };
	const double ex0  = std::clamp(-qb * ry0 / qa, rx0, rx1);
	const double ex1  = std::clamp(-qb * ry1 / qa, rx0, rx1);
	const double ey0  = std::clamp(-qb * rx0 / qc, ry0, ry1);
	const double ey1  = std::clamp(-qb * rx1 / qc, ry0, ry1);
	return std::min({form(ex0, ry0), form(ex1, ry1), form(rx0, ey0), form(rx1, ey1)}) <= threshold;
}

// The 32x16 super-tiles overlapped by the splat's opacity-adaptive ellipse, mapped to their exact 4-bit
// 16x8 sub-tile overlap mask (ignoring wholly off-screen sub-tiles on non-aligned targets).
// `margin` shrinks (< 0) or expands (> 0) the AABB and sub-tile rectangles by pixels for boundary tolerance checks.
std::map<uint32_t, uint32_t> TouchedSubTileMasks(const Expected &expected, Extent2D extent, double margin = 0.0)
{
	std::map<uint32_t, uint32_t> masks;
	const double                 rx = expected.radii.x + margin;
	const double                 ry = expected.radii.y + margin;
	if (rx < 0.0 || ry < 0.0)
	{
		return masks;
	}
	const int    right     = static_cast<int>(TilesX(extent.width)) - 1;
	const int    bottom    = static_cast<int>(TilesY(extent.height)) - 1;
	const int    firstX    = std::max(0, static_cast<int>(std::floor((expected.screen.x - rx) / kTileWidth)));
	const int    lastX     = std::min(right, static_cast<int>(std::floor((expected.screen.x + rx) / kTileWidth)));
	const int    firstY    = std::max(0, static_cast<int>(std::floor((expected.screen.y - ry) / kTileHeight)));
	const int    lastY     = std::min(bottom, static_cast<int>(std::floor((expected.screen.y + ry) / kTileHeight)));
	const double threshold = expected.t * (margin < 0.0 ? 0.995 : margin > 0.0 ? 1.005 :
	                                                                             1.0);
	for (int y = firstY; y <= lastY; ++y)
	{
		for (int x = firstX; x <= lastX; ++x)
		{
			uint32_t subMask = 0;
			for (uint32_t sy = 0; sy < 2; ++sy)
			{
				const uint32_t baseY = uint32_t(y) * kTileHeight + sy * kSubTileHeight;
				if (baseY >= extent.height)
				{
					continue;
				}
				for (uint32_t sx = 0; sx < 2; ++sx)
				{
					const uint32_t baseX = uint32_t(x) * kTileWidth + sx * kSubTileWidth;
					if (baseX >= extent.width)
					{
						continue;
					}
					const double x0 = double(baseX) - margin;
					const double x1 = double(baseX + kSubTileWidth) + margin;
					const double y0 = double(baseY) - margin;
					const double y1 = double(baseY + kSubTileHeight) + margin;
					if (x0 <= x1 && y0 <= y1 && EllipseOverlapsRect(expected, x0, x1, y0, y1, threshold))
					{
						subMask |= 1u << (sy * 2u + sx);
					}
				}
			}
			if (subMask != 0)
			{
				masks.emplace(uint32_t(y * (right + 1) + x), subMask);
			}
		}
	}
	return masks;
}

std::set<uint32_t> TouchedTiles(const Expected &expected, Extent2D extent, double margin = 0.0)
{
	std::set<uint32_t> tiles;
	for (const auto &[tile, mask] : TouchedSubTileMasks(expected, extent, margin))
	{
		(void) mask;
		tiles.insert(tile);
	}
	return tiles;
}

// ---- GPU runs ----

// Uploads a scene's inputs at the start of a list. The buffers live as long as the object.
class Inputs
{
  public:
	Inputs(Device &device, const Scene &scene, uint32_t shDegree) :
	    m_device(device), m_scene(scene), m_shDegree(shDegree)
	{}
	~Inputs()
	{
		for (Buffer buffer : m_buffers)
		{
			m_device.destroy(buffer);
		}
	}

	SplatInputs Get()
	{
		if (m_buffers.empty())
		{
			const auto upload = [&](const auto &data) {
				const auto bytes = std::as_bytes(std::span(data));
				m_buffers.push_back(m_device.createBuffer({.size = std::max<uint64_t>(bytes.size(), 16), .memory = Memory::Upload, .label = "splat input"}, bytes).value());
				return m_device.address(m_buffers.back());
			};
			m_inputs = {.positions     = upload(m_scene.positions),
			            .quatScale     = upload(m_scene.quatScale),
			            .colors        = upload(m_scene.colors),
			            .shRest        = m_shDegree > 0 ? upload(m_scene.PackSh(m_shDegree)) : Addr{},
			            .modelMatrices = upload(m_scene.modelMatrices),
			            .count         = m_scene.Count(),
			            .shDegree      = m_shDegree};
		}
		return m_inputs;
	}

  private:
	Device             &m_device;
	const Scene        &m_scene;
	uint32_t            m_shDegree;
	std::vector<Buffer> m_buffers;
	SplatInputs         m_inputs{};
};

// What the preprocess pass left in buffers of the test's own, all filled with garbage before.
struct Preprocessed
{
	uint32_t                counter   = 0;
	uint32_t                depthBits = 0;
	std::vector<Gaussian2D> gaussians;
	std::vector<glm::uvec2> pairs;        // Whole buffer: uint2((tile << depthBits) | qDepth, splatIndex)
};

// Runs the pass with room for `capacity` instances in buffers that hold `held`.
std::optional<Preprocessed> RunPreprocess(const Scene &scene, const SplatFrame &frame, uint32_t shDegree, Extent2D extent,
                                          uint32_t capacity, uint32_t held)
{
	TestDevice test;
	if (!test.valid)
	{
		return std::nullopt;
	}
	Device               &device = test.device;
	Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, scene.Count());
	if (!raster)
	{
		std::cerr << "Create: " << raster.error().message << std::endl;
		return std::nullopt;
	}

	std::vector<std::pair<Buffer, uint64_t>> sized;
	std::vector<Buffer>                      buffers;
	const auto                               create = [&](uint64_t size) {
		sized.emplace_back(Buffer{}, size);
		buffers.push_back(device.createBuffer({.size = size, .usage = BufferUsage::ShaderWrite, .label = "preprocess test"}).value());
		sized.back().first = buffers.back();
		return buffers.back();
	};
	const TileInstances outputs{.gaussians = create(scene.Count() * sizeof(Gaussian2D)),
	                            .pairs     = create(held * sizeof(glm::uvec2)),
	                            .counter   = create(sizeof(uint32_t)),
	                            .capacity  = capacity};
	Preprocessed        result;
	{
		Inputs      inputs(device, scene, shDegree);
		Transfer    transfer(device);
		const Fence fence = device.createFence(0, "preprocessed").value();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "preprocess");
		for (const auto &[buffer, size] : sized)
		{
			list.fillBuffer(buffer, 0, size, kUntouched);
		}
		list.barrier(std::array{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}});
		raster->Preprocess(device, list, inputs.Get(), frame, extent, outputs);
		list.barrier(std::array{kComputeToCopy});
		const Buffer gaussians = transfer.Readback(list, outputs.gaussians, scene.Count() * sizeof(Gaussian2D));
		const Buffer pairs     = transfer.Readback(list, outputs.pairs, held * sizeof(glm::uvec2));
		const Buffer counter   = transfer.Readback(list, outputs.counter, sizeof(uint32_t));
		SubmitAndWait(device, list, fence);

		result = {.counter   = transfer.Read<uint32_t>(counter, 1)[0],
		          .depthBits = ComputeRaster::DepthBits(TilesX(extent.width) * TilesY(extent.height)),
		          .gaussians = transfer.Read<Gaussian2D>(gaussians, scene.Count()),
		          .pairs     = transfer.Read<glm::uvec2>(pairs, held)};
		device.destroy(fence);
	}
	for (Buffer buffer : buffers)
	{
		device.destroy(buffer);
	}
	raster->Destroy(device);
	return result;
}

// One frame of a ComputeRaster, read back.
struct Drawn
{
	uint32_t                capacity    = 0;
	uint32_t                counter     = 0;
	uint32_t                depthBits   = 0;
	uint32_t                activeTiles = 0;
	glm::uvec3              tileGroups{0, 0, 0};
	std::vector<Gaussian2D> gaussians;
	std::vector<glm::ivec2> ranges;
	std::vector<uint32_t>   tileOrder;
	std::vector<glm::uvec2> sortedPairs;        // Of the whole capacity: uint2(packedKey, splatIndex)
	Image                   image;

	// The instances the passes after preprocess see
	uint32_t Instances() const
	{
		return std::min(counter, capacity);
	}
};

struct View
{
	SplatFrame frame;
	Extent2D   extent;
	ClearColor clear{0.0f, 0.0f, 0.0f, 1.0f};        // What the splats are composited over
};

// Records one list per view on one ComputeRaster, composites it over the view's colour, and reads everything back.
std::optional<std::vector<Drawn>> Draw(const Scene &scene, std::span<const View> views, const ComputeRasterSettings &settings = {})
{
	TestDevice test;
	if (!test.valid)
	{
		return std::nullopt;
	}
	Device               &device = test.device;
	Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, scene.Count(), settings);
	if (!raster)
	{
		std::cerr << "Create: " << raster.error().message << std::endl;
		return std::nullopt;
	}

	std::vector<Drawn> results;
	{
		Inputs      inputs(device, scene, 0);
		Transfer    transfer(device);
		const Fence fence = device.createFence(0, "drawn").value();
		uint64_t    value = 0;
		for (const View &view : views)
		{
			const uint32_t width = view.extent.width, height = view.extent.height;
			const uint32_t rowPitch = (width * 4 + 255) / 256 * 256;
			const Texture  target   = device.createTexture({.format = Format::RGBA8Unorm, .extent = {width, height, 1}, .usage = TextureUsage::RenderTarget, .label = "target"}).value();
			const Buffer   pixels   = device.createBuffer({.size = uint64_t(rowPitch) * height, .memory = Memory::Readback, .label = "image"}).value();

			const Result<void> resized = raster->Resize(device, view.extent);
			if (!resized)
			{
				std::cerr << "Resize: " << resized.error().message << std::endl;
				return std::nullopt;
			}
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "compute raster");
			raster->Rasterize(device, list, inputs.Get(), view.frame);

			const std::array toTarget{TextureBarrier{.texture = target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
			list.barrier({}, {}, toTarget);
			const std::array colors{ColorAttachment{.texture = target, .load = LoadOp::Clear, .clear = view.clear}};
			list.beginRenderPass({.colors = colors, .area = {0, 0, width, height}, .label = "composite"});
			list.setViewport({.width = float(width), .height = float(height)});
			list.setScissor({0, 0, width, height});
			raster->Composite(device, list);
			list.endRenderPass();

			const std::array toCopy{TextureBarrier{.texture = target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
			list.barrier(std::array{kComputeToCopy}, {}, toCopy);
			list.copyTextureToBuffer(target, {.extent = {width, height, 1}}, pixels, {.rowPitch = rowPitch});

			const TileInstances written     = raster->Instances();
			const uint32_t      capacity    = raster->Capacity();
			const uint32_t      tiles       = TilesX(width) * TilesY(height);
			const Buffer        counter     = transfer.Readback(list, written.counter, sizeof(uint32_t));
			const Buffer        gaussian    = transfer.Readback(list, written.gaussians, std::max(scene.Count(), 1u) * sizeof(Gaussian2D));
			const Buffer        ranges      = transfer.Readback(list, raster->TileRanges(), tiles * sizeof(glm::ivec2));
			const Buffer        tileOrder   = transfer.Readback(list, raster->TileOrder(), tiles * sizeof(uint32_t));
			const Buffer        tileArgs    = transfer.Readback(list, raster->TileArgs(), 4 * sizeof(uint32_t));
			const Buffer        sortedPairs = transfer.Readback(list, raster->SortedPairs(), capacity * sizeof(glm::uvec2));
			Submit(device, list, fence, ++value);
			device.wait({fence, value}, UINT64_MAX);

			const uint32_t              keyBits = settings.enable24BitSort && tiles <= 4096u ? 24u : 32u;
			const std::vector<uint32_t> args    = transfer.Read<uint32_t>(tileArgs, 4);
			Drawn                       drawn{.capacity    = capacity,
			                                  .counter     = transfer.Read<uint32_t>(counter, 1)[0],
			                                  .depthBits   = ComputeRaster::DepthBits(tiles, keyBits),
			                                  .activeTiles = args[3],
			                                  .tileGroups  = {args[0], args[1], args[2]},
			                                  .gaussians   = transfer.Read<Gaussian2D>(gaussian, scene.Count()),
			                                  .ranges      = transfer.Read<glm::ivec2>(ranges, tiles),
			                                  .tileOrder   = transfer.Read<uint32_t>(tileOrder, tiles),
			                                  .sortedPairs = transfer.Read<glm::uvec2>(sortedPairs, capacity),
			                                  .image       = Image(size_t(width) * height * 4)};
			for (uint32_t row = 0; row < height; ++row)
			{
				std::memcpy(drawn.image.data() + size_t(row) * width * 4, device.cpuPointer(pixels) + size_t(row) * rowPitch, width * 4);
			}
			results.push_back(std::move(drawn));
			device.destroy(pixels);
			device.destroy(target);
		}
		device.destroy(fence);
	}
	raster->Destroy(device);
	return results;
}

// The splats of each tile, in the order they are drawn, after checking that the ranges cut the sorted
// pairs into one piece per tile, each nearest first by quantized depth.
std::optional<std::vector<std::vector<uint32_t>>> TileLists(const Drawn &drawn, const Scene &scene, const SplatFrame &frame)
{
	const auto fail = [](const std::string &message) {
		std::cerr << message << std::endl;
		return std::nullopt;
	};
	std::vector<std::vector<uint32_t>> lists(drawn.ranges.size());
	uint32_t                           listed = 0;
	for (uint32_t tile = 0; tile < drawn.ranges.size(); ++tile)
	{
		const glm::ivec2 range = drawn.ranges[tile];
		if (range == glm::ivec2(-1, -1))
		{
			continue;
		}
		if (range.x < 0 || range.y <= range.x || uint32_t(range.y) > drawn.Instances())
		{
			return fail(std::format("tile {} has the range {} to {} of {} instances", tile, range.x, range.y, drawn.Instances()));
		}
		std::set<uint32_t> seenInTile;
		for (int i = range.x; i < range.y; ++i)
		{
			const glm::uvec2 pair    = drawn.sortedPairs[i];
			const uint32_t   pairT   = pair.x >> drawn.depthBits;
			const uint32_t   splat   = SplatIndex(pair.y);
			const uint32_t   subMask = SubTileMask(pair.y);
			if (pairT != tile || splat >= drawn.gaussians.size() || subMask == 0 || !seenInTile.insert(splat).second)
			{
				return fail(std::format("tile {} lists splat {} (tile {}, subMask {:#x}) at {}, which is not a unique entry of its own", tile, splat, pairT, subMask, i));
			}
			++listed;
			if (i > range.x)
			{
				const glm::uvec2 prev = drawn.sortedPairs[i - 1];
				if (prev.x > pair.x)
				{
					return fail(std::format("tile {} has out-of-order key {} before {}", tile, prev.x, pair.x));
				}
				const uint32_t prevSplat = SplatIndex(prev.y);
				const double   near      = SplatDepth(scene, frame, prevSplat);
				const double   far       = SplatDepth(scene, frame, splat);
				if (near > far + 1e-3 * std::max(near, far))
				{
					return fail(std::format("tile {} draws splat {} at depth {} before splat {} at depth {}", tile, prevSplat, near, splat, far));
				}
			}
			lists[tile].push_back(splat);
		}
	}
	if (listed != drawn.Instances())
	{
		return fail(std::format("{} of {} instances are in a tile's range", listed, drawn.Instances()));
	}
	return lists;
}

// The splats of each tile are those whose boxes touch it.
bool ListsTheSplatsOfEachTile(const Drawn &drawn, const Scene &scene, const View &view)
{
#ifdef MSPLAT_ROJO_NULL
	// The null backend writes nothing to check.
	return true;
#endif
	const auto lists = TileLists(drawn, scene, view.frame);
	if (!lists)
	{
		return false;
	}
	std::vector<std::set<uint32_t>> expected(lists->size());
	uint32_t                        instances = 0;
	for (uint32_t splat = 0; splat < scene.Count(); ++splat)
	{
		if (const std::optional<Expected> projected = Project(scene, view.frame, splat, 0))
		{
			for (uint32_t tile : TouchedTiles(*projected, view.extent))
			{
				expected[tile].insert(splat);
				++instances;
			}
		}
	}
	if (instances != drawn.counter || drawn.counter > drawn.capacity)
	{
		std::cerr << "expected " << instances << " instances, got " << drawn.counter << " with room for " << drawn.capacity << std::endl;
		return false;
	}
	for (uint32_t tile = 0; tile < lists->size(); ++tile)
	{
		std::set<uint32_t> listed((*lists)[tile].begin(), (*lists)[tile].end());
		if (listed != expected[tile])
		{
			std::cerr << "tile " << tile << " lists " << listed.size() << " splats, expected " << expected[tile].size() << std::endl;
			return false;
		}
	}
	return true;
}

// The image of the tile shader and the composite, from the reference in double: at each pixel the splats whose
// boxes touch its tile, nearest first, then the view's colour behind them.
bool MatchesTheBlend(const Drawn &drawn, const Scene &scene, const View &view)
{
#ifdef MSPLAT_ROJO_NULL
	return true;
#endif
	struct Projected
	{
		Expected                     splat;
		std::map<uint32_t, uint32_t> subTileMasks;
	};
	std::vector<Projected> splats;
	for (uint32_t i = 0; i < scene.Count(); ++i)
	{
		if (const std::optional<Expected> projected = Project(scene, view.frame, i, 0))
		{
			splats.push_back({*projected, TouchedSubTileMasks(*projected, view.extent)});
		}
	}
	std::ranges::stable_sort(splats, {}, [](const Projected &p) { return p.splat.depth; });

	// The target holds its clear colour in 8 bits
	const auto       stored = [](float value) { return std::round(value * 255.0f) / 255.0; };
	const glm::dvec4 clear(stored(view.clear.r), stored(view.clear.g), stored(view.clear.b), stored(view.clear.a));
	uint32_t         compared = 0;
	for (uint32_t row = 0; row < view.extent.height; ++row)
	{
		for (uint32_t column = 0; column < view.extent.width; ++column)
		{
			const uint32_t tile   = (row / kTileHeight) * TilesX(view.extent.width) + column / kTileWidth;
			const uint32_t subBit = 1u << ((((row % kTileHeight) / kSubTileHeight) << 1) | ((column % kTileWidth) / kSubTileWidth));
			glm::dvec3     accumulated(0.0);
			double         transmittance = 1.0;
			bool           atTheCutoff   = false;
			for (const Projected &p : splats)
			{
				const auto found = p.subTileMasks.find(tile);
				if (found == p.subTileMasks.end() || (found->second & subBit) == 0 || transmittance < 1.0 / 255.0)
				{
					continue;
				}
				const glm::dvec2 d     = glm::dvec2(column + 0.5, row + 0.5) - p.splat.screen;
				const double     form  = p.splat.conic.x * d.x * d.x + 2.0 * p.splat.conic.y * d.x * d.y + p.splat.conic.z * d.y * d.y;
				const double     alpha = std::min(0.99, p.splat.opacity * std::exp(-0.5 * form));
				// Within the shader's precision of the cutoff, where either answer is right
				atTheCutoff = atTheCutoff || std::abs(alpha * 255.0 - 1.0) < 0.02;
				if (alpha >= 1.0 / 255.0)
				{
					accumulated += transmittance * alpha * p.splat.color;
					transmittance *= 1.0 - alpha;
				}
			}
			if (atTheCutoff)
			{
				continue;
			}
			++compared;
			const glm::dvec4 expected = glm::clamp(glm::dvec4(accumulated + transmittance * glm::dvec3(clear), clear.a), 0.0, 1.0) * 255.0;
			const size_t     at       = (size_t(row) * view.extent.width + column) * 4;
			for (int channel = 0; channel < 4; ++channel)
			{
				if (std::abs(drawn.image[at + channel] - expected[channel]) > 1.5)
				{
					std::cerr << "pixel (" << column << ", " << row << ") channel " << channel << ": expected " << expected[channel] << " but got " << int(drawn.image[at + channel]) << std::endl;
					return false;
				}
			}
		}
	}
	if (compared * 10 < view.extent.width * view.extent.height * 9)
	{
		std::cerr << "only " << compared << " pixels are clear of the cutoff" << std::endl;
		return false;
	}
	return true;
}

bool IsBlack(const Image &image)
{
	for (size_t i = 0; i < image.size(); ++i)
	{
		if (image[i] != (i % 4 == 3 ? 255 : 0))
		{
			return false;
		}
	}
	return true;
}

// ---- Both paths through SplatRenderer ----

struct RendererFrame
{
	SplatFrame    frame;
	Extent2D      extent;
	SplatSettings settings;
};

// Each frame over opaque black, submitted without waiting for the one before.
std::vector<Image> RunFrames(Device &device, SplatRenderer &renderer, const SplatInputs &inputs, std::span<const RendererFrame> frames)
{
	struct Output
	{
		Texture  target;
		Buffer   readback;
		uint32_t rowPitch;
	};
	const Fence         fence = device.createFence(0, "frames").value();
	std::vector<Output> outputs;
	for (const RendererFrame &frame : frames)
	{
		const uint32_t rowPitch = (frame.extent.width * 4 + 255) / 256 * 256;
		outputs.push_back({device.createTexture({.format = Format::RGBA8Unorm, .extent = {frame.extent.width, frame.extent.height, 1}, .usage = TextureUsage::RenderTarget, .label = "frame"}).value(),
		                   device.createBuffer({.size = uint64_t(rowPitch) * frame.extent.height, .memory = Memory::Readback, .label = "frame"}).value(),
		                   rowPitch});
	}
	for (size_t f = 0; f < frames.size(); ++f)
	{
		const Extent2D extent = frames[f].extent;
		renderer.Resize(device, extent, frames[f].settings).value();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "frame");
		renderer.Prepare(device, list, inputs, frames[f].frame, frames[f].settings);
		renderer.Rasterize(device, list);
		const std::array toTarget{TextureBarrier{.texture = outputs[f].target, .dstStage = Stage::ColorAttachment, .dstAccess = Access::ColorAttachmentRead | Access::ColorAttachmentWrite, .oldLayout = Layout::Undefined, .newLayout = Layout::ColorAttachment}};
		list.barrier({}, {}, toTarget);
		const std::array colors{ColorAttachment{.texture = outputs[f].target, .load = LoadOp::Clear, .clear = {0.0f, 0.0f, 0.0f, 1.0f}}};
		list.beginRenderPass({.colors = colors, .area = {0, 0, extent.width, extent.height}, .label = "splats"});
		list.setViewport({.width = float(extent.width), .height = float(extent.height)});
		list.setScissor({0, 0, extent.width, extent.height});
		renderer.Draw(device, list);
		list.endRenderPass();
		const std::array toCopy{TextureBarrier{.texture = outputs[f].target, .srcStage = Stage::ColorAttachment, .srcAccess = Access::ColorAttachmentWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyRead, .oldLayout = Layout::ColorAttachment, .newLayout = Layout::CopySrc}};
		list.barrier({}, {}, toCopy);
		list.copyTextureToBuffer(outputs[f].target, {.extent = {extent.width, extent.height, 1}}, outputs[f].readback, {.rowPitch = outputs[f].rowPitch});
		Submit(device, list, fence, f + 1);
	}
	device.wait({fence, frames.size()}, UINT64_MAX);

	std::vector<Image> images;
	for (size_t f = 0; f < frames.size(); ++f)
	{
		const uint32_t width = frames[f].extent.width, height = frames[f].extent.height;
		Image          image(size_t(width) * height * 4);
		for (uint32_t row = 0; row < height; ++row)
		{
			std::memcpy(image.data() + size_t(row) * width * 4, device.cpuPointer(outputs[f].readback) + size_t(row) * outputs[f].rowPitch, width * 4);
		}
		images.push_back(std::move(image));
		device.destroy(outputs[f].readback);
		device.destroy(outputs[f].target);
	}
	device.destroy(fence);
	return images;
}

// ---- Splats of many sizes ----

using Instances = std::set<std::pair<uint32_t, uint32_t>>;        // (splat, tile)

// A flat camera-facing splat in view XY, so its 2D screen ellipse has no off-axis perspective stretch.
Splat Disk(const SplatFrame &frame, glm::vec2 pixel, float depth, float sigmaX, float sigmaY, glm::vec4 color)
{
	const float     perPixel = depth / std::abs(frame.focal[0]);
	const glm::mat3 toWorld  = glm::transpose(glm::mat3(glm::make_mat4(frame.view)));
	const float     sigmaZ   = std::min(sigmaX, sigmaY) * 1e-3f;
	return {.position = AtPixel(frame, pixel, depth),
	        .scale    = glm::vec3(sigmaX, sigmaY, sigmaZ) * perPixel,
	        .rotation = glm::normalize(glm::quat_cast(toWorld)),
	        .color    = color};
}

// A circular splat whose tight ellipse AABB has this radius in pixels, found with the reference.
Splat Boxed(const SplatFrame &frame, glm::vec2 pixel, float depth, float radius, glm::vec4 color)
{
	float sigma = radius / 3.0f;
	for (int i = 0; i < 32; ++i)
	{
		Scene probe;
		probe.Add(Disk(frame, pixel, depth, sigma, sigma, color));
		sigma *= radius / static_cast<float>(Project(probe, frame, 0, 0)->radii.x);
	}
	return Disk(frame, pixel, depth, sigma, sigma, color);
}

// A horizontal stroke whose tight ellipse AABB has `rx` pixels horizontally and `ry` pixels vertically.
Splat BoxedStrip(const SplatFrame &frame, glm::vec2 pixel, float depth, float rx, float ry, glm::vec4 color)
{
	float major = rx / 3.0f;
	float minor = ry / 3.0f;
	for (int i = 0; i < 32; ++i)
	{
		Scene probe;
		probe.Add(Disk(frame, pixel, depth, major, minor, color));
		const Expected p = Project(probe, frame, 0, 0).value();
		major *= rx / static_cast<float>(p.radii.x);
		minor *= ry / static_cast<float>(p.radii.y);
	}
	return Disk(frame, pixel, depth, major, minor, color);
}

// How a splat lies over the target, and the number of 16x8 tiles its ellipse then touches.
struct BoxKind
{
	float    offsetX;        // Of the centre from a tile's left edge
	float    offsetY;        // Of the centre from a tile's top edge
	float    rx;
	float    ry;
	uint32_t tiles;
	bool     strip = false;        // Horizontal 1-row ellipse along the top row of tiles
};

struct MixedScene
{
	Scene     scene;
	Instances instances;
};

// For a target of 1280 by 1024 pixels (40x64 super-tiles of 32x16), in thread groups of 256: the first has only
// splats of 16 super-tiles, the most a group can reserve for; the third only splats that touch none or more than 16;
// the second and the last, which is partly filled, every kind. Nothing when an ellipse does not touch the expected
// count of super-tiles.
std::optional<MixedScene> MixedSizes(const SplatFrame &frame, Extent2D extent)
{
	constexpr std::array kinds{BoxKind{16.0f, 8.0f, 8.0f, 4.0f, 1}, BoxKind{0.0f, 0.0f, 16.0f, 8.0f, 4},
	                           BoxKind{16.0f, 8.0f, 32.0f, 16.0f, 9}, BoxKind{0.0f, 0.0f, 54.0f, 27.0f, 16},
	                           BoxKind{0.0f, 8.0f, 240.0f, 4.0f, 16, true}, BoxKind{16.0f, 8.0f, 256.0f, 4.0f, 17, true},
	                           BoxKind{16.0f, 8.0f, 64.0f, 32.0f, 21}, BoxKind{0.0f, 0.0f, 112.0f, 56.0f, 52}};
	// Two more kinds: culled, and visible with an ellipse that misses the target
	constexpr uint32_t   kCulled = kinds.size(), kOffTarget = kinds.size() + 1;
	constexpr std::array noneSmall{kCulled, kOffTarget, 6u, 7u};
	const glm::vec4      color(1.0f, 1.0f, 1.0f, 0.5f);

	MixedScene mixed;
	for (uint32_t i = 0; i < 3 * 256 + 100; ++i)
	{
		const uint32_t group = i / 256;
		const uint32_t kind  = group == 0 ? 3u : group == 2 ? noneSmall[i % noneSmall.size()] :
		                                                      i % (kOffTarget + 1);
		const bool     strip = kind < kinds.size() && kinds[kind].strip;
		// Columns and rows that keep the ellipses on the target.
		const uint32_t column = strip ? 9 + i % 22 : 4 + i % 32, row = 4 + i * 7 % 56;
		const float    depth = 3.0f + 0.001f * i;
		if (kind == kCulled)
		{
			mixed.scene.Add(Round(frame, {640.0f, 512.0f}, -2.0f, 4.0f, color));
		}
		else if (kind == kOffTarget)
		{
			mixed.scene.Add(Boxed(frame, {-80.0f, kTileHeight * row + 8.0f}, depth, 8.0f, color));
		}
		else if (strip)
		{
			const BoxKind &box = kinds[kind];
			mixed.scene.Add(BoxedStrip(frame, {kTileWidth * column + box.offsetX, box.offsetY}, depth, box.rx, box.ry, color));
		}
		else
		{
			const BoxKind &box = kinds[kind];
			mixed.scene.Add(BoxedStrip(frame, {kTileWidth * column + box.offsetX, kTileHeight * row + box.offsetY}, depth, box.rx, box.ry, color));
		}

		const std::optional<Expected> projected = Project(mixed.scene, frame, i, 0);
		std::set<uint32_t>            tiles;
		bool                          clear = true;        // Of the tiles' edges, so that the shader finds the same tiles
		if (projected)
		{
			tiles = TouchedTiles(*projected, extent);
			clear = TouchedTiles(*projected, extent, -0.5) == TouchedTiles(*projected, extent, 0.5);
		}
		if (!clear || projected.has_value() == (kind == kCulled) || tiles.size() != (kind < kinds.size() ? kinds[kind].tiles : 0u))
		{
			std::cerr << "splat " << i << " of kind " << kind << " touches " << tiles.size() << " tiles" << std::endl;
			return std::nullopt;
		}
		for (uint32_t tile : tiles)
		{
			mixed.instances.emplace(i, tile);
		}
	}
	return mixed;
}

// The first `count` instances are expected ones, each once with a valid packed key, and nothing past them is written.
bool HoldsInstances([[maybe_unused]] const Preprocessed &output, [[maybe_unused]] const Instances &expected,
                    [[maybe_unused]] const Scene &scene, [[maybe_unused]] const SplatFrame &frame, [[maybe_unused]] uint32_t count)
{
#ifdef MSPLAT_ROJO_NULL
	// The null backend writes nothing to check.
	return true;
#else
	if (count > output.pairs.size())
	{
		std::cerr << count << " instances cannot be in buffers that hold " << output.pairs.size() << std::endl;
		return false;
	}
	Instances seen;
	for (uint32_t i = 0; i < output.pairs.size(); ++i)
	{
		const glm::uvec2 pair = output.pairs[i];
		const std::pair  instance{SplatIndex(pair.y), pair.x >> output.depthBits};
		const bool       right = i < count ?
		                             SubTileMask(pair.y) != 0 && expected.contains(instance) && seen.insert(instance).second &&
		                                 MatchesPackedDepthKey(pair.x, output.depthBits, SplatDepth(scene, frame, instance.first)) :
		                             pair == glm::uvec2(kUntouched);
		if (!right)
		{
			std::cerr << "instance " << i << " of " << count << " is splat " << instance.first << " in tile " << instance.second
			          << ", subMask " << SubTileMask(pair.y) << ", with packed key " << pair.x << std::endl;
			return false;
		}
	}
	return true;
#endif
}

SplatSettings Technique(SplatTechnique technique)
{
	return {.technique = technique};
}

// The largest difference of any channel of any pixel.
int Difference(const Image &a, const Image &b)
{
	int difference = a.size() == b.size() ? 0 : 255;
	for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
	{
		difference = std::max(difference, std::abs(int(a[i]) - int(b[i])));
	}
	return difference;
}

}        // namespace

// Position, conic, radius, colour and the tiles of every splat, against the reference in double.
ROJO_TEST(ComputePreprocessMatchesTheReference)
{
	const Extent2D extent{150, 90};        // Not a multiple of the tile
	struct Case
	{
		float    up;
		uint32_t shDegree;
		float    splatScale = 1.0f;
		uint32_t filter     = 1;
	};
	const std::array cases{Case{1.0f, 0}, Case{1.0f, 3}, Case{-1.0f, 0}, Case{-1.0f, 3}, Case{1.0f, 1}, Case{-1.0f, 2},
	                       Case{1.0f, 0, 1.7f}, Case{1.0f, 0, 1.0f, 0}};
	for (const auto &[up, shDegree, splatScale, filter] : cases)
	{
		SplatFrame frame        = MakeFrame(extent, up, ViewMatrix(), 40.0f);
		frame.splatScale        = splatScale;
		frame.enableSplatFilter = filter;
		const Scene    scene    = RandomScene(frame, 600, 11);
		const uint32_t held     = scene.Count() * 64;

		const std::optional<Preprocessed> output = RunPreprocess(scene, frame, shDegree, extent, held, held);
		ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
		uint32_t                                          culled = 0, limited = 0, capped = 0;
		std::map<std::pair<uint32_t, uint32_t>, uint32_t> listed;
		ROJO_ASSERT(output->counter <= held);
		for (uint32_t i = 0; i < output->counter; ++i)
		{
			const glm::uvec2 pair    = output->pairs[i];
			const uint32_t   splat   = SplatIndex(pair.y);
			const uint32_t   subMask = SubTileMask(pair.y);
			const uint32_t   tile    = pair.x >> output->depthBits;
			ROJO_ASSERT(splat < scene.Count());
			ROJO_ASSERT(subMask != 0 && subMask <= 0xFu);
			ROJO_ASSERT(listed.emplace(std::pair{splat, tile}, subMask).second);
			ROJO_ASSERT(MatchesPackedDepthKey(pair.x, output->depthBits, SplatDepth(scene, frame, splat)));
		}
		ROJO_ASSERT(output->pairs[output->counter] == glm::uvec2(kUntouched));

		size_t required = 0;
		for (uint32_t splat = 0; splat < scene.Count(); ++splat)
		{
			const Gaussian2D             &actual   = output->gaussians[splat];
			const std::optional<Expected> expected = Project(scene, frame, splat, shDegree);
			const auto                    first    = listed.lower_bound({splat, 0});
			const auto                    last     = listed.lower_bound({splat + 1, 0});
			if (!expected)
			{
				++culled;
				ROJO_ASSERT(IsUntouched(actual));
				ROJO_ASSERT(first == last);
				continue;
			}
			// An ellipse edge this close to a sub-tile's edge may fall either way
			const std::map<uint32_t, uint32_t> innerMasks = TouchedSubTileMasks(*expected, extent, -0.05);
			const std::map<uint32_t, uint32_t> outerMasks = TouchedSubTileMasks(*expected, extent, 0.05);
			std::map<uint32_t, uint32_t>       actualMasks;
			for (auto it = first; it != last; ++it)
			{
				actualMasks.emplace(it->first.second, it->second);
			}
			for (const auto &[tile, reqMask] : innerMasks)
			{
				const auto found = actualMasks.find(tile);
				ROJO_ASSERT(found != actualMasks.end());
				ROJO_ASSERT((found->second & reqMask) == reqMask);
			}
			for (const auto &[tile, gotMask] : actualMasks)
			{
				const auto found = outerMasks.find(tile);
				ROJO_ASSERT(found != outerMasks.end());
				ROJO_ASSERT((gotMask & ~found->second) == 0);
			}
			if (actualMasks.empty())
			{
				ROJO_ASSERT(IsUntouched(actual));
				continue;
			}
			const glm::dvec3 conic   = Conic(actual);
			const double     opacity = Opacity(actual);
			const glm::dvec4 color   = Color(actual);
			const double     scale   = std::abs(expected->conic.x) + std::abs(expected->conic.z);
			bool             same    = std::abs(actual.screenPos[0] - expected->screen.x) < 0.02 && std::abs(actual.screenPos[1] - expected->screen.y) < 0.02 &&
			                           std::abs(opacity - expected->opacity) < std::max(2e-3, 3e-3 * expected->opacity) && color.a == -1.0;
			for (int k = 0; k < 3; ++k)
			{
				same = same && std::abs(conic[k] - expected->conic[k]) < std::max(5e-3 * scale, 1e-3) &&
				       std::abs(color[k] - expected->color[k]) < std::max(2e-3, 2e-3 * expected->color[k]);
			}
			if (!same)
			{
				std::cerr << "splat " << splat << ": expected at " << expected->screen.x << ", " << expected->screen.y << " conic " << expected->conic.x << " " << expected->conic.y << " " << expected->conic.z
				          << "; got at " << actual.screenPos[0] << ", " << actual.screenPos[1] << " conic " << conic.x << " " << conic.y << " " << conic.z << std::endl;
				return false;
			}
			required += innerMasks.size();
			capped += expected->radii.x == frame.maxSplatRadius || expected->radii.y == frame.maxSplatRadius;
			const double x = (expected->screen.x / extent.width) * 2.0 - 1.0;
			limited += std::abs(x) > 1.3;
		}
		// The scene reaches every case
		ROJO_ASSERT(culled > 50 && limited > 0 && capped > 3 && required > 200);
#endif
	}
	return true;
}

ROJO_TEST(ComputeTileRangesMarkEmptyAndSingleTiles)
{
	const Extent2D   extent{100, 60};        // 4 by 4 super-tiles (32x16)
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};

	Scene one;
	one.Add(Round(frame, {40.0f, 20.0f}, 4.0f, 1.0f, {1.0f, 0.5f, 0.25f, 0.9f}));
	Scene corners;
	corners.Add(Round(frame, {4.0f, 4.0f}, 4.0f, 1.0f, {1.0f, 0.0f, 0.0f, 0.9f}));
	corners.Add(Round(frame, {99.0f, 59.0f}, 4.0f, 0.5f, {0.0f, 1.0f, 0.0f, 0.9f}));

	const auto single = Draw(one, std::array{view});
	const auto ends   = Draw(corners, std::array{view});
	ROJO_ASSERT(single.has_value() && ends.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(single->front(), one, view));
	ROJO_ASSERT(ListsTheSplatsOfEachTile(ends->front(), corners, view));
#ifndef MSPLAT_ROJO_NULL
	for (uint32_t tile = 0; tile < 16; ++tile)
	{
		ROJO_ASSERT((single->front().ranges[tile] == (tile == 5 ? glm::ivec2(0, 1) : glm::ivec2(-1, -1))));
		ROJO_ASSERT((ends->front().ranges[tile] == (tile == 0 ? glm::ivec2(0, 1) : tile == 15 ? glm::ivec2(1, 2) :
		                                                                                        glm::ivec2(-1, -1))));
	}
#endif
	return true;
}

// One splat over the whole target, among others that are not, over more than one group of instances.
ROJO_TEST(ComputeTileRangesCoverASplatOverAllTiles)
{
	const Extent2D   extent{480, 320};        // 15 by 20 = 300 super-tiles
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;
	scene.Add(Round(frame, {240.0f, 160.0f}, 5.0f, 140.0f, {0.2f, 0.4f, 0.8f, 0.5f}));
	std::mt19937 random(3);
	for (uint32_t i = 0; i < 200; ++i)
	{
		const auto uniform = [&](float high) { return std::uniform_real_distribution<float>(0.0f, high)(random); };
		scene.Add(Round(frame, {uniform(480), uniform(320)}, 3.0f + uniform(1.0f), 4.0f, {uniform(1), uniform(1), uniform(1), 0.6f}));
	}

	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(drawn->front().counter > 512);
	for (const glm::ivec2 &range : drawn->front().ranges)
	{
		ROJO_ASSERT(range.x >= 0);
	}
#endif
	return true;
}

ROJO_TEST(ComputeDrawsNothingWithoutVisibleSplats)
{
	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	Scene            behind;
	behind.Add(Round(frame, {50.0f, 30.0f}, -2.0f, 4.0f, {1.0f, 1.0f, 1.0f, 0.9f}));

	for (const Scene &scene : {behind, Scene{}})
	{
		const auto drawn = Draw(scene, std::array{View{frame, extent}});
		ROJO_ASSERT(drawn.has_value());
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(uint32_t(0), drawn->front().counter);
		for (const glm::ivec2 &range : drawn->front().ranges)
		{
			ROJO_ASSERT((range == glm::ivec2(-1, -1)));
		}
		ROJO_ASSERT(IsBlack(drawn->front().image));
#endif
	}
	return true;
}

// The second frame sees less than the first, on the same buffers.
ROJO_TEST(ComputeTileRangesDoNotSurviveTheFrame)
{
	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	// The camera turned so far that only the last splat stays
	const SplatFrame turned = MakeFrame(extent, 1.0f, glm::rotate(glm::mat4(1.0f), glm::radians(95.0f), glm::vec3(0.0f, 1.0f, 0.0f)) * ViewMatrix());
	Scene            scene;
	for (uint32_t i = 0; i < 12; ++i)
	{
		scene.Add(Round(frame, {10.0f + 7.0f * i, 10.0f + 3.5f * i}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f}));
	}
	scene.Add(Round(turned, {50.0f, 30.0f}, 4.0f, 3.0f, {1.0f, 0.0f, 0.0f, 0.9f}));

	const std::array views{View{frame, extent}, View{turned, extent}, View{frame, extent}};
	const auto       together = Draw(scene, views);
	const auto       alone    = Draw(scene, std::array{views[1]});
	ROJO_ASSERT(together.has_value() && alone.has_value());
	for (size_t i = 0; i < views.size(); ++i)
	{
		ROJO_ASSERT(ListsTheSplatsOfEachTile((*together)[i], scene, views[i]));
	}
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT((*together)[1].counter * 2 < (*together)[0].counter);
	ROJO_ASSERT((*together)[1].image == alone->front().image);
	ROJO_ASSERT((*together)[0].image == (*together)[2].image);
#endif
	return true;
}

// More splats in one tile than a group loads at once, with some at equal depths. The faint ones barely count;
// those around the batch boundaries do, so that one too many or too few shows.
ROJO_TEST(ComputeBlendsATileNearestFirstAcrossBatches)
{
	const Extent2D   extent{64, 64};
	const SplatFrame frame = MakeFrame(extent);
	const glm::vec2  centre(24.5f, 24.5f);        // Of a pixel in tile (1, 1)
	constexpr int    kSplats = 600;

	std::vector<int> ranks(kSplats);
	for (int i = 0; i < kSplats; ++i)
	{
		ranks[i] = i;
	}
	std::shuffle(ranks.begin(), ranks.end(), std::mt19937(5));
	Scene scene;
	for (int rank : ranks)
	{
		glm::vec4 color(0.5f, 0.5f, 0.5f, 0.0045f);
		if (rank == 255 || rank == 511)
		{
			color = {1.0f, 0.0f, 0.0f, 0.5f};
		}
		else if (rank == 256 || rank == 512)
		{
			color = {0.0f, 1.0f, 0.0f, 0.5f};
		}
		else if (rank == 257)
		{
			color = {0.0f, 0.0f, 1.0f, 0.5f};
		}
		else if (rank >= 100 && rank < 140)
		{
			color = {float(rank % 3 == 0), float(rank % 3 == 1), float(rank % 3 == 2), 0.01f};
		}
		// Ranks 100 to 139 share one depth
		const float depth = 3.0f + 0.002f * float(rank >= 100 && rank < 140 ? 100 : rank);
		scene.Add(Round(frame, centre, depth, 1.5f, color));
	}

	const View view{frame, extent};
	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	const auto lists = TileLists(drawn->front(), scene, frame);
	ROJO_ASSERT(lists.has_value());
	const std::vector<uint32_t> &list = (*lists)[1 * 2 + 0];
	ROJO_ASSERT_EQ(size_t(kSplats), list.size());

	// The blend of the tile shader at the centre pixel, over the list as checked above
	glm::dvec3 accumulated(0.0);
	double     transmittance = 1.0;
	for (uint32_t splat : list)
	{
		if (transmittance < 1.0 / 255.0)
		{
			break;
		}
		const Gaussian2D &g = drawn->front().gaussians[splat];
		const double      x = 24.5 - g.screenPos[0], y = 24.5 - g.screenPos[1];
		const glm::dvec3  conic = Conic(g);
		const double      power = -0.5 * (conic.x * x * x + 2.0 * conic.y * x * y + conic.z * y * y);
		const double      alpha = std::min(0.99, Opacity(g) * std::exp(power));
		if (alpha < 1.0 / 255.0)
		{
			continue;
		}
		const glm::dvec4 color = Color(g);
		accumulated += transmittance * alpha * glm::dvec3(color.r, color.g, color.b);
		transmittance *= 1.0 - alpha;
	}
	for (int channel = 0; channel < 3; ++channel)
	{
		const int actual = drawn->front().image[(24 * extent.width + 24) * 4 + channel];
		if (std::abs(actual - accumulated[channel] * 255.0) > 1.5)
		{
			std::cerr << "channel " << channel << ": expected " << accumulated[channel] * 255.0 << " but got " << actual << std::endl;
			return false;
		}
	}
#endif
	return true;
}

// Elongated, turned splats at a size that is not a multiple of the tile. The two paths differ in that:
// - the quad ends at sqrt(8) standard deviations, while a tile goes on to an alpha of 1/255, so beyond that
//   ellipse compute raster adds up to opacity * exp(power) <= opacity * exp(-4);
// - the tile shader keeps a factor of the conic, the opacity and the colour in 16 bits, a relative error e of up to
//   2^-10 in each, as D3D12 rounds towards zero. With `size` the sum of the absolute terms of the form, that moves the
//   power by at most e sqrt(form size) + e^2 size / 2;
// - the hardware path rounds to 8 bits after each splat and compute raster once, which for three splats is
//   up to 2 levels.
ROJO_TEST(ComputeImageMatchesTheHardwarePath)
{
	const Extent2D extent{100, 60};
	TestDevice     test(2);
	ROJO_ASSERT(test.valid);
	for (float up : {1.0f, -1.0f})
	{
		const SplatFrame frame = MakeFrame(extent, up);
		Scene            scene;
		scene.Add(Stroke(frame, {33.3f, 27.1f}, 4.0f, 9.0f, 1.2f, 0.6f, {1.0f, 0.9f, 0.2f, 0.95f}));
		scene.Add(Stroke(frame, {70.6f, 33.8f}, 3.5f, 8.0f, 1.5f, -1.1f, {0.2f, 0.8f, 1.0f, 0.9f}));
		scene.Add(Stroke(frame, {48.2f, 41.4f}, 4.5f, 6.0f, 3.0f, 0.3f, {0.9f, 0.3f, 0.7f, 0.6f}));

		SplatRenderer            renderer = SplatRenderer::Create(test.device, scene.Count(), Format::RGBA8Unorm).value();
		Inputs                   inputs(test.device, scene, 0);
		const std::array         frames{RendererFrame{frame, extent, Technique(SplatTechnique::Hardware)},
		                                RendererFrame{frame, extent, Technique(SplatTechnique::ComputeRaster)}};
		const std::vector<Image> images = RunFrames(test.device, renderer, inputs.Get(), frames);
		renderer.Destroy(test.device);
#ifndef MSPLAT_ROJO_NULL
		uint32_t lit          = 0;
		double   largestBound = 0.0;
		for (uint32_t row = 0; row < extent.height; ++row)
		{
			for (uint32_t column = 0; column < extent.width; ++column)
			{
				double bound = 0.0;
				for (uint32_t splat = 0; splat < scene.Count(); ++splat)
				{
					const Expected   expected = Project(scene, frame, splat, 0).value();
					const glm::dvec2 d        = glm::dvec2(column + 0.5, row + 0.5) - expected.screen;
					const double     form     = expected.conic.x * d.x * d.x + 2.0 * expected.conic.y * d.x * d.y + expected.conic.z * d.y * d.y;
					const double     size     = std::abs(expected.conic.x * d.x * d.x) + 2.0 * std::abs(expected.conic.y * d.x * d.y) + std::abs(expected.conic.z * d.y * d.y);
					const double     alpha    = expected.opacity * std::exp(-0.5 * form);
					const double     half     = 1.0 / 1024.0;
					const double     moved    = half * std::sqrt(form * size) + 0.5 * half * half * size;
					// 8 standard deviations squared is the rim; a pixel near it may go either way
					bound += form > 7.9 ? std::min(alpha, expected.opacity * std::exp(-3.95)) :
					                      alpha * ((1.0 + half) * (1.0 + half) * std::exp(moved) - 1.0);
				}
				const double levels = bound * 255.0 + 2.0;
				largestBound        = std::max(largestBound, levels);
				const size_t at     = (size_t(row) * extent.width + column) * 4;
				lit += images[0][at] + images[0][at + 1] + images[0][at + 2] > 60;
				for (int channel = 0; channel < 4; ++channel)
				{
					if (std::abs(int(images[0][at + channel]) - int(images[1][at + channel])) > levels)
					{
						std::cerr << "projection sign " << up << ", pixel (" << column << ", " << row << ") channel " << channel << ": hardware " << int(images[0][at + channel])
						          << ", compute " << int(images[1][at + channel]) << ", bound " << levels << std::endl;
						return false;
					}
				}
			}
		}
		ROJO_ASSERT(lit > 300);
		ROJO_ASSERT(largestBound < 16.0);
#endif
	}
	return true;
}

// Without room for every instance, those that are there are whole, and nothing is written past the room.
ROJO_TEST(ComputePreprocessStaysWithinItsRoom)
{
	const Extent2D   extent{150, 90};
	const SplatFrame frame = MakeFrame(extent);
	const Scene      scene = RandomScene(frame, 200, 23);

	const auto whole = RunPreprocess(scene, frame, 0, extent, scene.Count() * 64, scene.Count() * 64);
	ROJO_ASSERT(whole.has_value());
	const uint32_t room = 100, held = 4000;
	const auto     part = RunPreprocess(scene, frame, 0, extent, room, held);
	ROJO_ASSERT(part.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(whole->counter > 2 * room && whole->counter < held);
	ROJO_ASSERT_EQ(whole->counter, part->counter);
	std::set<std::pair<uint32_t, uint32_t>> all;
	for (uint32_t i = 0; i < whole->counter; ++i)
	{
		all.emplace(SplatIndex(whole->pairs[i].y), whole->pairs[i].x >> whole->depthBits);
	}
	std::set<std::pair<uint32_t, uint32_t>> some;
	for (uint32_t i = 0; i < held; ++i)
	{
		if (i < room)
		{
			const std::pair entry{SplatIndex(part->pairs[i].y), part->pairs[i].x >> part->depthBits};
			ROJO_ASSERT(SubTileMask(part->pairs[i].y) != 0);
			ROJO_ASSERT(all.contains(entry));
			ROJO_ASSERT(some.insert(entry).second);
		}
		else
		{
			ROJO_ASSERT(part->pairs[i] == glm::uvec2(kUntouched));
		}
	}
#endif
	return true;
}

// Splats of up to 16 super-tiles share their thread group's reservation, larger ones reserve for themselves. Two splats
// on the same instances would leave some of the expected ones out.
ROJO_TEST(ComputePreprocessListsSmallAndLargeSplatsOfAGroup)
{
	const Extent2D   extent{1280, 1024};
	const SplatFrame frame = MakeFrame(extent);
	const auto       mixed = MixedSizes(frame, extent);
	ROJO_ASSERT(mixed.has_value());
	const uint32_t wanted = static_cast<uint32_t>(mixed->instances.size());

	const auto output = RunPreprocess(mixed->scene, frame, 0, extent, wanted + 100, wanted + 100);
	ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(wanted, output->counter);
#endif
	ROJO_ASSERT(HoldsInstances(*output, mixed->instances, mixed->scene, frame, wanted));
	return true;
}

// The same splats with room for fewer: all are counted, and the instances that are there are whole.
ROJO_TEST(ComputePreprocessCutsAGroupsReservationAtItsRoom)
{
	const Extent2D   extent{1280, 1024};
	const SplatFrame frame = MakeFrame(extent);
	const auto       mixed = MixedSizes(frame, extent);
	ROJO_ASSERT(mixed.has_value());
	const uint32_t wanted = static_cast<uint32_t>(mixed->instances.size());

	for (uint32_t room : {100u, wanted / 2})
	{
		const auto output = RunPreprocess(mixed->scene, frame, 0, extent, room, wanted + 100);
		ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(wanted, output->counter);
#endif
		ROJO_ASSERT(HoldsInstances(*output, mixed->instances, mixed->scene, frame, room));
	}

	// One group of splats of 16 super-tiles: the room ends inside one of them, in whatever order they take their places
	const Splat square = BoxedStrip(frame, {640.0f, 512.0f}, 3.0f, 54.0f, 27.0f, {1.0f, 1.0f, 1.0f, 0.5f});
	Scene       small;
	for (uint32_t i = 0; i < 256; ++i)
	{
		small.Add(square);
	}
	const std::optional<Expected> projected = Project(small, frame, 0, 0);
	ROJO_ASSERT(projected.has_value());
	const std::set<uint32_t> tiles = TouchedTiles(*projected, extent);
	ROJO_ASSERT_EQ(size_t(16), tiles.size());
	Instances instances;
	for (uint32_t i = 0; i < small.Count(); ++i)
	{
		for (uint32_t tile : tiles)
		{
			instances.emplace(i, tile);
		}
	}
	const auto output = RunPreprocess(small, frame, 0, extent, 100, 4096 + 100);
	ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(uint32_t(4096), output->counter);
#endif
	ROJO_ASSERT(HoldsInstances(*output, instances, small, frame, 100));
	return true;
}

// A frame that runs out draws what fits. The count of the first frame comes back for the fifth, which makes
// room for twice as many and draws all of them.
ROJO_TEST(ComputeMakesRoomAfterRunningOut)
{
	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;
	for (uint32_t i = 0; i < 8; ++i)
	{
		scene.Add(Round(frame, {20.0f + 8.0f * i, 20.0f + 3.0f * i}, 3.0f + 0.1f * i, 12.0f, {1.0f, 0.5f, 0.0f, 0.4f}));
	}

	const std::array views{view, view, view, view, view, view};
	const auto       ample = Draw(scene, std::array{view}, {.tilesPerSplat = 32});
	const auto       drawn = Draw(scene, views, {.tilesPerSplat = 1});
	const auto       limit = Draw(scene, views, {.tilesPerSplat = 1, .maxTileInstances = 12});
	ROJO_ASSERT(ample.has_value() && drawn.has_value() && limit.has_value());
#ifndef MSPLAT_ROJO_NULL
	const uint32_t wanted = ample->front().counter;
	ROJO_ASSERT(wanted > 24);
	for (size_t f = 0; f < views.size(); ++f)
	{
		const Drawn &grown = (*drawn)[f];
		ROJO_ASSERT_EQ(f < 4 ? scene.Count() : 2 * wanted, grown.capacity);
		ROJO_ASSERT_EQ(wanted, grown.counter);
		ROJO_ASSERT(TileLists(grown, scene, frame).has_value());
		ROJO_ASSERT(f < 4 ? grown.image != ample->front().image : grown.image == ample->front().image);
		// A limit below the need holds
		ROJO_ASSERT_EQ(f < 4 ? scene.Count() : 12u, (*limit)[f].capacity);
		ROJO_ASSERT(TileLists((*limit)[f], scene, frame).has_value());
	}
#endif
	return true;
}

// Frames that overlap on the GPU, with the target's size and the technique changing between them.
ROJO_TEST(ComputeRendererRunsOverlappingFramesThroughResize)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device          &device = test.device;
	const Extent2D   small{64, 64}, large{150, 90}, wide{96, 48};
	const SplatFrame smallFrame = MakeFrame(small);
	Scene            scene;
	std::mt19937     random(31);
	for (uint32_t i = 0; i < 300; ++i)
	{
		const auto uniform = [&](float low, float high) { return std::uniform_real_distribution<float>(low, high)(random); };
		scene.Add(Round(smallFrame, {uniform(0, 64), uniform(0, 64)}, 3.0f + 0.005f * i, uniform(1, 5), {uniform(0, 1), uniform(0, 1), uniform(0, 1), 0.7f}));
	}
	const glm::mat4     side    = glm::translate(glm::mat4(1.0f), glm::vec3(0.4f, -0.3f, 0.0f)) * ViewMatrix();
	const SplatSettings compute = Technique(SplatTechnique::ComputeRaster);
	const std::array    frames{RendererFrame{smallFrame, small, compute},
	                           RendererFrame{MakeFrame(small, 1.0f, side), small, compute},
	                           RendererFrame{MakeFrame(large), large, compute},
	                           RendererFrame{MakeFrame(wide), wide, Technique(SplatTechnique::Hardware)},
	                           RendererFrame{MakeFrame(wide, 1.0f, side), wide, compute},
	                           RendererFrame{smallFrame, small, Technique(SplatTechnique::TransmittanceCulling)},
	                           RendererFrame{smallFrame, small, compute},
	                           RendererFrame{smallFrame, small, compute}};
	Inputs              inputs(device, scene, 0);

	// Each on its own renderer, so that nothing is left over from another
	std::vector<Image> alone;
	for (const RendererFrame &frame : frames)
	{
		SplatRenderer renderer = SplatRenderer::Create(device, scene.Count(), Format::RGBA8Unorm).value();
		alone.push_back(RunFrames(device, renderer, inputs.Get(), std::span(&frame, 1)).front());
		renderer.Destroy(device);
	}
	SplatRenderer            renderer   = SplatRenderer::Create(device, scene.Count(), Format::RGBA8Unorm).value();
	const std::vector<Image> overlapped = RunFrames(device, renderer, inputs.Get(), frames);
	renderer.Destroy(device);
#ifndef MSPLAT_ROJO_NULL
	// A left-over frame must not pass for the next one
	ROJO_ASSERT(alone[0] != alone[1]);
	for (size_t f = 0; f < frames.size(); ++f)
	{
		if (overlapped[f] != alone[f])
		{
			std::cerr << "frame " << f << " differs from an isolated run's by up to " << Difference(overlapped[f], alone[f]) << std::endl;
			return false;
		}
	}
#endif
	return true;
}

// The hardware path pays nothing for compute raster, and compute raster does not run the hardware path's
// precompute and sort.
ROJO_TEST(ComputeRendererRunsOnlyItsOwnPasses)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device          &device = test.device;
	const Extent2D   extent{64, 64};
	const SplatFrame frame = MakeFrame(extent);
	Scene            scene;
	scene.Add(Round(frame, {20.0f, 20.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f}));
	scene.Add(Round(frame, {40.0f, 40.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f}));
	const SplatFrame away = MakeFrame(extent, 1.0f, glm::rotate(glm::mat4(1.0f), glm::radians(180.0f), glm::vec3(0.0f, 1.0f, 0.0f)) * ViewMatrix());

	SplatRenderer renderer = SplatRenderer::Create(device, scene.Count(), Format::RGBA8Unorm).value();
	Inputs        inputs(device, scene, 0);
	RunFrames(device, renderer, inputs.Get(), std::array{RendererFrame{frame, extent, {}}});
	ROJO_ASSERT_EQ(uint32_t(0), renderer.Compute().Capacity());
	RunFrames(device, renderer, inputs.Get(), std::array{RendererFrame{away, extent, Technique(SplatTechnique::ComputeRaster)}});
	ROJO_ASSERT_EQ(scene.Count() * ComputeRasterSettings{}.tilesPerSplat, renderer.Compute().Capacity());

	// The hardware path's count of visible splats is still that of its own frame
	const Buffer back  = device.createBuffer({.size = sizeof(uint32_t), .memory = Memory::Readback, .label = "count"}).value();
	const Fence  fence = device.createFence(0, "count").value();
	device.beginFrame();
	CommandList list = device.acquireCommandList(QueueType::Graphics, "count");
	list.barrier(std::array{kComputeToCopy});
	list.copyBuffer(renderer.VisibleCount(), 0, back, 0, sizeof(uint32_t));
	SubmitAndWait(device, list, fence);
#ifndef MSPLAT_ROJO_NULL
	uint32_t count = 0;
	std::memcpy(&count, device.cpuPointer(back), sizeof(count));
	ROJO_ASSERT_EQ(uint32_t(2), count);
#endif
	device.destroy(fence);
	device.destroy(back);
	renderer.Destroy(device);
	return true;
}

// Textures that cannot be made are reported before the frame starts. Nothing is left half made: the next
// size that can be made draws as before. With one view slot free, the second of the two views fails.
ROJO_TEST(ComputeRendererReportsAFailedResizeBetweenFrames)
{
	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	Device          &device = test.device;
	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	Scene            scene;
	scene.Add(Round(frame, {20.0f, 20.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f}));
	const RendererFrame drawn{frame, extent, Technique(SplatTechnique::ComputeRaster)};

	for (uint32_t freeSlots : {0u, 1u})
	{
		SplatRenderer renderer = SplatRenderer::Create(device, scene.Count(), Format::RGBA8Unorm).value();
		Inputs        inputs(device, scene, 0);
		const Image   before = RunFrames(device, renderer, inputs.Get(), std::span(&drawn, 1)).front();

		const IndexRange              spare = device.reserveViews(1).value();
		const std::vector<IndexRange> taken = TakeViews(device);
		if (freeSlots == 1)
		{
			GiveBackViews(device, std::span(&spare, 1));
		}
		const Result<void> resized = renderer.Resize(device, {64, 64}, drawn.settings);
		ROJO_ASSERT(!resized.has_value());
		GiveBackViews(device, taken);
		if (freeSlots == 0)
		{
			GiveBackViews(device, std::span(&spare, 1));
		}

		const Image after = RunFrames(device, renderer, inputs.Get(), std::span(&drawn, 1)).front();
		ROJO_ASSERT(before == after);
		renderer.Destroy(device);
	}
	return true;
}

// More instances than the counter holds: 135,168 splats that each touch the 16,384 (32x16) super-tiles of the
// target. After them come splats of one tile, in groups of their own, which must write nothing when they are
// refused. That they are relies on the GPU starting the groups of a dispatch roughly in order, which no API
// promises: the limit is reached after about half of the covers.
ROJO_TEST(ComputeInstanceCounterDoesNotWrap)
{
	const Extent2D   extent{4096, 2048};
	const SplatFrame frame  = MakeFrame(extent, 1.0f, ViewMatrix(), 8192.0f);
	const Splat      cover  = Round(frame, {2048.0f, 1024.0f}, 4.0f, 2000.0f, {1.0f, 1.0f, 1.0f, 0.5f});
	const Splat      dot    = Round(frame, {2064.0f, 1032.0f}, 4.0f, 1.0f, {1.0f, 1.0f, 1.0f, 0.5f});
	const uint32_t   covers = 135'168;        // Whole thread groups
	Scene            scene;
	for (uint32_t i = 0; i < covers; ++i)
	{
		scene.Add(cover);
	}
	for (uint32_t i = 0; i < 1024; ++i)
	{
		scene.Add(dot);
	}
	const uint32_t room   = 1000;
	const auto     output = RunPreprocess(scene, frame, 0, extent, room, room + 10);
	ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
	// At the limit, and past it only by what was under way
	ROJO_ASSERT(output->counter >= ComputeRaster::kMaxTileInstances);
	ROJO_ASSERT(output->counter < 3 * ComputeRaster::kMaxTileInstances);
	for (uint32_t i = 0; i < room; ++i)
	{
		ROJO_ASSERT(SplatIndex(output->pairs[i].y) < covers && SubTileMask(output->pairs[i].y) != 0 &&
		            (output->pairs[i].x >> output->depthBits) < 128 * 128);
	}
	ROJO_ASSERT(output->pairs[room] == glm::uvec2(kUntouched));
#endif
	return true;
}

// The shader takes the instances of a splat 4,096 at a time. This one touches the 16,384 (32x16) super-tiles of the target.
ROJO_TEST(ComputePreprocessListsEveryTileOfAHugeSplat)
{
	const Extent2D   extent{4096, 2048};
	const uint32_t   tiles = 128 * 128;
	const SplatFrame frame = MakeFrame(extent, 1.0f, ViewMatrix(), 8192.0f);
	Scene            scene;
	scene.Add(Round(frame, {2048.0f, 1024.0f}, 4.0f, 2000.0f, {1.0f, 1.0f, 1.0f, 0.5f}));
	const auto output = RunPreprocess(scene, frame, 0, extent, tiles, tiles + 10);
	ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(tiles, output->counter);
	std::set<uint32_t> listed;
	for (uint32_t i = 0; i < tiles; ++i)
	{
		const uint32_t tile = output->pairs[i].x >> output->depthBits;
		ROJO_ASSERT_EQ(uint32_t(0), SplatIndex(output->pairs[i].y));
		ROJO_ASSERT_EQ(uint32_t(0xFu), SubTileMask(output->pairs[i].y));
		ROJO_ASSERT(tile < tiles && listed.insert(tile).second);
	}
#endif
	return true;
}

ROJO_TEST(ComputeTileInstancesStayBelowTheLimit)
{
	Limits large{};
	large.maxDispatchGroups = UINT32_MAX;
	large.maxAddrOffset     = uint64_t(1) << 40;
	large.maxBufferSize     = uint64_t(1) << 40;
	ROJO_ASSERT_EQ(ComputeRaster::kMaxTileInstances, ComputeRaster::MaxTileInstances(large));
	large.maxDispatchGroups = 65'535;
	ROJO_ASSERT_EQ(uint32_t(65'535 * 256), ComputeRaster::MaxTileInstances(large));
	return true;
}

ROJO_TEST(ComputeRefusesMoreSplatsThanTheDeviceTakes)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	Device        &device = test.device;
	const uint32_t limit  = ComputeRaster::MaxSplats(device);

	Result<ComputeRaster> most = ComputeRaster::Create(device, Format::RGBA8Unorm, limit);
	ROJO_ASSERT(most.has_value());
	most->Destroy(device);
	if (limit < UINT32_MAX)
	{
		Result<ComputeRaster> more = ComputeRaster::Create(device, Format::RGBA8Unorm, limit + 1);
		ROJO_ASSERT(!more.has_value());
		ROJO_ASSERT(more.error().category == ErrorCategory::Unsupported);
	}
	return true;
}

// Splats that no pixel can be worked out for, around one that is drawn.
ROJO_TEST(ComputePreprocessCullsWhatIsNotFinite)
{
	const Extent2D   extent{150, 90};
	const SplatFrame frame = MakeFrame(extent);
	const Splat      good  = Round(frame, {40.0f, 40.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f});
	const float      nan   = std::numeric_limits<float>::quiet_NaN();

	std::vector<Splat> bad(6, good);
	bad[0].position.x = nan;
	bad[1].scale      = glm::vec3(nan);
	bad[2].rotation   = glm::quat(nan, 0.0f, 0.0f, 0.0f);
	bad[3].color.a    = nan;
	// Log-scales of 43: finite, but not on screen
	bad[4].scale = glm::vec3(std::exp(43.0f));
	// Finite on screen too, but not the determinant. At the centre of the target, where its off-diagonal term is zero.
	bad[5]       = Round(frame, {75.0f, 45.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f});
	bad[5].scale = glm::vec3(1e10f);

	Scene scene;
	scene.Add(good);
	for (const Splat &splat : bad)
	{
		scene.Add(splat);
	}
	const uint32_t held   = 1000;
	const auto     output = RunPreprocess(scene, frame, 0, extent, held, held);
	ROJO_ASSERT(output.has_value());
#ifndef MSPLAT_ROJO_NULL
	bool culled = true;
	for (uint32_t splat = 1; splat < scene.Count(); ++splat)
	{
		if (!IsUntouched(output->gaussians[splat]))
		{
			std::cerr << "splat " << splat << " is not culled" << std::endl;
			culled = false;
		}
	}
	ROJO_ASSERT(culled);
	ROJO_ASSERT_EQ(TouchedTiles(Project(scene, frame, 0, 0).value(), extent).size(), size_t(output->counter));
#endif
	return true;
}

ROJO_TEST(ComputePreprocessTightEllipseCullsEmptyTiles)
{
	const Extent2D   extent{640, 480};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};

	// Thin 45-degree diagonal stroke: an isotropic square box would cover ~16x32 = 512 (16x8) tiles, while exact
	// ellipse-vs-tile culling emits far fewer tiles without losing any covered pixel.
	Scene diagonal;
	diagonal.Add(Stroke(frame, {320.0f, 240.0f}, 4.0f, 45.0f, 2.5f, 0.785398f, {0.9f, 0.5f, 0.2f, 0.9f}));
	const auto drawnDiag = Draw(diagonal, std::array{view}, {.tilesPerSplat = 512});
	ROJO_ASSERT(drawnDiag.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawnDiag->front(), diagonal, view));
	ROJO_ASSERT(MatchesTheBlend(drawnDiag->front(), diagonal, view));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(drawnDiag->front().counter < 45);
#endif

	// Low-opacity splat shrinks its cutoff t = 2*ln(opacity*255) < 8.0 and emits fewer super-tiles than an opaque one.
	Scene opaque, faint;
	opaque.Add(Round(frame, {320.0f, 240.0f}, 4.0f, 28.0f, {0.8f, 0.6f, 0.4f, 0.9f}));
	faint.Add(Round(frame, {320.0f, 240.0f}, 4.0f, 28.0f, {0.8f, 0.6f, 0.4f, 0.01f}));
	const auto drawnOpaque = Draw(opaque, std::array{view}, {.tilesPerSplat = 256});
	const auto drawnFaint  = Draw(faint, std::array{view}, {.tilesPerSplat = 256});
	ROJO_ASSERT(drawnOpaque.has_value() && drawnFaint.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawnFaint->front(), faint, view));
	ROJO_ASSERT(MatchesTheBlend(drawnFaint->front(), faint, view));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(drawnFaint->front().counter * 2 < drawnOpaque->front().counter);
#endif
	return true;
}

ROJO_TEST(ComputePackedKeyBitBudget)
{
	ROJO_ASSERT_EQ(uint32_t(1), ComputeRaster::TileBits(1));
	ROJO_ASSERT_EQ(uint32_t(31), ComputeRaster::DepthBits(1));
	ROJO_ASSERT_EQ(uint32_t(11), ComputeRaster::TileBits(1'800));
	ROJO_ASSERT_EQ(uint32_t(21), ComputeRaster::DepthBits(1'800));
	ROJO_ASSERT_EQ(uint32_t(12), ComputeRaster::TileBits(3'600));
	ROJO_ASSERT_EQ(uint32_t(20), ComputeRaster::DepthBits(3'600));
	ROJO_ASSERT_EQ(uint32_t(13), ComputeRaster::TileBits(7'200));
	ROJO_ASSERT_EQ(uint32_t(19), ComputeRaster::DepthBits(7'200));
	ROJO_ASSERT_EQ(uint32_t(16), ComputeRaster::TileBits(65'536));
	ROJO_ASSERT_EQ(uint32_t(16), ComputeRaster::DepthBits(65'536));
	ROJO_ASSERT_EQ(uint32_t(17), ComputeRaster::TileBits(65'537));
	ROJO_ASSERT_EQ(uint32_t(15), ComputeRaster::DepthBits(65'537));
	return true;
}

// 65,792 (32x16) super-tiles, whose last has the same low 16 bits as tile 255. By depth, its splat is between two
// of tile 255, so a sort of 16 bits would split that tile's instances.
ROJO_TEST(ComputeSortsMoreTilesThanSixteenBitsHold)
{
	const Extent2D   extent{8192, 4112};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;
	scene.Add(Round(frame, {8176.0f, 8.0f}, 3.0f, 1.0f, {0.0f, 1.0f, 0.0f, 0.9f}));
	scene.Add(Round(frame, {8176.0f, 4104.0f}, 4.0f, 1.0f, {1.0f, 0.0f, 0.0f, 0.9f}));
	scene.Add(Round(frame, {8176.0f, 8.0f}, 5.0f, 1.0f, {0.0f, 0.0f, 1.0f, 0.9f}));

	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT((drawn->front().ranges[255] != glm::ivec2(-1, -1)));
	ROJO_ASSERT((drawn->front().ranges[256 * 257 - 1] != glm::ivec2(-1, -1)));
#endif
	return true;
}

// A target that is neither black nor opaque shows through by what the splat lets through, and keeps its alpha.
ROJO_TEST(ComputeCompositesOverTheTarget)
{
	const Extent2D   extent{48, 32};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent, {0.2f, 0.4f, 0.8f, 0.25f}};
	Scene            scene;
	scene.Add(Round(frame, {24.5f, 16.5f}, 4.0f, 12.0f, {0.9f, 0.6f, 0.1f, 0.5f}));

	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(MatchesTheBlend(drawn->front(), scene, view));
	return true;
}

// Long splats across the whole target. Far from their centres, a small error in the ellipse moves their edges.
ROJO_TEST(ComputeKeepsTheEdgesOfLongSplats)
{
	struct Shape
	{
		float    major, minor, angle;
		uint32_t filter;
	};
	const Extent2D extent{640, 480};
	for (const Shape &shape : {Shape{400.0f, 12.0f, 0.0f, 1}, Shape{400.0f, 12.0f, 0.3f, 1}, Shape{400.0f, 12.0f, 0.8f, 1}, Shape{400.0f, 12.0f, 1.3f, 1},
	                           Shape{400.0f, 12.0f, 1.5708f, 1}, Shape{400.0f, 12.0f, 2.2f, 1}, Shape{400.0f, 12.0f, 0.785f, 0}})
	{
		SplatFrame frame        = MakeFrame(extent);
		frame.enableSplatFilter = shape.filter;
		const View view{frame, extent};
		Scene      scene;
		scene.Add(Stroke(frame, {320.0f, 240.0f}, 4.0f, shape.major, shape.minor, shape.angle, {0.9f, 0.6f, 0.3f, 0.9f}));
		const auto drawn = Draw(scene, std::array{view}, {.tilesPerSplat = 40 * 60});
		ROJO_ASSERT(drawn.has_value());
		ROJO_ASSERT(MatchesTheBlend(drawn->front(), scene, view));
	}
	return true;
}

// The tile at the right edge has 4 of its 16 columns on the target. The threads of the others load splats too.
// The splats stay clear of the tile to the left, which would leave the same ones in shared memory.
ROJO_TEST(ComputeDrawsATileThatIsPartlyOnTheTarget)
{
	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;
	for (uint32_t i = 0; i < 8; ++i)
	{
		const glm::vec4 color(float(i % 3 == 0), float(i % 3 == 1), float(i % 3 == 2), 0.5f);
		scene.Add(Round(frame, {99.5f, 17.0f + 0.7f * i}, 3.0f + 0.1f * i, 1.0f, color));
	}

	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	const glm::ivec2 range = drawn->front().ranges[1 * 4 + 3];
	ROJO_ASSERT(range.y - range.x >= 6);
#endif
	ROJO_ASSERT(MatchesTheBlend(drawn->front(), scene, view));
	return true;
}

// Verifies exact 4-bit 16x8 sub-tile masks packed in pair.y[31:28] across single-quadrant, straddling, and
// full-super-tile splats, and verifies both FP16 and FP32 paths match the blend reference with 0 error.
ROJO_TEST(ComputeSuperTileSubMaskAccuracy)
{
	const Extent2D   extent{64, 32};        // 2x2 super-tiles
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;
	// Inside super-tile (0, 0) = [0..32, 0..16]:
	//   sub0=(0,0) [0..16, 0..8], sub1=(1,0) [16..32, 0..8], sub2=(0,1) [0..16, 8..16], sub3=(1,1) [16..32, 8..16]
	scene.Add(Round(frame, {8.0f, 4.0f}, 3.0f, 0.8f, {1.0f, 0.1f, 0.1f, 0.8f}));          // mask = 0x1
	scene.Add(Round(frame, {24.0f, 4.0f}, 3.1f, 0.8f, {0.1f, 1.0f, 0.1f, 0.8f}));         // mask = 0x2
	scene.Add(Round(frame, {8.0f, 12.0f}, 3.2f, 0.8f, {0.1f, 0.1f, 1.0f, 0.8f}));         // mask = 0x4
	scene.Add(Round(frame, {24.0f, 12.0f}, 3.3f, 0.8f, {1.0f, 1.0f, 0.1f, 0.8f}));        // mask = 0x8
	scene.Add(Round(frame, {16.0f, 4.0f}, 3.4f, 0.8f, {1.0f, 0.2f, 1.0f, 0.7f}));         // mask = 0x3 (sub0|sub1)
	scene.Add(Round(frame, {8.0f, 8.0f}, 3.5f, 0.8f, {0.2f, 1.0f, 1.0f, 0.7f}));          // mask = 0x5 (sub0|sub2)
	scene.Add(Round(frame, {16.0f, 8.0f}, 3.6f, 0.8f, {0.9f, 0.6f, 0.3f, 0.7f}));         // mask = 0xF (all 4)
	const std::array<uint32_t, 7> expectedMasks{0x1u, 0x2u, 0x4u, 0x8u, 0x3u, 0x5u, 0xFu};

	for (bool forceFp32 : {false, true})
	{
		const auto drawn = Draw(scene, std::array{view}, {.forceFp32 = forceFp32});
		ROJO_ASSERT(drawn.has_value());
		ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
		ROJO_ASSERT(MatchesTheBlend(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(uint32_t(7), drawn->front().counter);
		const glm::ivec2 range = drawn->front().ranges[0];
		ROJO_ASSERT((range == glm::ivec2(0, 7)));
		for (uint32_t i = 0; i < 7; ++i)
		{
			const glm::uvec2 pair = drawn->front().sortedPairs[i];
			ROJO_ASSERT_EQ(i, SplatIndex(pair.y));
			ROJO_ASSERT_EQ(expectedMasks[i], SubTileMask(pair.y));
		}
#endif
	}
	return true;
}

// Both the FP16 dual-Gaussian and portable FP32 fallback tile rasterizers match the CPU blend reference and each
// other, including odd trailing batch counts (> 128 splats in one tile), elongated strokes, and partial edge tiles.
ROJO_TEST(ComputeFp16AndFp32RasterizersMatch)
{
	{
		TestDevice test;
		ROJO_ASSERT(test.valid);
		Result<ComputeRaster> autoRaster = ComputeRaster::Create(test.device, Format::RGBA8Unorm, 16);
		Result<ComputeRaster> fp32Raster = ComputeRaster::Create(test.device, Format::RGBA8Unorm, 16, {.forceFp32 = true});
		ROJO_ASSERT(autoRaster.has_value() && fp32Raster.has_value());
		ROJO_ASSERT_EQ(test.device.capabilities().float16, autoRaster->UsesFp16());
		ROJO_ASSERT(!fp32Raster->UsesFp16());
		autoRaster->Destroy(test.device);
		fp32Raster->Destroy(test.device);
	}

	const Extent2D   extent{100, 60};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent, {0.1f, 0.2f, 0.3f, 0.5f}};
	Scene            scene;
	// 131 splats in one tile (crosses 128-splat batch boundary with odd tail = 3)
	for (uint32_t i = 0; i < 131; ++i)
	{
		const glm::vec4 color(float(i % 3 == 0) * 0.8f + 0.1f, float(i % 3 == 1) * 0.8f + 0.1f, float(i % 3 == 2) * 0.8f + 0.1f, 0.015f);
		scene.Add(Round(frame, {24.5f + float(i % 5) - 2.0f, 20.5f + float((i / 5) % 3) - 1.0f}, 2.5f + 0.01f * i, 2.5f, color));
	}
	// Elongated strokes + partial right-edge splats
	scene.Add(Stroke(frame, {60.3f, 31.7f}, 3.0f, 18.0f, 2.0f, 0.65f, {0.95f, 0.4f, 0.15f, 0.92f}));
	scene.Add(Stroke(frame, {55.1f, 28.4f}, 3.5f, 16.0f, 3.0f, -0.9f, {0.15f, 0.85f, 0.9f, 0.85f}));
	scene.Add(Round(frame, {99.5f, 59.5f}, 3.2f, 2.0f, {0.9f, 0.9f, 0.2f, 0.7f}));

	const auto fp16 = Draw(scene, std::array{view}, {.tilesPerSplat = 32, .forceFp32 = false});
	const auto fp32 = Draw(scene, std::array{view}, {.tilesPerSplat = 32, .forceFp32 = true});
	ROJO_ASSERT(fp16.has_value() && fp32.has_value());
	ROJO_ASSERT(MatchesTheBlend(fp16->front(), scene, view));
	ROJO_ASSERT(MatchesTheBlend(fp32->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Difference(fp16->front().image, fp32->front().image) <= 2);
#endif
	return true;
}

// TileSchedule skips empty tiles and orders active super-tiles heavy-first by splat count.
ROJO_TEST(ComputeTileScheduleOrdersHeavyFirstAndSkipsEmpty)
{
	const Extent2D   extent{256, 128};        // 8 x 8 = 64 super-tiles (32x16)
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	Scene            scene;

	// Light super-tile (1, 1): 2 splats; medium (4, 3): 40 splats; heavy (6, 6): 300 splats.
	for (uint32_t i = 0; i < 2; ++i)
	{
		scene.Add(Round(frame, {48.0f, 24.0f}, 3.0f + 0.01f * i, 0.5f, {0.2f, 0.9f, 0.2f, 0.4f}));
	}
	for (uint32_t i = 0; i < 40; ++i)
	{
		scene.Add(Round(frame, {144.0f, 56.0f}, 3.0f + 0.01f * i, 0.5f, {0.2f, 0.3f, 0.9f, 0.05f}));
	}
	for (uint32_t i = 0; i < 300; ++i)
	{
		scene.Add(Round(frame, {208.0f, 104.0f}, 3.0f + 0.005f * i, 0.5f, {0.9f, 0.3f, 0.2f, 0.01f}));
	}

	const auto drawn = Draw(scene, std::array{view});
	ROJO_ASSERT(drawn.has_value());
	ROJO_ASSERT(ListsTheSplatsOfEachTile(drawn->front(), scene, view));
	ROJO_ASSERT(MatchesTheBlend(drawn->front(), scene, view));
#ifndef MSPLAT_ROJO_NULL
	const uint32_t tileLight  = 1 * 8 + 1;
	const uint32_t tileMedium = 3 * 8 + 4;
	const uint32_t tileHeavy  = 6 * 8 + 6;
	ROJO_ASSERT_EQ(uint32_t(3), drawn->front().activeTiles);
	ROJO_ASSERT_EQ(uint32_t(3), drawn->front().tileGroups.x);
	ROJO_ASSERT_EQ(uint32_t(1), drawn->front().tileGroups.y);
	ROJO_ASSERT_EQ(uint32_t(1), drawn->front().tileGroups.z);
	ROJO_ASSERT_EQ(tileHeavy, drawn->front().tileOrder[0]);
	ROJO_ASSERT_EQ(tileMedium, drawn->front().tileOrder[1]);
	ROJO_ASSERT_EQ(tileLight, drawn->front().tileOrder[2]);
#endif
	return true;
}

// More than 65,535 active super-tiles split across a 2D indirect dispatch within Limits::maxDispatchGroups.
ROJO_TEST(ComputeTileScheduleUses2DDispatchPast65535ActiveTiles)
{
	const Extent2D   extent{8192, 4112};        // 256 x 257 = 65,792 (32x16) super-tiles
	const uint32_t   tiles = 256 * 257;
	const SplatFrame frame = MakeFrame(extent, 1.0f, ViewMatrix(), 16384.0f);
	const View       view{frame, extent};
	Scene            scene;
	scene.Add(Round(frame, {4096.0f, 2056.0f}, 4.0f, 4000.0f, {0.2f, 0.8f, 0.4f, 0.8f}));

	const auto drawn = Draw(scene, std::array{view}, {.tilesPerSplat = tiles});
	ROJO_ASSERT(drawn.has_value());
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT_EQ(tiles, drawn->front().activeTiles);
	ROJO_ASSERT(drawn->front().tileGroups.x > 0 && drawn->front().tileGroups.x <= 65'535);
	ROJO_ASSERT(drawn->front().tileGroups.y > 1 && drawn->front().tileGroups.y <= 65'535);
	ROJO_ASSERT_EQ(uint32_t(1), drawn->front().tileGroups.z);
	ROJO_ASSERT(uint64_t(drawn->front().tileGroups.x) * drawn->front().tileGroups.y >= tiles);
	// Check pixels in both the first and last tile (the latter dispatched via group.y > 0)
	const size_t firstPx = 0;
	const size_t lastPx  = (size_t(extent.height - 1) * extent.width + (extent.width - 1)) * 4;
	ROJO_ASSERT(drawn->front().image[firstPx + 1] > 50);
	ROJO_ASSERT(drawn->front().image[lastPx + 1] > 50);
#endif
	return true;
}

// The colours behind are far above 1, so that the little that is left for them shows.
ROJO_TEST(ComputeClampsAndCutsOffAlphaAsTheReference)
{
	const Extent2D   extent{48, 32};
	const SplatFrame frame = MakeFrame(extent);
	const View       view{frame, extent};
	const glm::vec2  centre(24.5f, 16.5f);
	const glm::vec4  black(0.0f, 0.0f, 0.0f, 1.0f);

	// One opaque splat leaves 0.01 of the one behind it, at the pixels where it is clamped
	Scene clamped;
	clamped.Add(Round(frame, centre, 3.0f, 40.0f, black));
	clamped.Add(Round(frame, centre, 4.0f, 40.0f, {40.0f, 20.0f, 10.0f, 1.0f}));
	// Two leave 0.0001, which is below the cutoff: nothing behind them is added
	Scene covered;
	covered.Add(Round(frame, centre, 3.0f, 40.0f, black));
	covered.Add(Round(frame, centre, 3.5f, 40.0f, black));
	covered.Add(Round(frame, centre, 4.0f, 40.0f, {1000.0f, 500.0f, 250.0f, 1.0f}));
	// An alpha below the cutoff adds nothing, past 1.8 standard deviations here
	Scene faint;
	faint.Add(Round(frame, centre, 4.0f, 6.0f, {40.0f, 20.0f, 10.0f, 0.02f}));

	// Verify both the default (FP16 when supported) and portable FP32 fallback paths. In FP16, the nearest half to
	// 0.99 is 0.990234375, which leaves transmittance 0.009765625 instead of 0.01 (-2.3% on the 40.0 HDR colour -> 99).
	for (bool forceFp32 : {false, true})
	{
		const ComputeRasterSettings settings{.forceFp32 = forceFp32};
		const auto                  first  = Draw(clamped, std::array{view}, settings);
		const auto                  second = Draw(covered, std::array{view}, settings);
		const auto                  third  = Draw(faint, std::array{view}, settings);
		ROJO_ASSERT(first.has_value() && second.has_value() && third.has_value());
#ifndef MSPLAT_ROJO_NULL
		// Away from the centre the front splat lets more through, and what 16 bits leave of its ellipse shows with such colours
		const size_t at        = (16 * extent.width + 24) * 4;
		const int    tolerance = forceFp32 ? 1 : 2;
		for (const auto &[drawn, expected] : {std::pair{&first->front(), glm::ivec3(101, 50, 25)}, std::pair{&second->front(), glm::ivec3(0, 0, 0)}})
		{
			for (int channel = 0; channel < 3; ++channel)
			{
				if (std::abs(int(drawn->image[at + channel]) - expected[channel]) > tolerance)
				{
					std::cerr << (forceFp32 ? "fp32 " : "fp16 ") << "channel " << channel << ": expected " << expected[channel] << " but got " << int(drawn->image[at + channel]) << std::endl;
					return false;
				}
			}
		}
#endif
		ROJO_ASSERT(MatchesTheBlend(third->front(), faint, view));
	}
	return true;
}

// Frames are submitted without waiting, and the room grows under those that are still in flight. The count of the
// first frame comes back for the fifth.
ROJO_TEST(ComputeMakesRoomWhileFramesAreInFlight)
{
	const Extent2D   extent{330, 250};        // 336 tiles, more than the 16 per splat there is room for at first
	const SplatFrame frame = MakeFrame(extent);
	Scene            scene;
	for (uint32_t i = 0; i < 6; ++i)
	{
		const glm::vec4 color(float(i % 3 == 0), float(i % 3 == 1), float(i % 3 == 2), 0.3f);
		scene.Add(Round(frame, {40.0f + 50.0f * i, 125.0f}, 3.0f + 0.1f * i, 100.0f, color));
	}
	TestDevice test(3);
	ROJO_ASSERT(test.valid);
	Device &device = test.device;
	Inputs  inputs(device, scene, 0);

	const RendererFrame      drawn{frame, extent, Technique(SplatTechnique::ComputeRaster)};
	const std::vector        frames(9, drawn);
	SplatRenderer            renderer = SplatRenderer::Create(device, scene.Count(), Format::RGBA8Unorm).value();
	const std::vector<Image> images   = RunFrames(device, renderer, inputs.Get(), frames);
	const uint32_t           capacity = renderer.Compute().Capacity();
	// With the room made, a frame on its own has all of them
	const Image whole = RunFrames(device, renderer, inputs.Get(), std::span(&drawn, 1)).front();
	renderer.Destroy(device);
#ifndef MSPLAT_ROJO_NULL
	std::set<uint32_t> tiles;
	uint32_t           instances = 0;
	for (uint32_t splat = 0; splat < scene.Count(); ++splat)
	{
		const Expected projected = Project(scene, frame, splat, 0).value();
		instances += static_cast<uint32_t>(TouchedTiles(projected, extent).size());
	}
	ROJO_ASSERT(instances > ComputeRasterSettings{}.tilesPerSplat * scene.Count());
	ROJO_ASSERT_EQ(2 * instances, capacity);
	const Drawn reference{.image = whole};
	ROJO_ASSERT(MatchesTheBlend(reference, scene, View{frame, extent}));
	for (size_t f = 0; f < frames.size(); ++f)
	{
		if ((images[f] == whole) != (f >= 4))
		{
			std::cerr << "frame " << f << (f >= 4 ? " differs from" : " equals") << " the whole image" << std::endl;
			return false;
		}
	}
#endif
	return true;
}

#ifdef MSPLAT_ROJO_NULL
// Each buffer that the first Resize makes fails in turn. The splat buffers, 9, the buffers that hold the
// instances, 6, and the target buffers, 2, are each made as a whole or not at all, and Destroy takes back everything.
ROJO_TEST(ComputeKeepsNothingHalfMadeWhenItsFirstBuffersCannotBeMade)
{
	TestDevice test(2, false, false);
	ROJO_ASSERT(test.valid);
	Device        &device = test.device;
	const Extent2D extent{100, 60};
	BufferTable    table(device);
	table.Fill();

	bool   made = false;
	size_t free = 0;
	for (size_t room = 0; !made; ++room)
	{
		ROJO_ASSERT(room <= 17);
		table.GiveBack(room);
		Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, 4);
		ROJO_ASSERT(raster.has_value());
		made = raster->Resize(device, extent).has_value();
		GiveBackViews(device);
		free = room;
		if (!made)
		{
			const size_t kept = room < 9 ? 0 : room < 15 ? 9 :
			                                               15;
			ROJO_ASSERT_EQ(room - kept, table.Fill());
			// A later call with room starts over, or goes on
			table.GiveBack(17);
			free = kept + 17;
			ROJO_ASSERT(raster->Resize(device, extent).has_value());
		}
		raster->Destroy(device);
		GiveBackViews(device);
		ROJO_ASSERT_EQ(free, table.Fill());
	}
	table.GiveBack(table.Size());
	return true;
}

// The same when the room grows: the old buffers stay until all the new ones are there.
ROJO_TEST(ComputeKeepsItsRoomWhenItCannotGrow)
{
	TestDevice test(2, false, false);
	ROJO_ASSERT(test.valid);
	Device        &device = test.device;
	const Extent2D extent{100, 60};
	{
		Scene scene;
		scene.Add(Round(MakeFrame(extent), {20.0f, 20.0f}, 4.0f, 3.0f, {1.0f, 1.0f, 1.0f, 0.9f}));
		Inputs                inputs(device, scene, 0);
		const SplatInputs     in     = inputs.Get();
		Result<ComputeRaster> raster = ComputeRaster::Create(device, Format::RGBA8Unorm, scene.Count());
		ROJO_ASSERT(raster.has_value() && raster->Resize(device, extent).has_value());
		const uint32_t      before = raster->Capacity();
		const TileInstances held   = raster->Instances();
		// As if an earlier frame had run out
		const uint32_t count = 10 * before;
		std::memcpy(device.cpuPointer(raster->CountReadback()), &count, sizeof(count));

		BufferTable table(device);
		table.Fill();
		for (size_t room = 0; room < 6; ++room)
		{
			table.GiveBack(room);
			ROJO_ASSERT(!raster->Resize(device, extent).has_value());
			GiveBackViews(device);
			ROJO_ASSERT_EQ(room, table.Fill());
			ROJO_ASSERT_EQ(before, raster->Capacity());
			ROJO_ASSERT_EQ(held.pairs.bits, raster->Instances().pairs.bits);
		}
		table.GiveBack(table.Size());
		ROJO_ASSERT(raster->Resize(device, extent).has_value());
		ROJO_ASSERT_EQ(2 * count, raster->Capacity());

		const Fence fence = device.createFence(0, "grown").value();
		device.beginFrame();
		CommandList list = device.acquireCommandList(QueueType::Graphics, "compute raster");
		raster->Rasterize(device, list, in, MakeFrame(extent));
		SubmitAndWait(device, list, fence);
		device.destroy(fence);
		raster->Destroy(device);
	}
	return true;
}
#endif

// The frame that rojo-renderer records, into a capture.
ROJO_TEST(ComputeCaptureUsesTheOptions)
{
	const std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("msplat-rojo-compute-{}.ppm", std::random_device{}());

	constexpr float          kShC0 = 0.28209479177387814f;
	msplat::engine::SplatSoA splats;
	splats.Resize(1, 0);
	splats.scaleX[0] = splats.scaleY[0] = splats.scaleZ[0] = std::log(0.1f);
	splats.rotX[0]                                         = 1.0f;        // The file's rot_0 is the quaternion's w
	splats.opacity[0]                                      = 4.0f;
	splats.fDc0[0] = splats.fDc1[0] = splats.fDc2[0] = 0.5f / kShC0;

	TestDevice test(2);
	ROJO_ASSERT(test.valid);
	SplatScene    scene    = SplatScene::Create(test.device, splats).value();
	SplatRenderer renderer = SplatRenderer::Create(test.device, scene.Count(), kColorFormat).value();
	Options       options;
	options.size    = {96, 64};
	options.capture = path;
	options.splats  = Technique(SplatTechnique::ComputeRaster);
	ROJO_ASSERT(RunCapture(test.device, renderer, scene, options, {}).has_value());
	const uint32_t capacity = renderer.Compute().Capacity();
	renderer.Destroy(test.device);
	scene.Destroy(test.device);

	std::ifstream     file(path, std::ios::binary);
	const std::string image{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
	file.close();        // Windows does not remove an open file
	std::filesystem::remove(path);
	const std::string header = "P6\n96 64\n255\n";
	ROJO_ASSERT(image.starts_with(header) && image.size() == header.size() + 96 * 64 * 3);
	ROJO_ASSERT(capacity > 0);
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(static_cast<uint8_t>(image[header.size() + (32 * 96 + 48) * 3]) > 200);
	ROJO_ASSERT_EQ(0, int(image[header.size()]));
#endif
	return true;
}

// Verifies adaptive SH degree LOD in ComputeRaster::Preprocess downgrades an SH3 scene cleanly to
// SH0/SH1/SH2/SH3 across the 0.5x / 1.0x / 2.0x shLodPixels radius thresholds while keeping the SH3
// block stride intact, matching SplatPrecomputeAdaptiveShLod.
ROJO_TEST(ComputePreprocessAdaptiveShLod)
{
	const Extent2D extent{256, 256};
	SplatFrame     frame    = MakeFrame(extent, -1.0f, glm::mat4(1.0f));
	frame.enableSplatFilter = 0;
	frame.splatScale        = 1.0f;
	frame.maxSplatRadius    = 2048.0f;
	frame.shLodPixels       = 8.0f;        // Thresholds: <4 => SH0, [4,8) => SH1, [8,16) => SH2, >=16 => SH3

	Scene scene;
	// Four splats at view depth 5.0..5.75 with projected major radii ~= 2.1, 6.0, 12.0, 28.2 px.
	const std::array<float, 4>    radiiPx{2.1f, 6.0f, 12.0f, 28.2f};
	const std::array<uint32_t, 4> wantDegrees{0u, 1u, 2u, 3u};
	for (size_t i = 0; i < radiiPx.size(); ++i)
	{
		const float depth = 5.0f + float(i) * 0.25f;
		const float sigma = radiiPx[i] / std::sqrt(8.0f);
		Splat       splat = Round(frame, {128.0f, 128.0f}, depth, sigma, {0.5f, 0.5f, 0.5f, 1.0f});
		// Distinct SH coefficients at every band so wrong degree or wrong block stride fails immediately.
		for (uint32_t c = 0; c < kShCoeffs; ++c)
		{
			splat.sh[c] = {0.15f, -0.1f, 0.2f};
		}
		scene.Add(splat);
	}

	const auto outLod = RunPreprocess(scene, frame, 3, extent, 256, 256);
	ROJO_ASSERT(outLod.has_value());

	// Also verify default (shLodPixels = 0) matches full SH3 on all 4 splats.
	SplatFrame fullFrame  = frame;
	fullFrame.shLodPixels = 0.0f;
	const auto outFull    = RunPreprocess(scene, fullFrame, 3, extent, 256, 256);
	ROJO_ASSERT(outFull.has_value());

#ifndef MSPLAT_ROJO_NULL
	for (size_t i = 0; i < 4; ++i)
	{
		const auto expectedLod  = Project(scene, frame, uint32_t(i), 3);
		const auto expectedFull = Project(scene, fullFrame, uint32_t(i), 3);
		ROJO_ASSERT(expectedLod.has_value() && expectedFull.has_value());

		const glm::dvec4 lodCol  = Color(outLod->gaussians[i]);
		const glm::dvec4 fullCol = Color(outFull->gaussians[i]);
		for (int c = 0; c < 3; ++c)
		{
			ROJO_ASSERT(std::abs(lodCol[c] - expectedLod->color[c]) < 5e-3);
			ROJO_ASSERT(std::abs(fullCol[c] - expectedFull->color[c]) < 5e-3);
		}

		double diff = 0.0;
		for (int c = 0; c < 3; ++c)
		{
			diff = std::max(diff, std::abs(lodCol[c] - fullCol[c]));
		}
		if (wantDegrees[i] < 3u)
		{
			ROJO_ASSERT(diff > 1e-2);
		}
		else
		{
			ROJO_ASSERT(diff < 1e-3);
		}
	}
#endif
	return true;
}
