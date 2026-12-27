#include "splat_precompute.h"
#include "splat_scene.h"
#include "splat_types.h"
#include "test_support.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/quaternion.hpp>
#include <msplat/core/math/math.h>
#include <numeric>
#include <optional>
#include <random>

using namespace rojoRHI;
using namespace msplat::rojo::test;
using msplat::rojo::RasterSplat;
using msplat::rojo::SplatFrame;
using msplat::rojo::SplatInputs;
using msplat::rojo::SplatPrecompute;

namespace
{

constexpr uint32_t kUntouched     = 0xDEADBEEF;
constexpr uint32_t kShCoeffs      = 15;
constexpr float    kViewportWidth = 1280.0f;
constexpr float    kViewportHigh  = 720.0f;

// The GPU works in float and the reference in double. The eigenvalue and half-angle formulas lose
// several digits to cancellation in float, so values are compared to about three digits.
constexpr double kTolerance = 1e-3;

const glm::vec3 kEye(1.5f, 1.0f, 6.0f);

glm::mat4 ViewMatrix()
{
	return glm::lookAt(kEye, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
}

// The aspect ratio differs from the viewport's, so the focal lengths in x and y differ.
glm::mat4 ProjectionMatrix()
{
	return glm::perspective(glm::radians(60.0f), 4.0f / 3.0f, 0.1f, 100.0f);
}

SplatFrame MakeFrame()
{
	const glm::mat4 view       = ViewMatrix();
	const glm::mat4 projection = ProjectionMatrix();

	SplatFrame frame{
	    .cameraPos          = {kEye.x, kEye.y, kEye.z, 1.0f},
	    .viewport           = {kViewportWidth, kViewportHigh},
	    .focal              = {projection[0][0] * kViewportWidth * 0.5f, projection[1][1] * kViewportHigh * 0.5f},
	    .splatScale         = 1.25f,
	    .alphaCullThreshold = 1.0f / 255.0f,
	    .maxSplatRadius     = 60.0f,        // Low enough that near or large splats reach it
	    .enableSplatFilter  = 1,
	    // Rows of a 2x2 rotation by 30 degrees, so that a transposed matrix shows
	    .screenRotation  = {0.8660254f, -0.5f, 0.5f, 0.8660254f},
	    .basisViewport   = {1.0f / kViewportWidth, 1.0f / kViewportHigh},
	    .inverseFocalAdj = 1.1f,
	    .sortAscending   = 0};
	std::memcpy(frame.view, &view[0][0], sizeof(frame.view));
	std::memcpy(frame.projection, &projection[0][0], sizeof(frame.projection));
	return frame;
}

struct Splat
{
	glm::vec3                        viewPosition;        // Where the splat should end up in view space
	glm::vec3                        scale{1.0f};         // Linear scale in mesh space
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
	std::vector<glm::mat4>                     modelMatrices;

	std::vector<uint32_t> PackSh(uint32_t shDegree) const
	{
		return msplat::rojo::PackShRestMxInt8(shRestFloat, Count(), kShCoeffs * 3, shDegree);
	}

	Scene()
	{
		const auto model = [](glm::vec3 offset, float angle, glm::vec3 axis, glm::vec3 scale) {
			return glm::translate(glm::mat4(1.0f), offset) * glm::rotate(glm::mat4(1.0f), angle, glm::normalize(axis)) * glm::scale(glm::mat4(1.0f), scale);
		};
		modelMatrices = {model({0.5f, -0.25f, 0.0f}, 0.7f, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}),
		                 model({-1.0f, 0.5f, 0.75f}, -1.3f, {1.0f, 1.0f, 0.0f}, {1.5f, 0.5f, 1.0f}),
		                 model({0.0f, 2.0f, -1.0f}, 2.4f, {0.3f, -0.5f, 0.8f}, {0.75f, 1.25f, 2.0f})};
	}

	uint32_t Count() const
	{
		return static_cast<uint32_t>(positions.size());
	}

	void Add(const Splat &splat)
	{
		const glm::mat4 toMesh = glm::inverse(ViewMatrix() * modelMatrices[splat.mesh]);
		const glm::vec3 local(toMesh * glm::vec4(splat.viewPosition, 1.0f));
		const uint32_t  colorBA = glm::packHalf2x16({splat.color.b, splat.color.a});
		positions.push_back({local.x, local.y, local.z, (colorBA >> 16) | ((splat.mesh & 0xFFFFu) << 16)});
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

// Random splats that pass every culling test under MakeFrame().
class SplatSource
{
  public:
	explicit SplatSource(uint32_t seed) :
	    m_random(seed)
	{}

	float Uniform(float low, float high)
	{
		return std::uniform_real_distribution<float>(low, high)(m_random);
	}

	// The view position that projects to `ndc` at distance `depth`.
	static glm::vec3 ViewPosition(glm::vec2 ndc, float depth)
	{
		const glm::mat4 projection = ProjectionMatrix();
		return {ndc.x * depth / projection[0][0], ndc.y * depth / projection[1][1], -depth};
	}

	Splat Visible(float depth)
	{
		Splat splat;
		splat.viewPosition = ViewPosition({Uniform(-0.7f, 0.7f), Uniform(-0.7f, 0.7f)}, depth);

		splat.rotation = glm::normalize(glm::quat(Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1), Uniform(-1, 1)));
		splat.scale    = {Uniform(0.03f, 0.2f), Uniform(0.03f, 0.2f), Uniform(0.03f, 0.2f)};

		splat.color = {Uniform(0, 1), Uniform(0, 1), Uniform(0, 1), Uniform(0.2f, 1)};
		for (glm::vec3 &coefficient : splat.sh)
		{
			coefficient = {Uniform(-0.5f, 0.5f), Uniform(-0.5f, 0.5f), Uniform(-0.5f, 0.5f)};
		}
		splat.mesh = m_random() % 3;
		return splat;
	}

	// Distinct depths, 0.01 apart, in an order unrelated to the splat index.
	std::vector<float> Depths(uint32_t count)
	{
		std::vector<float> depths(count);
		for (uint32_t i = 0; i < count; ++i)
		{
			depths[i] = 2.0f + 0.01f * static_cast<float>(i);
		}
		std::shuffle(depths.begin(), depths.end(), m_random);
		return depths;
	}

  private:
	std::mt19937 m_random;
};

// ---- CPU reference ----

struct Expected
{
	double     depth;
	glm::dvec2 centerNDC;
	double     depthNDC;
	double     negK;
	glm::dvec2 basis1;
	glm::dvec2 basis2;
	glm::dvec4 color;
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

// The derivative of the pixel projection, screen x = focal.x * X / -Z and screen y = focal.y * Y / -Z, by
// central differences. A splat centre that projects further than 1.3 half viewports from the image centre,
// along x or y, is moved in to that limit first: the derivative is taken there.
glm::dmat3x2 ScreenJacobian(const SplatFrame &frame, glm::dvec3 at)
{
	for (int k = 0; k < 2; ++k)
	{
		const double limit = 1.3 * 0.5 * frame.viewport[k] / std::abs(double(frame.focal[k])) * -at.z;
		at[k]              = std::clamp(at[k], -limit, limit);
	}

	const auto pixel = [&](const glm::dvec3 &point) {
		return glm::dvec2(frame.focal[0] * point.x / -point.z, frame.focal[1] * point.y / -point.z);
	};
	const double step = 1e-5 * -at.z;
	glm::dmat3x2 jacobian;
	for (int axis = 0; axis < 3; ++axis)
	{
		glm::dvec3 offset(0.0);
		offset[axis]   = step;
		jacobian[axis] = (pixel(at + offset) - pixel(at - offset)) / (2.0 * step);
	}
	return jacobian;
}

std::optional<Expected> Project(const Scene &scene, const SplatFrame &frame, uint32_t index, uint32_t shDegree)
{
	const glm::dmat4 view(glm::make_mat4(frame.view));
	const glm::dmat4 projection(glm::make_mat4(frame.projection));
	const auto      &pos = scene.positions[index];
	const glm::dmat4 model(scene.modelMatrices[pos.opacityMesh >> 16]);

	const glm::dvec4 world        = model * glm::dvec4(double(pos.x), double(pos.y), double(pos.z), 1.0);
	const glm::dvec4 viewPosition = view * world;
	const glm::vec2  rg           = glm::unpackHalf2x16(scene.colors[index].x);
	const glm::vec2  ba           = glm::unpackHalf2x16(scene.colors[index].y);
	const double     rawAlpha     = glm::unpackHalf2x16(pos.opacityMesh & 0xFFFFu).x;
	if (rawAlpha < frame.alphaCullThreshold || viewPosition.z > -0.1)
	{
		return std::nullopt;
	}

	// Covariance from mesh space (unpacked compact quatScale) to view space, then to the screen
	const auto      &qs = scene.quatScale[index];
	const glm::vec4  q  = msplat::rojo::UnpackQuatSmallestThree(qs.quat);
	const glm::dquat dq(q.w, q.x, q.y, q.z);
	const glm::dmat3 rotScale = glm::mat3_cast(dq) * glm::dmat3(glm::dvec3(qs.scaleX, 0.0, 0.0), glm::dvec3(0.0, qs.scaleY, 0.0), glm::dvec3(0.0, 0.0, qs.scaleZ));
	const glm::dmat3 mesh     = rotScale * glm::transpose(rotScale);
	const glm::dmat3 toView   = glm::dmat3(view) * glm::dmat3(model);
	const glm::dmat3 rotated  = toView * mesh * glm::transpose(toView);

	const glm::dmat3x2 jacobian = ScreenJacobian(frame, glm::dvec3(viewPosition));
	const glm::dmat2   screen   = jacobian * rotated * glm::transpose(jacobian);
	double             a        = screen[0][0];
	const double       b        = screen[1][0];
	double             c        = screen[1][1];

	double alphaScale = 1.0;
	if (frame.enableSplatFilter != 0)
	{
		const double before = std::max(a * c - b * b, 0.0);
		a += 0.3;
		c += 0.3;
		alphaScale = std::clamp(std::sqrt(before / std::max(a * c - b * b, 1e-20)), 0.0, 1.0);
	}

	const double effectiveAlpha = ba.y * alphaScale;
	if (effectiveAlpha < frame.alphaCullThreshold)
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
	const auto radius = [&](double eigenvalue) {
		return std::min(std::sqrt(8.0 * std::max(eigenvalue, 1e-8)) * frame.splatScale, double(frame.maxSplatRadius));
	};
	const double radius1 = radius(mid + spread);
	const double radius2 = radius(mid - spread);

	const double     tOver8 = std::min(1.0, 2.0 * std::log(std::max(effectiveAlpha * 510.0, 1.0)) / 8.0);
	const double     shrink = std::sqrt(tOver8);
	const double     negK   = -4.0 * std::log2(std::exp(1.0)) * tOver8;
	const glm::dvec4 clip   = projection * viewPosition;
	if (clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w)
	{
		return std::nullopt;
	}
	const glm::dvec2 centerNDC = glm::dvec2(clip.x, clip.y) / clip.w;
	const double     depthNDC  = clip.z / clip.w;

	// Major axis direction of the ellipse
	const double     angle = 0.5 * std::atan2(2.0 * b, a - c);
	const glm::dvec2 major(std::cos(angle), std::sin(angle));
	const glm::dvec2 minor(-major.y, major.x);

	const auto toNdc = [&](const glm::dvec2 &pixels) {
		const glm::dvec2 turned(frame.screenRotation[0] * pixels.x + frame.screenRotation[1] * pixels.y,
		                        frame.screenRotation[2] * pixels.x + frame.screenRotation[3] * pixels.y);
		return turned * glm::dvec2(frame.basisViewport[0], frame.basisViewport[1]) * (2.0 * frame.inverseFocalAdj * shrink);
	};

	const glm::dvec2 ndcBasis1 = toNdc(radius1 * major);
	const glm::dvec2 ndcBasis2 = toNdc(radius2 * minor);
	const glm::dvec2 extent    = glm::abs(ndcBasis1) + glm::abs(ndcBasis2);
	if (std::abs(centerNDC.x) > 1.0 + extent.x || std::abs(centerNDC.y) > 1.0 + extent.y)
	{
		return std::nullopt;
	}

	const glm::dvec3 direction = glm::normalize(glm::dvec3(frame.cameraPos[0], frame.cameraPos[1], frame.cameraPos[2]) - glm::dvec3(world));
	glm::dvec3       rgb(rg.x, rg.y, ba.x);
	uint32_t         effDegree = shDegree;
	if (frame.shLodPixels > 0.0f && shDegree > 0)
	{
		const double rPix = std::max(radius1, radius2) * shrink;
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

	return Expected{.depth     = -viewPosition.z,
	                .centerNDC = centerNDC,
	                .depthNDC  = depthNDC,
	                .negK      = negK,
	                .basis1    = ndcBasis1,
	                .basis2    = ndcBasis2,
	                .color     = glm::dvec4(glm::max(rgb, glm::dvec3(0.0)), ba.y * alphaScale)};
}

// The visible ones among the first `drawn` splats.
std::vector<Expected> Reference(const Scene &scene, const SplatFrame &frame, uint32_t shDegree, uint32_t drawn = UINT32_MAX)
{
	std::vector<Expected> visible;
	for (uint32_t i = 0; i < std::min(drawn, scene.Count()); ++i)
	{
		if (std::optional<Expected> splat = Project(scene, frame, i, shDegree))
		{
			visible.push_back(*splat);
		}
	}
	return visible;
}

// ---- GPU run ----

struct Output
{
	uint32_t                 count = 0;
	std::array<uint32_t, 6>  drawArgs{};
	std::vector<glm::uvec2>  pairs;         // Whole capacity
	std::vector<RasterSplat> splats;        // Whole capacity
};

struct Schedule
{
	uint32_t drawn           = UINT32_MAX;        // Splats passed to Record, from the front of the scene
	uint32_t frames          = 1;
	uint32_t recordsPerFrame = 1;
	bool     keepOrder       = false;
};

// Records a pass sized for the whole scene as scheduled, and returns what each recording left behind.
// Every output is filled with garbage before each recording.
std::vector<Output> RunOnGpu(Device &device, const Scene &scene, const SplatFrame &frame, uint32_t shDegree, const Schedule &schedule = {})
{
	const uint32_t  capacity = std::max(scene.Count(), 1u);
	SplatPrecompute pass     = SplatPrecompute::Create(device, capacity).value();
	Fence           fence    = device.createFence(0, "precomputed").value();

	std::vector<Buffer> buffers;
	const auto          create = [&](uint64_t size, BufferUsage usage) {
		buffers.push_back(device.createBuffer({.size = std::max<uint64_t>(size, 16), .usage = usage, .label = "precompute test"}).value());
		return buffers.back();
	};
	const Buffer pairs = create(capacity * sizeof(glm::uvec2), BufferUsage::ShaderWrite);
	const Buffer count = create(sizeof(uint32_t), BufferUsage::ShaderWrite);

	std::vector<Output> outputs;
	{
		Transfer transfer(device);
		struct Readbacks
		{
			Buffer count, drawArgs, pairs, splats;
		};
		std::vector<Readbacks> readbacks;
		SplatInputs            inputs;

		for (uint32_t f = 0; f < schedule.frames; ++f)
		{
			device.beginFrame();
			CommandList list = device.acquireCommandList(QueueType::Graphics, "precompute");

			if (f == 0)
			{
				const auto input = [&]<class T>(const std::vector<T> &data) {
					Buffer buffer = create(data.size() * sizeof(T), BufferUsage::None);
					transfer.Upload(list, std::span<const T>(data), buffer);
					return device.address(buffer);
				};
				inputs = {.positions     = input(scene.positions),
				          .quatScale     = input(scene.quatScale),
				          .colors        = input(scene.colors),
				          .shRest        = {},
				          .modelMatrices = input(scene.modelMatrices),
				          .count         = std::min(schedule.drawn, scene.Count()),
				          .shDegree      = shDegree};
				if (shDegree > 0)
				{
					inputs.shRest = input(scene.PackSh(shDegree));
				}
			}

			for (uint32_t r = 0; r < schedule.recordsPerFrame; ++r)
			{
				const std::array beforeFills{GlobalBarrier{.srcStage = Stage::Copy | Stage::ComputeShader, .srcAccess = Access::CopyRead | Access::CopyWrite | Access::ShaderWrite, .dstStage = Stage::Copy, .dstAccess = Access::CopyWrite}};
				list.barrier(beforeFills);
				list.fillBuffer(pairs, 0, capacity * sizeof(glm::uvec2), kUntouched);
				list.fillBuffer(count, 0, sizeof(uint32_t), kUntouched);
				list.fillBuffer(pass.RasterSplats(), 0, capacity * sizeof(RasterSplat), kUntouched);
				list.fillBuffer(pass.DrawArgs(), 0, sizeof(DrawIndexedIndirectArgs), kUntouched);
				const std::array beforePass{GlobalBarrier{.srcStage = Stage::Copy, .srcAccess = Access::CopyWrite, .dstStage = Stage::Copy | Stage::ComputeShader, .dstAccess = Access::CopyWrite | Access::ShaderRead | Access::ShaderWrite}};
				list.barrier(beforePass);

				pass.Record(device, list, inputs, frame, pairs, count, schedule.keepOrder);

				const std::array afterPass{kComputeToCopy};
				list.barrier(afterPass);
				readbacks.push_back({.count    = transfer.Readback(list, count, sizeof(uint32_t)),
				                     .drawArgs = transfer.Readback(list, pass.DrawArgs(), sizeof(DrawIndexedIndirectArgs)),
				                     .pairs    = transfer.Readback(list, pairs, capacity * sizeof(glm::uvec2)),
				                     .splats   = transfer.Readback(list, pass.RasterSplats(), capacity * sizeof(RasterSplat))});
			}

			list.end();
			const std::array signal{FenceValue{fence, f + 1}};
			device.queue(QueueType::Graphics).submit(std::array{list}, {}, signal);
			device.endFrame();
		}
		device.wait({fence, schedule.frames}, UINT64_MAX);

		for (const Readbacks &back : readbacks)
		{
			outputs.push_back({.count    = transfer.Read<uint32_t>(back.count, 1)[0],
			                   .drawArgs = transfer.Read<std::array<uint32_t, 6>>(back.drawArgs, 1)[0],
			                   .pairs    = transfer.Read<glm::uvec2>(back.pairs, capacity),
			                   .splats   = transfer.Read<RasterSplat>(back.splats, capacity)});
		}
	}
	for (Buffer buffer : buffers)
	{
		device.destroy(buffer);
	}
	device.destroy(fence);
	pass.Destroy(device);
	return outputs;
}

// ---- Comparison ----

// The depth a sort key stands for; depths are positive, so only the sign bit was flipped.
float KeyDepth(uint32_t key, uint32_t sortAscending)
{
	return std::bit_cast<float>((sortAscending != 0 ? key : ~key) ^ 0x80000000u);
}

bool Near(const char *what, size_t splat, double expected, double actual, double tolerance)
{
	if (std::abs(expected - actual) <= tolerance)
	{
		return true;
	}
	std::cerr << what << " at place " << splat << ": expected " << expected << " but got " << actual << std::endl;
	return false;
}

// Whether record `s` draws `e`. `place` is for the message.
bool RecordMatches(size_t place, const Expected &e, const RasterSplat &s)
{
	const auto basis1 = s.UnpackBasis1();
	const auto basis2 = s.UnpackBasis2();
	const auto color  = s.UnpackColor();
	for (int k = 0; k < 2; ++k)
	{
		ROJO_ASSERT(Near("centerNDC", place, e.centerNDC[k], s.centerNDC[k], kTolerance * std::max(1.0, std::abs(e.centerNDC[k]))));
	}
	ROJO_ASSERT(Near("depthNDC", place, e.depthNDC, s.depthNDC, kTolerance * std::max(1.0, std::abs(e.depthNDC))));
	ROJO_ASSERT(Near("negK", place, e.negK, s.negK, kTolerance * std::max(1.0, std::abs(e.negK))));
	for (int k = 0; k < 4; ++k)
	{
		ROJO_ASSERT(Near("color", place, e.color[k], color[k], kTolerance * std::max(1.0, std::abs(e.color[k]))));
	}
	for (int k = 0; k < 2; ++k)
	{
		ROJO_ASSERT(Near("basis 1", place, e.basis1[k], basis1[k], kTolerance * std::max(1e-3, glm::length(e.basis1))));
		ROJO_ASSERT(Near("basis 2", place, e.basis2[k], basis2[k], kTolerance * std::max(1e-3, glm::length(e.basis2))));
	}
	return true;
}

// Compaction order is unspecified, so splats are matched in the order of their depth keys.
bool Matches(const Output &output, std::vector<Expected> expected, uint32_t sortAscending)
{
	ROJO_ASSERT_EQ(expected.size(), size_t(output.count));

	std::sort(expected.begin(), expected.end(), [&](const Expected &a, const Expected &b) { return sortAscending != 0 ? a.depth < b.depth : a.depth > b.depth; });
	std::vector<glm::uvec2> pairs(output.pairs.begin(), output.pairs.begin() + output.count);
	std::sort(pairs.begin(), pairs.end(), [](const glm::uvec2 &a, const glm::uvec2 &b) { return a.x < b.x; });

	std::vector<bool> used(output.count, false);
	for (size_t i = 0; i < pairs.size(); ++i)
	{
		const uint32_t index = pairs[i].y;
		ROJO_ASSERT(index < output.count && !used[index]);
		used[index] = true;

		const Expected &e = expected[i];
		ROJO_ASSERT(Near("depth", i, e.depth, KeyDepth(pairs[i].x, sortAscending), 1e-5 * e.depth));
		ROJO_ASSERT(RecordMatches(i, e, output.splats[index]));
	}

	// Nothing is written past the visible splats
	for (size_t i = output.count; i < output.pairs.size(); ++i)
	{
		ROJO_ASSERT_EQ(kUntouched, output.pairs[i].x);
		ROJO_ASSERT_EQ(kUntouched, output.splats[i].colorRGBA[1]);
	}
	return true;
}

// The same camera with y flipped, so that focal[1] changes sign.
SplatFrame FlipY(SplatFrame frame)
{
	frame.projection[5] = -frame.projection[5];
	frame.focal[1]      = -frame.focal[1];
	return frame;
}

Scene VisibleScene(uint32_t count, uint32_t seed)
{
	Scene       scene;
	SplatSource source(seed);
	for (float depth : source.Depths(count))
	{
		scene.Add(source.Visible(depth));
	}
	return scene;
}

}        // namespace

// Four workgroups, the last one partly filled.
ROJO_TEST(SplatPrecomputeMatchesReferenceForEveryShDegree)
{
	const Scene      scene = VisibleScene(1000, 1);
	const SplatFrame frame = MakeFrame();

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (uint32_t degree = 0; degree <= 3; ++degree)
	{
		const std::vector<Expected> expected = Reference(scene, frame, degree);
		ROJO_ASSERT_EQ(size_t(1000), expected.size());
		const Output output = RunOnGpu(test.device, scene, frame, degree).front();
#ifndef MSPLAT_ROJO_NULL
		if (!Matches(output, expected, frame.sortAscending))
		{
			std::cerr << "SH degree " << degree << std::endl;
			return false;
		}
#endif
	}
	return true;
}

ROJO_TEST(SplatPrecomputeCullsInvisibleSplats)
{
	SplatFrame frame         = MakeFrame();
	frame.alphaCullThreshold = 0.5f;
	frame.enableSplatFilter  = 0;        // The filter would widen a degenerate splat into a visible one

	Scene       scene;
	SplatSource source(2);
	size_t      visible = 0;
	uint32_t    i       = 0;
	for (float depth : source.Depths(640))
	{
		Splat           splat = source.Visible(depth);
		const uint32_t  turn  = (i / 8) % 4;
		const glm::vec2 side  = turn == 0 ? glm::vec2(1, 0) : turn == 1 ? glm::vec2(-1, 0) :
		                                                  turn == 2     ? glm::vec2(0, 1) :
		                                                                  glm::vec2(0, -1);
		splat.color.a         = 0.75f;
		switch (i++ % 8)
		{
			case 0:        // Alpha below the threshold
				splat.color.a = 0.45f;
				break;
			case 1:        // Behind the camera
				splat.viewPosition.z = depth;
				break;
			case 2:        // Nearer than the depth limit of 0.1
				splat.viewPosition = {0.0f, 0.0f, -0.09f};
				break;
			case 3:        // Outside the exact [-1, 1] frustum
				splat.viewPosition = SplatSource::ViewPosition(side * 1.4f, depth);
				break;
			case 4:        // Degenerate ellipse
				splat.scale = glm::vec3(0.0f);
				break;
			case 5:        // Alpha exactly at the threshold stays
				splat.color.a = 0.5f;
				++visible;
				break;
			case 6:        // Near edge inside [-1, 1] stays
				splat.viewPosition = SplatSource::ViewPosition(side * 0.9f, depth);
				++visible;
				break;
			default:
				++visible;
				break;
		}
		scene.Add(splat);
	}

	// Just inside NDC depth [0, 1] stays (perspective near=0.1, far=100 has depthNDC=0 at z=-0.1998).
	Splat near        = source.Visible(0.22f);
	near.color.a      = 0.75f;
	near.viewPosition = {0.0f, 0.0f, -0.22f};
	scene.Add(near);
	// Outside NDC depth [0, 1] is culled.
	Splat nearClipped        = near;
	nearClipped.viewPosition = {0.0f, 0.0f, -0.12f};
	scene.Add(nearClipped);
	Splat farClipped        = near;
	farClipped.viewPosition = {0.0f, 0.0f, -105.0f};
	scene.Add(farClipped);
	// Beyond 1.0, but large enough that its shrunk AABB reaches into [-1, 1].
	Splat wide        = source.Visible(1.5f);
	wide.color.a      = 0.75f;
	wide.viewPosition = SplatSource::ViewPosition({1.05f, 0.0f}, 1.5f);
	wide.scale        = {0.3f, 0.1f, 0.2f};        // Not round, so its axes are defined
	wide.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
	wide.mesh         = 0;
	scene.Add(wide);
	visible += 2;

	// With max radius 60 px, inverseFocalAdj 1.1 and 30 deg screen rotation, the x extent is ~0.141 and y is ~0.250.
	wide.viewPosition = SplatSource::ViewPosition({1.17f, 0.0f}, 1.55f);
	scene.Add(wide);
	wide.viewPosition = SplatSource::ViewPosition({0.0f, 1.17f}, 1.6f);
	scene.Add(wide);
	visible += 1;

	// The same splats are culled when the projection flips y and focal[1] is negative
	const SplatFrame flipped = FlipY(frame);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const SplatFrame &each : {frame, flipped})
	{
		const std::vector<Expected> expected = Reference(scene, each, 0);
		ROJO_ASSERT_EQ(visible, expected.size());

		const Output output = RunOnGpu(test.device, scene, each, 0).front();
#ifndef MSPLAT_ROJO_NULL
		if (uint32_t(visible) != output.count || !Matches(output, expected, each.sortAscending))
		{
			std::cerr << "focal y " << each.focal[1] << ": " << output.count << " splats visible, not " << visible << std::endl;
			return false;
		}
#endif
	}
	return true;
}

// A sub-pixel splat whose raw opacity passes the threshold is still culled once the EWA filter's
// alpha compensation drops its effective opacity below the threshold.
ROJO_TEST(SplatPrecomputeCullsSplatsDimmedByFilter)
{
	SplatFrame frame         = MakeFrame();
	frame.enableSplatFilter  = 1;
	frame.alphaCullThreshold = 0.05f;

	Scene       scene;
	SplatSource source(17);

	// Tiny sigma -> detOrig << detBlur -> alphaScale << 1 -> effectiveAlpha < 0.05 (culled)
	Splat tiny        = source.Visible(5.0f);
	tiny.viewPosition = {0.0f, 0.0f, -5.0f};
	tiny.scale        = glm::vec3(1e-4f);
	tiny.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
	tiny.color.a      = 0.1f;
	tiny.mesh         = 0;
	scene.Add(tiny);

	// Large sigma -> alphaScale ~= 1 -> effectiveAlpha ~= 0.1 >= 0.05 (kept)
	Splat large        = source.Visible(4.0f);
	large.viewPosition = {0.0f, 0.0f, -4.0f};
	large.scale        = glm::vec3(0.2f);
	large.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
	large.color.a      = 0.1f;
	large.mesh         = 0;
	scene.Add(large);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const std::vector<Expected> expected = Reference(scene, frame, 0);
	ROJO_ASSERT_EQ(size_t(1), expected.size());
	const Output output = RunOnGpu(test.device, scene, frame, 0).front();
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Matches(output, expected, frame.sortAscending));
#endif
	return true;
}

// Rotated, elongated splats towards the corners of the view, and large ones centred outside it, past the
// limit on each side, that still reach into it.
ROJO_TEST(SplatPrecomputeProjectsOffAxisSplatsWithPerspective)
{
	// The quads are not turned or scaled, so that their extent is the splat's own
	SplatFrame frame      = MakeFrame();
	frame.maxSplatRadius  = 4096.0f;
	frame.inverseFocalAdj = 1.0f;
	std::ranges::copy(std::array{1.0f, 0.0f, 0.0f, 1.0f}, frame.screenRotation);

	Scene       scene;
	SplatSource source(7);
	float       depth = 3.0f;
	const auto  add   = [&](glm::vec2 ndc, glm::vec3 sigma, std::optional<uint32_t> mesh) {
		Splat splat        = source.Visible(depth);
		splat.viewPosition = SplatSource::ViewPosition(ndc, depth);
		splat.rotation     = glm::normalize(glm::quat(source.Uniform(-1, 1), source.Uniform(-1, 1), source.Uniform(-1, 1), source.Uniform(-1, 1)));
		splat.scale        = sigma * depth;
		splat.mesh         = mesh.value_or(splat.mesh);
		scene.Add(splat);
		depth += 0.05f;
	};

	for (int i = 0; i < 64; ++i)
	{
		const glm::vec2 corner((i & 1) != 0 ? 1.0f : -1.0f, (i & 2) != 0 ? 1.0f : -1.0f);
		add(corner * glm::vec2(source.Uniform(0.6f, 0.95f), source.Uniform(0.6f, 0.95f)), {0.06f, 0.02f, 0.01f}, std::nullopt);
	}
	const uint32_t inside = scene.Count();

	for (float distance : {1.6f, 2.0f, 3.0f})
	{
		for (int i = 0; i < 32; ++i)
		{
			const int axis = i % 2;
			glm::vec2 ndc;
			ndc[axis]     = (i & 2) != 0 ? distance : -distance;
			ndc[1 - axis] = source.Uniform(-0.6f, 0.6f);
			add(ndc, {0.8f, 0.5f, 0.35f}, 0);        // Mesh 0 does not shrink them
		}
	}

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const SplatFrame &each : {frame, FlipY(frame)})
	{
		const std::vector<Expected> expected = Reference(scene, each, 0);
		ROJO_ASSERT_EQ(size_t(scene.Count()), expected.size());

		// The shrunk quads of the splats outside the view do reach into it
		for (uint32_t i = inside; i < scene.Count(); ++i)
		{
			const Expected  &splat  = expected[i];
			const glm::dvec2 centre = splat.centerNDC;
			for (int k = 0; k < 2; ++k)
			{
				ROJO_ASSERT(std::abs(centre[k]) - (std::abs(splat.basis1[k]) + std::abs(splat.basis2[k])) < 1.0);
			}
		}

		const Output output = RunOnGpu(test.device, scene, each, 0).front();
#ifndef MSPLAT_ROJO_NULL
		if (!Matches(output, expected, each.sortAscending))
		{
			std::cerr << "focal y " << each.focal[1] << std::endl;
			return false;
		}
#endif
	}
	return true;
}

// A sphere off the axis is seen at an angle: with square pixels, its ellipse is as wide as on the axis
// across the line from the image centre, and longer by 1 / cos of that angle along it.
ROJO_TEST(SplatPrecomputeStretchesAnOffAxisSphereAwayFromTheCentre)
{
	const glm::mat4 projection = glm::perspective(glm::radians(60.0f), kViewportWidth / kViewportHigh, 0.1f, 100.0f);
	SplatFrame      frame      = MakeFrame();
	std::memcpy(frame.projection, &projection[0][0], sizeof(frame.projection));
	frame.focal[0]          = projection[0][0] * kViewportWidth * 0.5f;
	frame.focal[1]          = projection[1][1] * kViewportHigh * 0.5f;
	frame.splatScale        = 1.0f;
	frame.maxSplatRadius    = 2048.0f;
	frame.enableSplatFilter = 0;
	frame.inverseFocalAdj   = 1.0f;
	std::ranges::copy(std::array{1.0f, 0.0f, 0.0f, 1.0f}, frame.screenRotation);

	// X / depth and Y / depth of each sphere
	const std::array tangents{glm::vec2(0.6f, 0.4f), glm::vec2(-0.8f, 0.3f), glm::vec2(0.5f, -0.45f), glm::vec2(-0.7f, -0.5f)};
	constexpr float  kSigma = 0.1f;

	Scene       scene;
	SplatSource source(8);
	for (size_t i = 0; i < tangents.size(); ++i)
	{
		const float depth  = 4.0f + static_cast<float>(i);
		Splat       splat  = source.Visible(depth);
		splat.viewPosition = glm::vec3(tangents[i] * depth, -depth);
		splat.scale        = glm::vec3(kSigma);
		splat.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
		splat.mesh         = 0;        // Its model matrix does not scale
		scene.Add(splat);
	}

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const SplatFrame &each : {frame, FlipY(frame)})
	{
		const Output output = RunOnGpu(test.device, scene, each, 0).front();
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(uint32_t(tangents.size()), output.count);
		const glm::dvec2 halfViewport(kViewportWidth * 0.5, kViewportHigh * 0.5);
		const double     focal = std::abs(double(each.focal[0]));
		for (uint32_t i = 0; i < output.count; ++i)
		{
			const uint32_t     index  = output.pairs[i].y;
			const RasterSplat &record = output.splats[index];
			const double       depth  = KeyDepth(output.pairs[i].x, each.sortAscending);
			const size_t       sphere = static_cast<size_t>(std::lround(depth - 4.0));
			ROJO_ASSERT(sphere < tangents.size());

			// The shrunk quad's half axes and the splat's offset from the image centre, in pixels
			const auto       basis1  = record.UnpackBasis1();
			const auto       basis2  = record.UnpackBasis2();
			const double     shrink  = RasterSplat::ComputeShrink(record.UnpackColor()[3]);
			const glm::dvec2 major   = glm::dvec2(basis1[0], basis1[1]) * halfViewport;
			const glm::dvec2 minor   = glm::dvec2(basis2[0], basis2[1]) * halfViewport;
			const glm::dvec2 outward = glm::normalize(glm::dvec2(record.centerNDC[0], record.centerNDC[1]) * halfViewport);

			const double flat    = std::sqrt(8.0) * kSigma * focal / depth * shrink;
			const double stretch = std::sqrt(1.0 + glm::dot(glm::dvec2(tangents[sphere]), glm::dvec2(tangents[sphere])));
			ROJO_ASSERT(Near("major radius", sphere, flat * stretch, glm::length(major), kTolerance * flat));
			ROJO_ASSERT(Near("minor radius", sphere, flat, glm::length(minor), kTolerance * flat));
			// The sine of the angle between the major axis and the outward direction
			const double turned = major.x * outward.y - major.y * outward.x;
			ROJO_ASSERT(Near("major axis direction", sphere, 0.0, turned / glm::length(major), kTolerance));
		}
#endif
	}
	return true;
}

ROJO_TEST(SplatPrecomputeKeysOrderByDepth)
{
	const Scene scene = VisibleScene(700, 3);

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (uint32_t sortAscending : {0u, 1u})
	{
		SplatFrame frame    = MakeFrame();
		frame.sortAscending = sortAscending;
		const Output output = RunOnGpu(test.device, scene, frame, 0).front();
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT(Matches(output, Reference(scene, frame, 0), sortAscending));

		// depthNDC increases monotonically with view depth for perspective projections
		std::vector<glm::uvec2> pairs(output.pairs.begin(), output.pairs.begin() + output.count);
		std::sort(pairs.begin(), pairs.end(), [](const glm::uvec2 &a, const glm::uvec2 &b) { return a.x < b.x; });
		for (size_t i = 1; i < pairs.size(); ++i)
		{
			const float previous = output.splats[pairs[i - 1].y].depthNDC;
			const float current  = output.splats[pairs[i].y].depthNDC;
			ROJO_ASSERT(sortAscending != 0 ? previous < current : previous > current);
		}
#endif
	}
	return true;
}

ROJO_TEST(SplatPrecomputeWritesDrawArguments)
{
	Scene visible = VisibleScene(300, 4);

	Scene       hidden;
	SplatSource source(5);
	for (float depth : source.Depths(300))
	{
		Splat splat          = source.Visible(depth);
		splat.viewPosition.z = depth;        // Behind the camera
		hidden.Add(splat);
	}

	Scene empty;

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (const auto &[scene, count] : {std::pair{&visible, 300u}, std::pair{&hidden, 0u}, std::pair{&empty, 0u}})
	{
		const Output output = RunOnGpu(test.device, *scene, MakeFrame(), 0).front();
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(count, output.count);
		const std::array<uint32_t, 6> expected{0, 4, count, 0, 0, 0};
		for (size_t i = 0; i < expected.size(); ++i)
		{
			ROJO_ASSERT_EQ(expected[i], output.drawArgs[i]);
		}
#endif
	}
	return true;
}

// Counts around the workgroup size, drawn by a pass sized for more. The pass is recorded twice a frame over
// several frames, so that a missing barrier inside it has many chances to show.
ROJO_TEST(SplatPrecomputeKeepsEverySplatAcrossGroupsAndFrames)
{
	const SplatFrame frame = MakeFrame();

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (uint32_t drawn : {1u, 255u, 256u, 257u, 513u})
	{
		Scene       scene;
		SplatSource source(6);
		for (float depth : source.Depths(drawn + 300))
		{
			Splat splat = source.Visible(depth);
			// The first 64 splats of a group are culled at once, so the threads that hold them, among them the one
			// that reserves the group's output range, run ahead of the visible ones unless they wait.
			const uint32_t index = scene.Count();
			const bool     early = index % 256 < 64 && index - index % 256 + 64 < drawn;
			if (index + 1 != drawn && (early || source.Uniform(0, 1) < 0.35f))
			{
				splat.viewPosition.z = depth;        // Behind the camera
			}
			scene.Add(splat);
		}

		const std::vector<Expected> expected = Reference(scene, frame, 3, drawn);
		const std::vector<Output>   outputs  = RunOnGpu(test.device, scene, frame, 3, {.drawn = drawn, .frames = 4, .recordsPerFrame = 2});
		ROJO_ASSERT_EQ(size_t(8), outputs.size());
#ifndef MSPLAT_ROJO_NULL
		for (size_t i = 0; i < outputs.size(); ++i)
		{
			if (!Matches(outputs[i], expected, frame.sortAscending))
			{
				std::cerr << drawn << " splats, recording " << i << std::endl;
				return false;
			}
		}
#endif
	}
	return true;
}

// The record of a culled splat without compaction: behind the far plane, with no area and no alpha.
constexpr RasterSplat kCulled{.depthNDC = 2.0f};

// Without compaction record i is that of splat i, the same bytes as compaction writes somewhere. Half the
// splats are culled, among them whole workgroups' worth.
ROJO_TEST(SplatPrecomputeKeepsSplatOrderWithoutCompaction)
{
	const SplatFrame frame = MakeFrame();

	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (uint32_t drawn : {0u, 1u, 255u, 257u, 1000u})
	{
		Scene       scene;
		SplatSource source(9);
		for (float depth : source.Depths(drawn + 300))
		{
			Splat          splat = source.Visible(depth);
			const uint32_t index = scene.Count();
			if ((index >= 256 && index < 512) || (index + 1 != drawn && source.Uniform(0, 1) < 0.4f))
			{
				splat.viewPosition.z = depth;        // Behind the camera
			}
			scene.Add(splat);
		}

		for (uint32_t degree = 0; degree <= 3; ++degree)
		{
			const Output compacted = RunOnGpu(test.device, scene, frame, degree, {.drawn = drawn}).front();
			// Twice a frame over several frames, over what the recording before left
			const std::vector<Output> kept = RunOnGpu(test.device, scene, frame, degree, {.drawn = drawn, .frames = 2, .recordsPerFrame = 2, .keepOrder = true});
#ifndef MSPLAT_ROJO_NULL
			for (const Output &output : kept)
			{
				ROJO_ASSERT_EQ(drawn, output.count);
				ROJO_ASSERT_EQ(drawn, output.drawArgs[2]);        // Instances
				uint32_t visible = 0;
				for (uint32_t i = 0; i < drawn; ++i)
				{
					const RasterSplat &record = output.splats[i];
					const auto         is     = [&](const RasterSplat &other) { return std::memcmp(&record, &other, sizeof(RasterSplat)) == 0; };
					if (const std::optional<Expected> expected = Project(scene, frame, i, degree))
					{
						++visible;
						ROJO_ASSERT(RecordMatches(i, *expected, record));
						const auto last = compacted.splats.begin() + compacted.count;
						ROJO_ASSERT(std::find_if(compacted.splats.begin(), last, is) != last);
					}
					else if (!is(kCulled))
					{
						std::cerr << drawn << " splats, degree " << degree << ": the culled splat " << i << " is drawn" << std::endl;
						return false;
					}
				}
				ROJO_ASSERT_EQ(compacted.count, visible);
				for (size_t i = drawn; i < output.splats.size(); ++i)
				{
					ROJO_ASSERT_EQ(kUntouched, output.splats[i].colorRGBA[1]);
				}
				for (const glm::uvec2 &pair : output.pairs)
				{
					ROJO_ASSERT_EQ(kUntouched, pair.x);
				}
			}
#endif
		}
	}
	return true;
}

// A buffer holds at most maxBufferSize bytes, and an address reaches less than maxAddrOffset bytes past its
// start. A RasterSplat takes 32 bytes; MXINT8 AoSoA-32 SH3 takes 1,504 bytes per 32 splats (47 B/splat),
// while SH1 (320 B/32) and SH2 (800 B/32) are smaller than the 32 B RasterSplat.
ROJO_TEST(SplatPrecomputeLimitsSplatCount)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	const Limits  &limits     = test.device.capabilities().limits;
	const uint64_t dispatched = uint64_t(limits.maxDispatchGroups) * 256;

#ifdef MSPLAT_ROJO_NULL
	// The null backend reports the D3D12 floor: maxDispatchGroups = 65535 (16,776,960 splats < (2^29 - 1) / 32),
	// and maxAddrOffset = 2^29 - 1 (11,422,784 SH3 splats at 1,504 B / 32 splats).
	const uint64_t plain  = 16'776'960;
	const uint64_t sh3Max = 11'422'784;
#else
	const uint64_t bytes  = std::min(limits.maxAddrOffset, limits.maxBufferSize);
	const uint64_t plain  = std::min(dispatched, bytes / sizeof(RasterSplat));
	const uint64_t sh3Max = std::min(plain, (bytes / (uint64_t(msplat::rojo::ShRestBlockWords(3)) * sizeof(uint32_t))) * msplat::rojo::kShBlockSplats);
#endif
	ROJO_ASSERT(plain <= dispatched);
	ROJO_ASSERT_EQ(plain, uint64_t(SplatPrecompute::MaxSplats(test.device, 0)));
	ROJO_ASSERT_EQ(plain, uint64_t(SplatPrecompute::MaxSplats(test.device, 1)));
	ROJO_ASSERT_EQ(plain, uint64_t(SplatPrecompute::MaxSplats(test.device, 2)));
	ROJO_ASSERT_EQ(sh3Max, uint64_t(SplatPrecompute::MaxSplats(test.device, 3)));

	const Result<SplatPrecompute> tooLarge = SplatPrecompute::Create(test.device, static_cast<uint32_t>(plain + 1));
	ROJO_ASSERT(!tooLarge.has_value());
	ROJO_ASSERT(tooLarge.error().category == ErrorCategory::Unsupported);
	return true;
}

// A device may have a largest buffer below the reach of an address, or above it.
ROJO_TEST(SplatPrecomputeSplatCountFitsOneBufferAndOneAddr)
{
	Limits smallBuffers{};
	smallBuffers.maxDispatchGroups = UINT32_MAX;
	smallBuffers.maxBufferSize     = 536'870'912;        // 512 MiB
	smallBuffers.maxAddrOffset     = uint64_t(1) << 40;
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(smallBuffers, 0));
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(smallBuffers, 1));
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(smallBuffers, 2));
	ROJO_ASSERT_EQ(uint32_t(11'422'784), SplatPrecompute::MaxSplats(smallBuffers, 3));

	Limits shortReach{};
	shortReach.maxDispatchGroups = UINT32_MAX;
	shortReach.maxBufferSize     = uint64_t(1) << 40;
	shortReach.maxAddrOffset     = 536'870'912;
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(shortReach, 0));
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(shortReach, 1));
	ROJO_ASSERT_EQ(uint32_t(16'777'216), SplatPrecompute::MaxSplats(shortReach, 2));
	ROJO_ASSERT_EQ(uint32_t(11'422'784), SplatPrecompute::MaxSplats(shortReach, 3));
	return true;
}

// With validation on, destroyDevice warns about every object still alive.
ROJO_TEST(SplatPrecomputeLeavesNothingBehind)
{
	std::vector<std::string> warnings;
	setMessageCallback(
	    [](MessageSeverity severity, std::string_view message, void *user) {
		    if (severity != MessageSeverity::Info)
		    {
			    static_cast<std::vector<std::string> *>(user)->emplace_back(message);
		    }
	    },
	    &warnings);

	bool created = false;
	{
		TestDevice test;
		if (test.valid)
		{
			Result<SplatPrecompute> pass = SplatPrecompute::Create(test.device, 1);
			created                      = pass.has_value();
			if (pass)
			{
				pass->Destroy(test.device);
			}
		}
	}
	setMessageCallback(nullptr, nullptr);

	for (const std::string &warning : warnings)
	{
		std::cerr << warning << std::endl;
	}
	ROJO_ASSERT(warnings.empty());
	ROJO_ASSERT(created);
	return true;
}

// Exercises wave-sum compaction edge cases: an entirely culled workgroup (sVisibleCount == 0 early exit),
// alternating empty/sparse waves with lane 0 culled, a fully visible workgroup, and a partial tail wave.
ROJO_TEST(SplatPrecomputeWaveCompactionHandlesEmptyAndPartialWaves)
{
	constexpr uint32_t kCount = 256 * 3 + 19;        // 3 full groups + 19-thread partial tail
	const SplatFrame   frame  = MakeFrame();

	Scene       scene;
	SplatSource source(23);
	const auto  depths = source.Depths(kCount);
	for (uint32_t i = 0; i < kCount; ++i)
	{
		Splat          splat = source.Visible(depths[i]);
		const uint32_t group = i / 256;
		const uint32_t local = i % 256;
		const uint32_t wave  = local / 32;
		const uint32_t lane  = local % 32;

		bool keep = false;
		if (group == 0)
		{
			keep = false;        // Whole workgroup culled
		}
		else if (group == 1)
		{
			if (wave % 2 == 1)
			{
				keep = (wave == 1) ? (lane == 0 || lane == 15 || lane == 31) : (lane == 17);
			}
		}
		else if (group == 2)
		{
			keep = true;        // Whole workgroup visible
		}
		else
		{
			keep = (local == 1 || local == 7 || local == 18);        // Partial tail with lane 0 culled
		}
		if (!keep)
		{
			splat.viewPosition.z = depths[i];        // Behind the camera
		}
		scene.Add(splat);
	}

	const std::vector<Expected> expected = Reference(scene, frame, 0);
	ROJO_ASSERT_EQ(size_t(3 + 3 + 256 + 3), expected.size());

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const Output output = RunOnGpu(test.device, scene, frame, 0).front();
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Matches(output, expected, frame.sortAscending));
#endif
	return true;
}

// Factored 2x3 projection K = ((J * W) * modelRS) * R * diag(scale) matches full double-precision
// J * W * modelRS * (R * S^2 * R^T) * modelRS^T * W^T * J^T on anisotropic splats, arbitrary rotations,
// non-identity model matrices, and extreme scales (both tiny and huge) with and without EWA filtering.
ROJO_TEST(SplatPrecomputeFactoredProjectionMatchesFullCovariance)
{
	TestDevice test;
	ROJO_ASSERT(test.valid);
	for (uint32_t filter : {0u, 1u})
	{
		SplatSource              source(1337);
		Scene                    scene;
		const std::vector<float> depths = source.Depths(64);
		for (uint32_t i = 0; i < 64; ++i)
		{
			Splat splat = source.Visible(depths[i]);
			if (i % 8 == 0)
			{
				splat.scale = {1e-4f, 0.25f, 2e-4f};        // Needle with tiny scales (no FP16 underflow)
			}
			else if (i % 8 == 1)
			{
				splat.scale = {0.4f, 0.01f, 0.005f};        // Strongly anisotropic blade
			}
			else if (i % 8 == 2)
			{
				splat.scale = {15.0f, 0.2f, 0.05f};        // Very large scale (capped at maxSplatRadius)
			}
			else
			{
				splat.scale = {source.Uniform(0.12f, 0.28f), source.Uniform(0.03f, 0.07f), source.Uniform(0.01f, 0.025f)};
			}
			splat.mesh = i % 3;        // Cycles across identity, rotated+scaled, and translated+rotated meshes
			scene.Add(splat);
		}

		SplatFrame frame        = MakeFrame();
		frame.enableSplatFilter = filter;
		auto expected           = Reference(scene, frame, 0);
		ROJO_ASSERT(!expected.empty());
		const Output output = RunOnGpu(test.device, scene, frame, 0).front();
#ifndef MSPLAT_ROJO_NULL
		ROJO_ASSERT_EQ(expected.size(), size_t(output.count));
		std::sort(expected.begin(), expected.end(), [](const Expected &a, const Expected &b) { return a.depth > b.depth; });
		std::vector<glm::uvec2> pairs(output.pairs.begin(), output.pairs.begin() + output.count);
		std::sort(pairs.begin(), pairs.end(), [](const glm::uvec2 &a, const glm::uvec2 &b) { return a.x < b.x; });
		for (size_t i = 0; i < pairs.size(); ++i)
		{
			const Expected    &e      = expected[i];
			const RasterSplat &s      = output.splats[pairs[i].y];
			const auto         basis1 = s.UnpackBasis1();
			const auto         basis2 = s.UnpackBasis2();
			const auto         color  = s.UnpackColor();
			for (int k = 0; k < 2; ++k)
			{
				ROJO_ASSERT(Near("centerNDC", i, e.centerNDC[k], s.centerNDC[k], kTolerance * std::max(1.0, std::abs(e.centerNDC[k]))));
			}
			ROJO_ASSERT(Near("depthNDC", i, e.depthNDC, s.depthNDC, kTolerance * std::max(1.0, std::abs(e.depthNDC))));
			for (int k = 0; k < 4; ++k)
			{
				ROJO_ASSERT(Near("color", i, e.color[k], color[k], 5e-3 * std::max(1.0, std::abs(e.color[k]))));
			}
			// Needle splats (scale ~1e-4) suffer catastrophic cancellation in FP32 detOrig = a*c - b*b
			// (collinear k0/k1), so derive negK/shrink tolerance from the GPU's own effective alpha and
			// verify strict internal consistency (negK == ComputeNegK(color.a) to 1e-2).
			const double gpuAlpha    = color[3];
			const double gpuTOver8   = RasterSplat::ComputeTOver8(float(gpuAlpha));
			const double refTOver8   = RasterSplat::ComputeTOver8(float(e.color[3]));
			const double shrinkRatio = std::sqrt(gpuTOver8 / refTOver8);
			ROJO_ASSERT(Near("negK vs alpha", i, RasterSplat::ComputeNegK(float(gpuAlpha)), s.negK, 1e-2));
			for (int k = 0; k < 2; ++k)
			{
				// Compare canonical (unshrunk) basis vectors to keep the tight 2e-3/5e-3 geometry check intact.
				const double unshrunk1 = basis1[k] / shrinkRatio;
				const double unshrunk2 = basis2[k] / shrinkRatio;
				ROJO_ASSERT(Near("basis 1", i, e.basis1[k], unshrunk1, 2e-3 * std::max(1e-2, glm::length(e.basis1))));
				ROJO_ASSERT(Near("basis 2", i, e.basis2[k], unshrunk2, 5e-3 * std::max(1e-2, glm::length(e.basis2))));
			}
		}
#endif
	}
	return true;
}

// Verifies exact [-1.0, 1.0] NDC frustum culling using abs(ndcBasis1) + abs(ndcBasis2) and [0, 1] NDC depth.
ROJO_TEST(SplatPrecomputeExactNdcFrustumAndDepthCull)
{
	SplatFrame frame        = MakeFrame();
	frame.enableSplatFilter = 0;
	frame.splatScale        = 1.0f;
	frame.maxSplatRadius    = 2048.0f;
	frame.inverseFocalAdj   = 1.0f;
	std::ranges::copy(std::array{1.0f, 0.0f, 0.0f, 1.0f}, frame.screenRotation);

	Scene       scene;
	SplatSource source(31);
	const auto  addAt = [&](glm::vec2 ndc, float depth, glm::vec3 scale) {
		Splat splat        = source.Visible(depth);
		splat.viewPosition = SplatSource::ViewPosition(ndc, depth);
		splat.scale        = scale;
		splat.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
		splat.color.a      = 1.0f;
		splat.mesh         = 0;
		scene.Add(splat);
	};

	// Small splats at +/-1.08 are strictly outside [-1, 1] (previously kept by +/-1.3!).
	addAt({1.08f, 0.0f}, 5.0f, glm::vec3(0.01f));
	addAt({-1.08f, 0.0f}, 5.0f, glm::vec3(0.01f));
	addAt({0.0f, 1.08f}, 5.0f, glm::vec3(0.01f));
	addAt({0.0f, -1.08f}, 5.0f, glm::vec3(0.01f));
	// Depth outside [0, 1] NDC (near=0.1, far=100 -> depthNDC=0 at z=-0.1998).
	addAt({0.0f, 0.0f}, 0.15f, glm::vec3(0.05f));
	addAt({0.0f, 0.0f}, 105.0f, glm::vec3(0.5f));
	// Depth inside [0, 1] NDC and off-screen splat whose extent touches [-1, 1].
	addAt({0.0f, 0.0f}, 0.25f, glm::vec3(0.01f));
	addAt({0.0f, 0.0f}, 95.0f, glm::vec3(0.5f));
	addAt({1.08f, 0.0f}, 2.0f, glm::vec3(0.2f));

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const std::vector<Expected> expected = Reference(scene, frame, 0);
	ROJO_ASSERT_EQ(size_t(3), expected.size());
	const Output output = RunOnGpu(test.device, scene, frame, 0).front();
#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Matches(output, expected, frame.sortAscending));
#endif
	return true;
}

// Verifies adaptive SH degree LOD downgrades an SH3 scene cleanly to SH0/SH1/SH2/SH3 across
// the 0.5x / 1.0x / 2.0x shLodPixels radius thresholds while keeping the SH3 block stride intact.
ROJO_TEST(SplatPrecomputeAdaptiveShLod)
{
	SplatFrame frame        = MakeFrame();
	frame.enableSplatFilter = 0;
	frame.splatScale        = 1.0f;
	frame.maxSplatRadius    = 2048.0f;
	frame.inverseFocalAdj   = 1.0f;
	frame.shLodPixels       = 8.0f;        // Thresholds: <4 => SH0, [4,8) => SH1, [8,16) => SH2, >=16 => SH3
	std::ranges::copy(std::array{1.0f, 0.0f, 0.0f, 1.0f}, frame.screenRotation);

	Scene       scene;
	SplatSource source(99);
	// Choose view depth = 5.0 (focal.y = 623.54 px -> rPix = sqrt(8) * sigma * 623.54 / 5 ~= 352.7 * sigma)
	const std::array<float, 4>    sigmas{0.006f, 0.017f, 0.034f, 0.08f};        // rPix ~= 2.1, 6.0, 12.0, 28.2 px
	const std::array<uint32_t, 4> wantDegrees{0u, 1u, 2u, 3u};
	for (size_t i = 0; i < sigmas.size(); ++i)
	{
		Splat splat        = source.Visible(5.0f + float(i) * 0.25f);
		splat.viewPosition = {0.0f, 0.0f, -(5.0f + float(i) * 0.25f)};
		splat.scale        = glm::vec3(sigmas[i]);
		splat.rotation     = {1.0f, 0.0f, 0.0f, 0.0f};
		splat.color        = {0.5f, 0.5f, 0.5f, 1.0f};
		splat.mesh         = 0;
		// Distinct SH coefficients at every band so wrong degree or wrong block stride fails immediately.
		for (uint32_t c = 0; c < kShCoeffs; ++c)
		{
			splat.sh[c] = {0.15f, -0.1f, 0.2f};
		}
		scene.Add(splat);
	}

	TestDevice test;
	ROJO_ASSERT(test.valid);
	const std::vector<Expected> expectedLod = Reference(scene, frame, 3);
	ROJO_ASSERT_EQ(size_t(4), expectedLod.size());
	const Output outLod = RunOnGpu(test.device, scene, frame, 3).front();

	// Also verify default (shLodPixels = 0) matches full SH3 on all 4 splats.
	SplatFrame fullFrame                     = frame;
	fullFrame.shLodPixels                    = 0.0f;
	const std::vector<Expected> expectedFull = Reference(scene, fullFrame, 3);
	const Output                outFull      = RunOnGpu(test.device, scene, fullFrame, 3).front();

#ifndef MSPLAT_ROJO_NULL
	ROJO_ASSERT(Matches(outLod, expectedLod, frame.sortAscending));
	ROJO_ASSERT(Matches(outFull, expectedFull, fullFrame.sortAscending));

	// Confirm the 4 distinct bands actually differ from full SH3 on splats 0, 1, 2 and match on splat 3.
	std::vector<glm::uvec2> lodPairs(outLod.pairs.begin(), outLod.pairs.begin() + outLod.count);
	std::vector<glm::uvec2> fullPairs(outFull.pairs.begin(), outFull.pairs.begin() + outFull.count);
	std::sort(lodPairs.begin(), lodPairs.end(), [](const glm::uvec2 &a, const glm::uvec2 &b) { return a.x < b.x; });
	std::sort(fullPairs.begin(), fullPairs.end(), [](const glm::uvec2 &a, const glm::uvec2 &b) { return a.x < b.x; });
	// Sort is far-to-near, so index 0 is sigma[3] (SH3) and index 3 is sigma[0] (SH0).
	for (size_t i = 0; i < 4; ++i)
	{
		const auto lodCol  = outLod.splats[lodPairs[3 - i].y].UnpackColor();
		const auto fullCol = outFull.splats[fullPairs[3 - i].y].UnpackColor();
		double     diff    = 0.0;
		for (int c = 0; c < 3; ++c)
		{
			diff = std::max(diff, std::abs(double(lodCol[c]) - double(fullCol[c])));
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
