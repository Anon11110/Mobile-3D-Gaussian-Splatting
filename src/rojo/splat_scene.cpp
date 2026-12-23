#include "splat_scene.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <format>
#include <msplat/engine/splat/splat_loader.h>
#include <msplat/engine/splat/splat_math.h>
#include <span>
#include <string>
#include <string_view>

namespace msplat::rojo
{

using namespace rojoRHI;

namespace
{

// Per splat: red, green and blue halves of 15 coefficients, and 3 halves of padding.
constexpr uint32_t kShCoeffsPerChannel = 15;
constexpr uint32_t kShWordsPerSplat    = 24;

// FloatToHalf and PackHalf2x16 give what those of src/engine/scene/scene.cpp give, which keeps them to
// itself. They round towards zero, and give a signed zero below the normal range of a half.
uint16_t FloatToHalf(float value)
{
	uint32_t f;
	std::memcpy(&f, &value, sizeof(f));

	uint32_t sign = (f >> 31) & 1;
	int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFF) - 127;
	uint32_t mant = f & 0x7FFFFF;

	if (exp > 15)
	{
		return static_cast<uint16_t>((sign << 15) | 0x7BFF);        // Max finite half
	}
	if (exp < -14)
	{
		return static_cast<uint16_t>(sign << 15);
	}

	return static_cast<uint16_t>((sign << 15) | ((exp + 15) << 10) | (mant >> 13));
}

// Low 16 bits = half(a), high 16 bits = half(b)
uint32_t PackHalf2x16(float a, float b)
{
	return static_cast<uint32_t>(FloatToHalf(a)) | (static_cast<uint32_t>(FloatToHalf(b)) << 16);
}

// The file holds all red coefficients, then green, then blue; the shader wants them by coefficient. Without
// coefficients the words are zero.
void PackSh(const engine::SplatSoA &splats, std::vector<uint32_t> &words)
{
	const uint32_t perSplat   = splats.shCoeffsPerSplat;
	const uint32_t perChannel = perSplat / 3;

	for (uint32_t splat = 0; splat < splats.numSplats; ++splat)
	{
		const size_t base = size_t(splat) * perSplat;
		uint16_t     halves[kShWordsPerSplat * 2]{};
		for (uint32_t i = 0; i < kShCoeffsPerChannel && i < perChannel; ++i)
		{
			for (uint32_t channel = 0; channel < 3; ++channel)
			{
				halves[i * 3 + channel] = FloatToHalf(splats.fRest[base + channel * perChannel + i]);
			}
		}
		for (uint32_t word = 0; word < kShWordsPerSplat; ++word)
		{
			words.push_back(static_cast<uint32_t>(halves[word * 2]) | (static_cast<uint32_t>(halves[word * 2 + 1]) << 16));
		}
	}
}

}        // namespace

PackedSplats PackSplats(std::span<const SplatModel> models)
{
	size_t count = 0;
	bool   hasSh = false;
	for (const SplatModel &model : models)
	{
		count += model.splats->numSplats;
		hasSh = hasSh || model.splats->shCoeffsPerSplat > 0;
	}

	PackedSplats packed;
	packed.positions.reserve(count * 4);
	packed.covariances.reserve(count * 8);
	packed.colors.reserve(count * 2);
	packed.shRest.reserve(hasSh ? count * kShWordsPerSplat : 0);
	packed.meshIndices.reserve(count);
	packed.modelMatrices.reserve(models.size() * 16);

	for (uint32_t mesh = 0; mesh < models.size(); ++mesh)
	{
		const engine::SplatSoA &splats = *models[mesh].splats;
		const float *const      matrix = &models[mesh].matrix[0][0];
		packed.modelMatrices.insert(packed.modelMatrices.end(), matrix, matrix + 16);
		packed.meshIndices.insert(packed.meshIndices.end(), splats.numSplats, mesh);

		for (uint32_t i = 0; i < splats.numSplats; ++i)
		{
			packed.positions.insert(packed.positions.end(), {splats.posX[i], splats.posY[i], splats.posZ[i], 0.0f});

			const math::vec3 scale = engine::TransformScale({splats.scaleX[i], splats.scaleY[i], splats.scaleZ[i]});
			// The file's rot_0 to rot_3 are (w, x, y, z)
			const math::vec4 rotation = math::Normalize(math::vec4(splats.rotY[i], splats.rotZ[i], splats.rotW[i], splats.rotX[i]));
			float            covariance[6];
			engine::ComputeCovariance3D(scale, rotation, covariance);
			packed.covariances.insert(packed.covariances.end(), {covariance[0], covariance[1], covariance[2], 0.0f, covariance[3], covariance[4], covariance[5], 0.0f});

			const math::vec3 rgb = engine::ComputeSHDegree0Color(splats.fDc0[i], splats.fDc1[i], splats.fDc2[i]);
			packed.colors.push_back(PackHalf2x16(rgb.x, rgb.y));
			packed.colors.push_back(PackHalf2x16(rgb.z, engine::TransformOpacity(splats.opacity[i])));
		}

		if (hasSh)
		{
			PackSh(splats, packed.shRest);
		}
	}
	return packed;
}

PackedSplats PackSplats(const engine::SplatSoA &splats, const math::mat4 &model)
{
	const SplatModel one{&splats, model};
	return PackSplats(std::span(&one, 1));
}

void ConvertAxes(engine::SplatSoA &splats)
{
	// Mirrors the z axis. rot_1 and rot_2 are the quaternion's x and y.
	for (uint32_t i = 0; i < splats.numSplats; ++i)
	{
		splats.posZ[i] = -splats.posZ[i];
		splats.rotY[i] = -splats.rotY[i];
		splats.rotZ[i] = -splats.rotZ[i];
	}
}

Result<std::shared_ptr<engine::SplatSoA>> LoadSplats(const std::filesystem::path &path)
{
	const auto fail = [&](std::string_view reason) {
		// path.string() throws on Windows for a name outside the ANSI code page; u8string() does not
		const std::u8string utf8 = path.u8string();
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("cannot load {}: {}", std::string(utf8.begin(), utf8.end()), reason)});
	};

	std::shared_ptr<engine::SplatSoA> splats;
	try
	{
		engine::SplatLoader loader;
		splats = loader.Load(path).get();
	}
	catch (const std::exception &exception)
	{
		return fail(exception.what());
	}
	ConvertAxes(*splats);
	return splats;
}

Result<SplatScene> SplatScene::Create(Device &device, const engine::SplatSoA &splats, const math::mat4 &model)
{
	const SplatModel one{&splats, model};
	return Create(device, std::span(&one, 1));
}

Result<SplatScene> SplatScene::Create(Device &device, std::span<const SplatModel> models)
{
	uint64_t count    = 0;
	uint32_t shDegree = 0;
	for (const SplatModel &model : models)
	{
		if (model.splats->empty())
		{
			return std::unexpected(Error{ErrorCategory::Unsupported, "splat scene: there are no splats"});
		}
		count += model.splats->numSplats;
		shDegree = std::max(shDegree, model.splats->shDegree);
	}
	const uint32_t limit = SplatPrecompute::MaxSplats(device, shDegree);
	if (count > limit)
	{
		return std::unexpected(Error{ErrorCategory::Unsupported, std::format("splat scene: {} splats exceed the device's limit of {} at SH degree {}", count, limit, shDegree)});
	}

	const PackedSplats packed = PackSplats(models);

	SplatScene scene;
	scene.m_inputs.count    = static_cast<uint32_t>(count);
	scene.m_inputs.shDegree = shDegree;
	scene.m_modelMatrices   = packed.modelMatrices;
	scene.m_positions.resize(count);
	uint32_t first = 0;
	for (uint32_t i = 0; i < models.size(); ++i)
	{
		scene.m_firstSplat.push_back(first);
		scene.SetMatrix(i, *models[i].splats, models[i].matrix);
		first += models[i].splats->numSplats;
	}

	struct Upload
	{
		Addr                      &address;
		std::span<const std::byte> bytes;
		const char                *label;
	};
	const std::array uploads{
	    Upload{scene.m_inputs.positions, std::as_bytes(std::span(packed.positions)), "splat positions"},
	    Upload{scene.m_inputs.covariances, std::as_bytes(std::span(packed.covariances)), "splat covariances"},
	    Upload{scene.m_inputs.colors, std::as_bytes(std::span(packed.colors)), "splat colours"},
	    Upload{scene.m_inputs.shRest, std::as_bytes(std::span(packed.shRest)), "splat SH"},
	    Upload{scene.m_inputs.meshIndices, std::as_bytes(std::span(packed.meshIndices)), "splat mesh indices"},
	};
	for (size_t i = 0; i < uploads.size(); ++i)
	{
		// Without SH coefficients there is no SH buffer, and its address stays null
		if (uploads[i].bytes.empty())
		{
			continue;
		}
		Result<Buffer> buffer = device.createBuffer({.size = uploads[i].bytes.size(), .label = uploads[i].label}, uploads[i].bytes);
		if (!buffer)
		{
			scene.Destroy(device);
			return std::unexpected(buffer.error());
		}
		scene.m_buffers[i] = *buffer;
		uploads[i].address = device.address(*buffer);
	}
	return scene;
}

SplatInputs SplatScene::Inputs(CommandList &list) const
{
	SplatInputs inputs = m_inputs;
	if (!m_modelMatrices.empty())
	{
		inputs.modelMatrices = list.uploadFrameData(std::as_bytes(std::span(m_modelMatrices)));
	}
	return inputs;
}

void SplatScene::SetMatrix(uint32_t model, const engine::SplatSoA &splats, const math::mat4 &matrix)
{
	std::memcpy(&m_modelMatrices[size_t(model) * 16], &matrix[0][0], 16 * sizeof(float));
	const uint32_t first = m_firstSplat[model];
	for (uint32_t i = 0; i < splats.numSplats; ++i)
	{
		const math::vec3 world(matrix * math::vec4(splats.posX[i], splats.posY[i], splats.posZ[i], 1.0f));
		const bool       finite = std::isfinite(world.x) && std::isfinite(world.y) && std::isfinite(world.z);
		m_positions[first + i]  = finite ? world : math::vec3(0.0f);
	}
}

void SplatScene::Destroy(Device &device)
{
	for (Buffer buffer : m_buffers)
	{
		if (buffer.bits != 0)
		{
			device.destroy(buffer);
		}
	}
}

}        // namespace msplat::rojo
