#include "options.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <format>
#include <optional>
#include <system_error>
#include <utility>

namespace msplat::rojo::renderer
{

namespace
{

// The largest texture side any backend takes
constexpr uint32_t kMaxSide = 16384;

// Digits only, from 1 to `limit`.
std::optional<uint32_t> ParseCount(std::string_view text, uint32_t limit)
{
	uint32_t          value  = 0;
	const char *const end    = text.data() + text.size();
	const auto [last, error] = std::from_chars(text.data(), end, value);
	if (error != std::errc{} || last != end || value == 0 || value > limit)
	{
		return std::nullopt;
	}
	return value;
}

std::optional<float> ParseNumber(const std::string &text)
{
	char       *end   = nullptr;
	const float value = std::strtof(text.c_str(), &end);
	if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value))
	{
		return std::nullopt;
	}
	return value;
}

std::optional<SplatTechnique> ParseTechnique(std::string_view text)
{
	if (text == "hardware")
	{
		return SplatTechnique::Hardware;
	}
	if (text == "transmittance")
	{
		return SplatTechnique::TransmittanceCulling;
	}
	if (text == "compute")
	{
		return SplatTechnique::ComputeRaster;
	}
	return std::nullopt;
}

std::optional<SortDevice> ParseSort(std::string_view text)
{
	if (text == "gpu")
	{
		return SortDevice::Gpu;
	}
	if (text == "cpu")
	{
		return SortDevice::Cpu;
	}
	return std::nullopt;
}

std::optional<RadixSorter::SortMethod> ParseSortMethod(std::string_view text)
{
	if (text == "prescan")
	{
		return RadixSorter::SortMethod::Prescan;
	}
	if (text == "integrated")
	{
		return RadixSorter::SortMethod::IntegratedScan;
	}
	return std::nullopt;
}

std::optional<RadixSorter::ShaderVariant> ParseSortVariant(std::string_view text)
{
	if (text == "portable")
	{
		return RadixSorter::ShaderVariant::Portable;
	}
	if (text == "subgroup")
	{
		return RadixSorter::ShaderVariant::SubgroupOptimized;
	}
	return std::nullopt;
}

std::optional<MobilePpwPreset> ParsePpwPreset(std::string_view text)
{
	if (text == "ultra")
	{
		return MobilePpwPreset::Ultra;
	}
	if (text == "balanced")
	{
		return MobilePpwPreset::Balanced;
	}
	if (text == "eco")
	{
		return MobilePpwPreset::Eco;
	}
	if (text == "max-ppw")
	{
		return MobilePpwPreset::MaxPpw;
	}
	if (text == "auto")
	{
		return MobilePpwPreset::AutoBudget;
	}
	return std::nullopt;
}

void ApplyPresetTuning(SplatSettings &splats, MobilePpwPreset preset)
{
	const MobilePpwTuning tuning = TuningForPreset(preset);
	splats.foveationEnabled      = tuning.foveationEnabled;
	if (tuning.foveationEnabled)
	{
		splats.foveaInnerRadius = tuning.foveaInnerRadius;
		splats.foveaOuterRadius = tuning.foveaOuterRadius;
	}
	splats.shLodPixels        = tuning.shLodPixels;
	splats.ellipseTightness   = tuning.ellipseTightness;
	splats.transmittanceStop  = tuning.transmittanceStop;
	splats.alphaCullThreshold = tuning.alphaCullThreshold;
}

bool ParseFoveation(std::string_view text, Options &options)
{
	const size_t comma = text.find(',');
	if (comma == std::string_view::npos || text.find(',', comma + 1) != std::string_view::npos)
	{
		return false;
	}
	const std::optional<float> inner = ParseNumber(std::string(text.substr(0, comma)));
	const std::optional<float> outer = ParseNumber(std::string(text.substr(comma + 1)));
	if (!inner || !outer || *inner < 0.0f || *outer <= *inner || *outer > 2.5f)
	{
		return false;
	}
	options.splats.foveationEnabled = true;
	options.splats.foveaInnerRadius = *inner;
	options.splats.foveaOuterRadius = *outer;
	options.splats.ppwPreset        = MobilePpwPreset::Custom;
	return true;
}

bool ParseCamera(std::string_view text, Options &options)
{
	std::array<float, 6> values{};
	if (std::ranges::count(text, ',') != values.size() - 1)
	{
		return false;
	}
	for (float &value : values)
	{
		const size_t               comma  = text.find(',');
		const std::optional<float> number = ParseNumber(std::string(text.substr(0, comma)));
		if (!number)
		{
			return false;
		}
		value = *number;
		text.remove_prefix(comma == std::string_view::npos ? text.size() : comma + 1);
	}
	options.cameraPosition = {values[0], values[1], values[2]};
	options.cameraTarget   = {values[3], values[4], values[5]};
	// A camera at its target looks nowhere
	return options.cameraPosition != options.cameraTarget;
}

bool ParseSize(std::string_view text, Options &options)
{
	const size_t separator = text.find('x');
	if (separator == std::string_view::npos)
	{
		return false;
	}
	const std::optional<uint32_t> width  = ParseCount(text.substr(0, separator), kMaxSide);
	const std::optional<uint32_t> height = ParseCount(text.substr(separator + 1), kMaxSide);
	if (!width || !height)
	{
		return false;
	}
	options.size = {*width, *height};
	return true;
}

}        // namespace

std::expected<Options, std::string> ParseOptions(std::span<const char *const> arguments)
{
	Options options;
	for (size_t i = 0; i < arguments.size(); ++i)
	{
		const std::string_view name = arguments[i];
		if (name == "--help")
		{
			options.help = true;
			return options;
		}
		if (name == "--timings")
		{
			options.timings = true;
			continue;
		}
		if (name == "--async")
		{
			options.splats.asyncCompute = true;
			continue;
		}
		if (name == "--orbit")
		{
			options.orbit = true;
			continue;
		}
		if (name == "--ui")
		{
			options.ui = true;
			continue;
		}
		if (name == "--no-ui")
		{
			options.noUi = true;
			continue;
		}
		if (name == "--no-foveation")
		{
			options.splats.foveationEnabled = false;
			if (options.splats.ppwPreset != MobilePpwPreset::Ultra)
			{
				options.splats.ppwPreset = MobilePpwPreset::Custom;
			}
			continue;
		}
		if (name == "--foveation-vis")
		{
			options.splats.foveationVis = true;
			continue;
		}
		if (name == "--hdr-compute-output")
		{
			options.splats.hdrComputeOutput = true;
			continue;
		}
		if (name == "--demo-occluder")
		{
			options.splats.demoOccluder = true;
			continue;
		}
		if (name != "--scene" && name != "--camera" && name != "--size" && name != "--frames" && name != "--capture" &&
		    name != "--technique" && name != "--chunks" && name != "--saturation-threshold" && name != "--sh-lod-px" &&
		    name != "--ppw-preset" && name != "--target-ms" && name != "--foveation" && name != "--ellipse-tightness" &&
		    name != "--stop-transmittance" && name != "--alpha-cull" &&
		    name != "--sort" && name != "--sort-method" && name != "--sort-variant")
		{
			return std::unexpected(std::format("unknown option {}", name));
		}

		const std::string_view value = i + 1 < arguments.size() ? arguments[++i] : "";
		if (value.empty() || value.starts_with("--"))
		{
			return std::unexpected(std::format("{} needs a value", name));
		}

		bool valid = true;
		if (name == "--scene")
		{
			if (!std::exchange(options.sceneGiven, true))
			{
				options.scenes.clear();        // The default
			}
			options.scenes.emplace_back(value);
		}
		else if (name == "--capture")
		{
			options.capture = value;
		}
		else if (name == "--camera")
		{
			valid = ParseCamera(value, options);
		}
		else if (name == "--size")
		{
			valid = ParseSize(value, options);
		}
		else if (name == "--technique")
		{
			const std::optional<SplatTechnique> technique = ParseTechnique(value);
			valid                                         = technique.has_value();
			options.splats.technique                      = technique.value_or(SplatTechnique::Hardware);
		}
		else if (name == "--sort")
		{
			const std::optional<SortDevice> sort = ParseSort(value);
			valid                                = sort.has_value();
			options.splats.sort                  = sort.value_or(SortDevice::Gpu);
		}
		else if (name == "--sort-method")
		{
			const std::optional<RadixSorter::SortMethod> method = ParseSortMethod(value);
			valid                                               = method.has_value();
			options.splats.sortMethod                           = method.value_or(RadixSorter::SortMethod::Prescan);
		}
		else if (name == "--sort-variant")
		{
			const std::optional<RadixSorter::ShaderVariant> variant = ParseSortVariant(value);
			valid                                                   = variant.has_value();
			options.splats.sortVariant                              = variant.value_or(RadixSorter::ShaderVariant::Portable);
		}
		else if (name == "--chunks")
		{
			const std::optional<uint32_t> chunks    = ParseCount(value, TransmittanceRaster::kMaxChunks);
			valid                                   = chunks.has_value();
			options.splats.transmittance.chunkCount = chunks.value_or(0);
		}
		else if (name == "--saturation-threshold")
		{
			const std::optional<float> threshold             = ParseNumber(std::string(value));
			valid                                            = threshold && *threshold >= kMinSaturationThreshold && *threshold <= kMaxSaturationThreshold;
			options.splats.transmittance.saturationThreshold = threshold.value_or(0.0f);
		}
		else if (name == "--sh-lod-px")
		{
			const std::optional<float> pixels = ParseNumber(std::string(value));
			valid                             = pixels && *pixels >= 0.0f && *pixels <= 64.0f;
			if (valid)
			{
				options.splats.shLodPixels = *pixels;
				if (*pixels > 0.0f || options.splats.ppwPreset != MobilePpwPreset::Ultra)
				{
					options.splats.ppwPreset = MobilePpwPreset::Custom;
				}
			}
		}
		else if (name == "--ppw-preset")
		{
			const std::optional<MobilePpwPreset> preset = ParsePpwPreset(value);
			valid                                       = preset.has_value();
			if (valid)
			{
				options.splats.ppwPreset = *preset;
				if (*preset != MobilePpwPreset::AutoBudget)
				{
					ApplyPresetTuning(options.splats, *preset);
				}
			}
		}
		else if (name == "--target-ms")
		{
			const std::optional<float> targetMs = ParseNumber(std::string(value));
			valid                               = targetMs && *targetMs >= 0.5f && *targetMs <= 1000.0f;
			if (valid)
			{
				options.splats.targetFrameMs = *targetMs;
				options.splats.ppwPreset     = MobilePpwPreset::AutoBudget;
			}
		}
		else if (name == "--foveation")
		{
			valid = ParseFoveation(value, options);
		}
		else if (name == "--ellipse-tightness")
		{
			const std::optional<float> tightness = ParseNumber(std::string(value));
			valid                                = tightness && *tightness >= 0.2f && *tightness <= 2.0f;
			if (valid)
			{
				options.splats.ellipseTightness = *tightness;
				options.splats.ppwPreset        = MobilePpwPreset::Custom;
			}
		}
		else if (name == "--stop-transmittance")
		{
			const std::optional<float> stop = ParseNumber(std::string(value));
			valid                           = stop && *stop >= 0.0001f && *stop <= 0.5f;
			if (valid)
			{
				options.splats.transmittanceStop = *stop;
				options.splats.ppwPreset         = MobilePpwPreset::Custom;
			}
		}
		else if (name == "--alpha-cull")
		{
			const std::optional<float> alpha = ParseNumber(std::string(value));
			valid                            = alpha && *alpha >= 0.0001f && *alpha <= 0.5f;
			if (valid)
			{
				options.splats.alphaCullThreshold = *alpha;
				options.splats.ppwPreset          = MobilePpwPreset::Custom;
			}
		}
		else
		{
			// A capture may draw one frame more than it was asked for
			const std::optional<uint32_t> frames = ParseCount(value, UINT32_MAX - 1);
			valid                                = frames.has_value();
			options.frames                       = frames.value_or(0);
		}
		if (!valid)
		{
			return std::unexpected(std::format("{} cannot be '{}'", name, value));
		}
	}
	if (options.ui && options.noUi)
	{
		return std::unexpected("--ui and --no-ui contradict each other");
	}
	if (options.ui && options.capture.empty())
	{
		return std::unexpected("--ui needs --capture; a window shows the panel without it");
	}
	// Found now rather than after the scene is loaded and rendered
	std::error_code             ignored;
	const std::filesystem::path directory = options.capture.parent_path();
	if (!directory.empty() && !std::filesystem::is_directory(directory, ignored))
	{
		return std::unexpected(std::format("--capture cannot be '{}': its directory does not exist", options.capture.string()));
	}
	return options;
}

}        // namespace msplat::rojo::renderer
