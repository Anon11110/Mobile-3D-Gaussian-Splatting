#pragma once

namespace msplat::rojo::renderer
{

// Whether this is the Android build, for the few places where it differs from the desktop.
#if defined(__ANDROID__)
inline constexpr bool kAndroid = true;
#else
inline constexpr bool kAndroid = false;
#endif

}        // namespace msplat::rojo::renderer
