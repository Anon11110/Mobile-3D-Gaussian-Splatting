# AGENTS.md

Guide for coding agents working in this repository.

A real-time 3D Gaussian Splatting renderer in C++20 for macOS (Metal) and Windows (D3D12). Linux is not
supported and not planned. Android is in progress: it cross-builds with the NDK and runs tests and captures on an
emulator, with no window yet (see the Android section of the integration plan). iOS is not implemented. [README.md](README.md) describes the rendering techniques.

## Direction: RojoRHI only

[RojoRHI](https://github.com/AmanThuL/rojo-rhi), the submodule `rojo-rhi/` pinned at v1.4.0, is the only
graphics backend. The in-house rendering hardware interface and the renderer built on it were removed; they
are kept on the branch `archive/in-house-rhi`. Status, test results and limits are in the
[integration plan](docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md).

## Layout

- Static libraries: `core` (`src/core/`), `engine` (`src/engine/`, splat loading and CPU sorting) and `app`
  (`src/app/`, the camera). They use no graphics API. Headers are in `include/msplat/`.
- `msplat-rojo` (`src/rojo/`): the splat passes on RojoRHI. Its shaders are in `shaders/slang/`.
- Programs: `examples/rojo-renderer`, `examples/rojo-tests` (headless GPU tests), `examples/unit-tests` and
  `examples/perf-tests`.

## Building

Needs CMake 3.22.4+, Python 3.9+, the submodules (`git submodule update --init --recursive`) and, on the first
configure, network access. macOS needs Xcode 26 and its Metal toolchain; Windows needs MSVC. The Visual
Studio 2026 generator needs CMake 4.2+, and Ninja on Windows needs a Visual Studio developer prompt.

```sh
python3 scripts/configure.py                  # Release; see --help for --build-type, --generator, --backend
python3 scripts/configure.py build --target rojo-renderer --run
python3 scripts/configure.py build --tests --run
python3 scripts/configure.py build --list-targets
```

- Configure options go without the `build` subcommand.
- Build directories are `build/<os>-<arch>-<generator>-<type>/`. The default generator is Xcode on macOS
  and the newest Visual Studio that the installed CMake supports on Windows. With several directories, `build` needs `--build-type` or
  `--build-dir`; with none, it configures a Debug one.
- `--run` takes one `--target`, or `--tests` to run every test program, and starts them in the repository
  root.
- With Xcode or Visual Studio, a Release directory that contains `bin/Debug` or `bin/RelWithDebInfo` is
  built in that configuration, whatever `--build-type` says.
- `rojo-renderer` loads its default scene relative to the working directory, so start it from the
  repository root. Its shaders are embedded in the program.
- Building `unit-tests` (also through `--tests` or `--target all`) downloads five large scenes into
  `assets/splats/` (`scripts/download_assets.py`). Building `rojo-renderer` downloads none.

## Tests

- `unit-tests` takes a name pattern with `*` (quote it) or `--list`.
- `rojo-tests` takes part of a test name. `ctest` runs only `rojo-tests`.
- Run `rojo-tests` in Debug: RojoRHI's validation catches missing barriers that Release can hide.
- The null backend (`--backend null`) needs no GPU and does not check GPU results.
- On macOS, put `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` in front of `rojo-tests` for Metal's API and
  shader validation.

## Shaders

- Slang files in `shaders/slang/` are packaged at build time for the selected backend and embedded in the
  programs.
- A new entry file goes into `msplat_add_rojo_shaders` in `src/rojo/CMakeLists.txt`, with an
  UpperCamelCase name.
- Records in `shaders/slang/SplatTypes.slang` are mirrored in `src/rojo/splat_types.h`.
- Each SH degree has its own compute entry point, so the variants are built offline.

## Working on the renderer

- `engine` and `app` are CPU-only libraries that the renderer links; the graphics code is in `src/rojo/` and
  `examples/`.
- There is one Dear ImGui, the submodule `third-party/imgui` (`cmake/imgui.cmake`), at the commit RojoRHI's
  ImGui adapter is tested with. RojoRHI's own CMake target builds the adapter.
- `rojo-renderer` and `rojo-tests` share `examples/rojo-tests/debug_failures.h`, and `rojo-tests` compiles
  the parts of `rojo-renderer` that need no window.

## Code conventions

- Include headers as `<msplat/...>`. Math types are in `msplat::math` (`core/math/math.h`), containers
  such as `vector` and `unordered_map` in `msplat::container` (`core/containers/`), and logging is
  `LOG_INFO` and friends (`core/log.h`).
- Format with `.clang-format`. `scripts/format.py` (`-m` for uncommitted files only) covers the
  directories in its `FORMAT_DIRS` list.
