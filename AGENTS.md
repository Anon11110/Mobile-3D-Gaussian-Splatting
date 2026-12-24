# AGENTS.md

Guide for coding agents working in this repository.

A real-time 3D Gaussian Splatting renderer in C++20 for desktop and Android. iOS is not implemented.
[README.md](README.md) describes the rendering techniques.

## Direction: the in-house RHI is being removed

`rhi/` (the in-house rendering hardware interface) is being replaced by
[RojoRHI](https://github.com/AmanThuL/rojo-rhi), which will be a submodule at the repository root
(today it is `third-party/rojo-rhi`). The old RHI's history is kept on the branch
`archive/in-house-rhi`.

The removal has not happened yet: the renderer on `rhi/` is still the default build. **Add no new
features to `rhi/` or to code built on it.**

## Layout

Current renderer, built on `rhi/` (Vulkan, through MoltenVK on macOS):

- Static libraries: `core` (`src/core/`, no graphics dependency), `engine` (`src/engine/`) and `app`
  (`src/app/`); the last two depend on `rhi/`. Headers are in `include/msplat/`.
- Programs: `examples/3dgs-renderer` (the renderer), `examples/unit-tests`, `examples/perf-tests` and
  `rhi/tests`. The Android app is in `android/`.
- Shaders: HLSL in `shaders/`.

RojoRHI port, behind the CMake option `MSPLAT_ENABLE_ROJORHI` (off by default):

- `src/rojo/` (splat passes), `shaders/slang/`, `examples/rojo-renderer`, `examples/rojo-tests`.
- RojoRHI v1.3.3 gives this project Metal on macOS and D3D12 on Windows. It does not give Android,
  Linux or Vulkan through CMake.
- Build commands, requirements, options, status and limits are in the
  [integration plan](docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md).

## Building the current renderer

Needs CMake 3.20+, Python 3, the Vulkan SDK (which provides `dxc`) and the submodules
(`git submodule update --init`).

```sh
python3 scripts/configure.py                  # Release; see --help for --build-type, --generator, --clean
python3 scripts/configure.py build --target 3dgs-renderer --run
python3 scripts/configure.py --tests          # also configure rhi-tests
python3 scripts/configure.py build --tests    # build unit-tests, perf-tests and, if configured, rhi-tests
python3 scripts/configure.py android --build-type debug
```

- Configure options go without the `build` subcommand.
- Build directories are `build/<os>-<arch>-<generator>-<type>/`. The default generator is Xcode on
  macOS, the newest Visual Studio on Windows and Unix Makefiles on Linux. With several directories,
  `build` needs `--build-type` or `--build-dir`; with none, it configures a Debug one.
- `--run` takes exactly one `--target`, so `build --tests --run` fails. It also finds the program only
  with Xcode or Visual Studio; with Makefiles or Ninja, start it from `<build dir>/bin/`.
- Run `3dgs-renderer` from its own directory: it loads `assets/` and `shaders/compiled/` relative to
  the working directory.
- Building `3dgs-renderer` or `unit-tests` downloads five large scenes into `assets/splats/`
  (`scripts/download_assets.py`).
- `--validation` currently has no effect. The Vulkan backend enables validation layers only when
  `DEBUG` or `_DEBUG` is defined, as in MSVC Debug builds. On macOS and Linux, enable them through the
  Vulkan loader (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`).
- `--backend metal3` selects an unfinished Metal backend in `rhi/`. The renderer calls Vulkan
  directly, so use the default.
- The Android build neither compiles shaders nor downloads scenes. It copies `shaders/compiled/` and
  files from `assets/splats/`, so build the desktop renderer first.

## Tests

- `unit-tests` takes a name pattern with `*` (quote it) or `--list`. Some tests need a Vulkan device.
- `rhi-tests` and `rojo-tests` take a substring of the test name.
- Run `rojo-tests` in Debug: RojoRHI's validation catches missing barriers that Release can hide.

## Shaders

- HLSL files are compiled to `shaders/compiled/<name>_{vs,fs,cs}.spv`, and C++ loads them without the
  extension. Configure again after adding a file. Structs shared with C++ are in `shaders/shaderio.h`
  and `shaders/compute_raster_types.h`.
- A new Slang entry file goes into `msplat_add_rojo_shaders` in `src/rojo/CMakeLists.txt`, with an
  UpperCamelCase name. Records in `shaders/slang/SplatTypes.slang` are mirrored in
  `src/rojo/splat_types.h`.

## Working on the port

- The port links `core` but not `engine`, `app` or `rhi`, which would bring in Vulkan. It compiles the
  camera, CPU sorter and splat loader sources from `src/` directly, so changes there affect both
  renderers.
- `rojo-tests` and `rojo-renderer` still use files in `rhi/tests/` (test runner, `test_framework.h`,
  `debug_failures.h`); they have to move before `rhi/` can be deleted.
- The port has its own Dear ImGui (`cmake/imgui_rojo.cmake`). Never link it and the `imgui` target
  into one program.

## Code conventions

- Include headers as `<msplat/...>`. Math types are in `msplat::math` (`core/math/math.h`), containers
  such as `vector` and `unordered_map` in `msplat::container` (`core/containers/`), and logging is
  `LOG_INFO` and friends (`core/log.h`).
- Format with `.clang-format`. `scripts/format.py` (`-m` for uncommitted files only) covers just the
  directories in its `FORMAT_DIRS` list, which leaves out `src/rojo/` and `examples/rojo-*`; run
  `clang-format -i` on those directly.
