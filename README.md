# Mobile 3D Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Garden scene rendered with Mobile 3D Gaussian Splatting](docs/figures/Garden.png)

![Kitchen](docs/figures/Kitchen.png)

Real-time [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) renderer in C++20, built on [RojoRHI](https://github.com/AmanThuL/rojo-rhi) (pinned at [v1.4.0](https://github.com/AmanThuL/rojo-rhi/releases/tag/v1.4.0)), with its shaders in [Slang](https://shader-slang.org). Its rendering techniques are designed with mobile GPUs in mind.

| Platform | Status |
|----------|--------|
| macOS on Apple silicon (Metal) | Supported |
| Windows 11 (D3D12) | Supported; run on one GPU only |
| Linux | Not supported and not planned |
| Android | In progress: builds, and passes its tests on an emulator; no app with a window yet, not run on a phone |
| iOS | Not implemented |

An earlier renderer on an in-house Vulkan RHI (rendering hardware interface), which also ran on Linux and Android, is kept with its bug fixes on the branch `archive/in-house-rhi`. The [integration plan](docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md) records the move to RojoRHI, the test results and the known differences between the two.

## Overview

3D Gaussian Splatting represents scenes as collections of 3D Gaussians, each with a position, covariance, opacity, and view-dependent color encoded via spherical harmonics (SH). This project has a **hardware rasterization** pipeline, the default and the main path for mobile-class GPUs, and a **compute rasterization** pipeline. Choose with `--technique` or in the panel.

### Hardware Rasterization

A compute precompute stage culls, projects, and stream-compacts visible Gaussians into a dense buffer of 2D screen ellipses. Each visible splat is then drawn as an instanced screen-aligned quad: the vertex shader reads the precomputed ellipse to emit the quad's vertices, and the fragment shader evaluates the Gaussian falloff with alpha blending.

With the GPU sort, the pipeline is driven entirely from the GPU, with no CPU readback:

```
┌─────────────────────────────────────────────────────────────────────┐
│  SPLAT PRECOMPUTE (compute shader)                                  │
│                                                                     │
│  For each Gaussian:                                                 │
│    1. Frustum cull + alpha cull                                     │
│    2. Project 3D covariance -> 2D screen ellipse                    │
│    3. Evaluate SH -> view-dependent color                           │
│    4. Compute depth sort key                                        │
│    5. Stream-compact into dense visible array                       │
│                                                                     │
│  Stream Compaction                                                  │
│    • 1 device atomic per thread group (not per splat)               │
│    • Output is a dense array of visible splats only                 │
│                                                                     │
│  GPU-Driven Rendering                                               │
│    • Small dispatches write the sort dispatch and draw arguments    │
│    • Zero CPU readback, fully indirect pipeline                     │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  GPU RADIX SORT (DispatchIndirect)                                  │
│  Sorts the depth keys of the visible splats                         │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  INSTANCED QUAD DRAW (DrawIndexedIndirect)                          │
│  Reads the precomputed splats + sorted indices                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

With `--sort cpu`, a worker thread sorts all splats instead, and a window may draw an order a few frames old.

#### Async Compute (optional, `--async`)

![Async Compute 2 Frames in Flight](docs/figures/Async_Compute_2_Frames_in_Flight.png)

Color blending keeps the raster hardware busy while much of the GPU's compute capacity can sit idle. With async compute, precompute and sort run on the compute queue while the graphics queue draws what the frame before found. The picture is then one frame behind the camera, and a second set of the buffers that the draw reads takes more memory. It applies to hardware rasterization, with or without transmittance culling, with the GPU sort.

#### Chunked Transmittance Culling (optional, `--technique transmittance`)

Skipping pixels that are already opaque needs the accumulated alpha while drawing. Reading it back in the fragment shader (framebuffer fetch) serializes threads in primitive order, so the splats are drawn in chunks instead, and the read-after-write dependency exists only between chunks:

- Draw the sorted splats nearest first into an accumulation texture whose alpha is the transmittance left
- Divide them into chunks (`--chunks`, 1 to 8, default 4)
- After each chunk but the last, a stencil-only pass marks the pixels whose transmittance is below the threshold (`--saturation-threshold`)
- Later chunks skip those pixels with the early stencil test
- A final pass composites the accumulation texture onto the target

![Chunked Transmittance Culling](docs/figures/Chunked_Transmittance_Culling.png)

### Compute Rasterization

Splats are binned into screen tiles and rasterized entirely in compute shaders. A fullscreen pass puts the output image on the swapchain.

```
┌─────────────────────────────────────────────────────────────────────┐
│  PREPROCESS (compute shader)                                        │
│                                                                     │
│  For each Gaussian:                                                 │
│    1. Frustum cull + alpha cull                                     │
│    2. Project 3D covariance -> 2D conic + screen position           │
│    3. Evaluate SH -> view-dependent color                           │
│    4. Compute tile overlap bounding box                             │
│    5. Emit (depth key, tile ID) pairs for each tile touched         │
│                                                                     │
│  Tile Instance Allocation                                           │
│    • Each splat reserves its instances with atomic adds             │
│    • Those beyond the buffer are dropped; a later frame grows it    │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  GPU RADIX SORT (DispatchIndirect), two passes                      │
│    1. Sort by depth (front-to-back)                                 │
│    2. Re-key by tile ID, sort again                                 │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  IDENTIFY TILE RANGES (compute shader)                              │
│  Detect tile boundaries in sorted array -> per-tile [start, end)    │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  TILE RASTERIZE (compute shader, 16×16 threads per tile)            │
│                                                                     │
│  Per pixel: front-to-back alpha blending over tile's sorted splats  │
│    • Batch 256 splats into shared memory per iteration              │
│    • Early exit when transmittance < 1/255                          │
│    • Output: RGBA32F image                                          │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  FULLSCREEN PASS TO SWAPCHAIN                                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Features

- GPU-driven hardware rasterization and tile-based compute rasterization
- Chunked transmittance culling and async compute
- GPU radix sort with two methods (prescan and integrated scan), each with portable or wave-operation shaders, plus a CPU sort. Compute rasterization always uses the portable prescan sort.
- Float16 packed colors and SH coefficients for bandwidth reduction
- SH degrees 0 to 3, with one shader permutation per degree, built offline
- PLY and `.splat` file loading. A PLY file with more SH coefficients than a 32-bit number can count is refused.
- Several models, which can be loaded, removed, moved, rotated and scaled in the panel
- GPU time of each pass, in the panel and with `--timings` (on Metal, compute pass times can read too low, a
  known issue of RojoRHI v1.4.0)
- Rendering to an image file without opening a window

### Code Layout

- **`core`** (`src/core/`) - Static library with foundational utilities (math, logging, timer, VFS, platform abstraction)
- **`engine`** (`src/engine/`) - Static library with the splat data structures, PLY and `.splat` loading and the CPU sorter
- **`app`** (`src/app/`) - Static library with the camera
- **`msplat-rojo`** (`src/rojo/`) - Static library with the splat passes on RojoRHI; its shaders are in `shaders/slang/`
- Programs, in `examples/`: `rojo-renderer`, `rojo-tests` (GPU tests), `unit-tests` and `perf-tests`

## Requirements

- macOS 26 on Apple silicon with Xcode 26 and its Metal toolchain, or Windows 11 with Visual Studio 2022 or newer (MSVC, x64) and a GPU with D3D12 feature level 12_2
- CMake 3.22.4 or newer. Visual Studio 2026 needs CMake 4.2 or newer, such as the one that ships with it; with an older CMake first on the `PATH`, the configure script uses an older installed Visual Studio that it supports, or stops and says what to do
- Python 3.9 or newer
- Network access on the first configure, when CMake fetches the Slang compiler and the backend dependencies (on Windows DXC too)
- [Ninja](https://ninja-build.org), for the plain CMake commands below and for `--generator Ninja`

## Build and Run

On Windows, use `python` instead of `python3` in the commands below.

### Get the Code

```bash
git clone <repository-url>
cd Mobile-3D-Gaussian-Splatting
git submodule update --init --recursive
python3 scripts/download_assets.py flowers_1   # the default scene
```

Building `rojo-renderer` downloads no scene. Building `unit-tests`, also as part of `--tests` or `--target all`, downloads five.

**Existing clone from before the removal of the in-house RHI:** before pulling, unregister the old submodules:

```bash
git submodule deinit rhi/third-party/VMA rhi/third-party/Vulkan-Headers rhi/third-party/metal-cpp
git submodule deinit third-party/rojo-rhi   # only if your clone has this one
```

Then pull and run `git submodule update --init --recursive`. Old build folders cannot be reused: configure with `--clean` or into a new folder.

### With the Configure Script

The script builds Release by default, with Xcode on macOS and, on Windows, the newest Visual Studio that your CMake supports. With `--generator Ninja` on Windows, run it from a Visual Studio developer prompt.

```bash
python3 scripts/configure.py
python3 scripts/configure.py build --target rojo-renderer --run
```

Tests (`unit-tests`, `perf-tests` and `rojo-tests`). Run them in Debug, where RojoRHI's validation catches missing barriers:

```bash
python3 scripts/configure.py --build-type Debug
python3 scripts/configure.py build --build-type Debug --tests --run
```

Each configuration has its own folder under `build/`. Once there are several, give `build` a `--build-type` or `--build-dir`. `--run` starts programs in the repository root.

Known limit: with Xcode or Visual Studio, a Release folder that already contains `bin/Debug` (or `bin/RelWithDebInfo`), for example after a build in the IDE, is still built in that configuration, also with `build --build-type Release`.

Options before `build`, for configuring:

- `--backend metal4|d3d12|null` - RojoRHI backend (default: `metal4` on macOS, `d3d12` on Windows). `null` runs the tests without a GPU and does not check GPU results.
- `--build-type Debug|Release|RelWithDebInfo` - Build configuration
- `--clean` - Delete the build folder first
- `--generator NAME` - `Xcode`, `Ninja` or `Unix Makefiles` on macOS; an installed Visual Studio or `Ninja` on Windows
- `--build-dir DIR` - Build folder
- `--verbose`, `--debug-mode` - More output

Options of `build`:

- `--target NAME` - Program to build, can be repeated; `all` builds all of them
- `--tests` - Build the test programs
- `--list-targets` - List the programs
- `--run` - Run after building: the one target, or every test program with `--tests`
- `--clean` - Clean before building
- `--parallel N` - Number of parallel build jobs
- `--build-type`, `--build-dir` - Choose the build folder
- `--verbose` - More output

### With Plain CMake

On Windows, use a Visual Studio developer prompt.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure   # rojo-tests only
build/bin/unit-tests
build/bin/rojo-renderer                      # from the repository root
```

To judge speed, configure with `-DCMAKE_BUILD_TYPE=Release`.

### In Visual Studio or Xcode

The script's default folder holds the solution or project, for example `build/macos-arm64-xcode-Release/`. Visual Studio starts `rojo-renderer` in the repository root; in Xcode, set the scheme's working directory to it. With these generators programs are in `<build folder>/bin/<build type>/`.

## Running `rojo-renderer`

Run it from the repository root, where it looks for the default scene, `assets/splats/flowers_1/flowers_1.ply`. Main options (`--help` lists all):

- `--scene <file>` - Splat file to load; repeat it for several models
- `--technique hardware|transmittance|compute` - Rendering technique (default: hardware)
- `--chunks N`, `--saturation-threshold X` - Settings of transmittance culling
- `--sort gpu|cpu` - Where to sort, for hardware and transmittance (default: gpu)
- `--sort-method prescan|integrated`, `--sort-variant portable|subgroup` - Which GPU sort
- `--async` - Precompute and sort on the compute queue, with the GPU sort
- `--size WxH`, `--camera px,py,pz,tx,ty,tz` - Window or image size, camera position and target
- `--frames N`, `--orbit` - Exit after N frames; circle the target
- `--capture file.ppm` - Render to a file without opening a window; `--ui` draws the panel into it
- `--no-ui` - Start with the panel hidden
- `--timings` - Print median GPU times at the end

In the window, `W`, `A`, `S`, `D`, `Q` and `E` move the camera, dragging with the right mouse button turns it, `H` shows or hides the panel and `Esc` quits.
