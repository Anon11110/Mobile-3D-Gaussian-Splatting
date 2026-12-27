# Mobile 3D Gaussian Splatting

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Garden scene rendered with Mobile 3D Gaussian Splatting](docs/figures/Garden.png)

![Kitchen](docs/figures/Kitchen.png)

Real-time [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) renderer in C++20, built on [RojoRHI](https://github.com/AmanThuL/rojo-rhi) (pinned at [v1.5.0](https://github.com/AmanThuL/rojo-rhi/releases/tag/v1.5.0)), with its shaders in [Slang](https://shader-slang.org). Its rendering techniques and memory layouts are designed for mobile and tile-based (TBDR) GPUs.

| Platform | Status |
|----------|--------|
| macOS on Apple silicon (Metal 4) | Supported |
| Windows 11 (D3D12) | Supported; run on one GPU only |
| Linux | Not supported and not planned |
| Android (Vulkan 1.3) | In progress: the app runs on an emulator (uses `LatencyBound::Images` for broader swapchain compatibility); not run on a phone |
| iOS | Not implemented |

An earlier renderer on an in-house Vulkan RHI (rendering hardware interface), which also ran on Linux and Android, is kept with its bug fixes on the branch `archive/in-house-rhi`. The [integration plan](docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md) records the move to RojoRHI, the test results and the known differences between the two.

## Showcase & Apple M4 Pro Metal 4 Benchmarks

![Showcase Grid](docs/figures/showcase_grid.png)

![Performance and GPU Memory](docs/figures/perf_vram_chart.png)

![Visual Fidelity — NVIDIA FLIP v1.7](docs/figures/flip_comparison.png)

### 1280×720 Release Benchmarks (7 Scenes × 3 Techniques)

Measured on an **Apple M4 Pro** (16-core Apple9 GPU, Metal 4, macOS, Release build, median of 50 frames after 10 warmup frames). Visual fidelity is evaluated against the baseline (`feature/rojorhi-integration`) captures using PSNR and [NVIDIA FLIP v1.7](https://github.com/NVlabs/flip). GPU memory reports exact live allocations from `GpuMemoryBytes()`.

| Scene (SH3) | Technique | Baseline | Optimized | Speedup | Base MB | Live MB (ΔMem) | PSNR (dB) | FLIP Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `flowers_1` (563K) | Hardware | 5.825 ms | **5.374 ms** | 1.08× | 120.5 | **74.9** (-38%) | 63.13 | 0.00148 |
| `flowers_1` (563K) | Transmittance | 5.539 ms | **4.035 ms** | 1.37× | 120.5 | **85.4** (-29%) | 58.03 | 0.00232 |
| `flowers_1` (563K) | **Compute** | 8.638 ms | **2.816 ms** | **3.07×** | 364.4 | **146.6 (-60%)** | 64.10 | 0.00144 |
| `train_30000` (1.07M) | Hardware | 8.526 ms | **7.127 ms** | 1.20× | 229.8 | **142.7** (-38%) | 56.20 | 0.00815 |
| `train_30000` (1.07M) | Transmittance | 7.466 ms | **5.398 ms** | 1.38× | 229.8 | **153.3** (-33%) | 49.34 | 0.01363 |
| `train_30000` (1.07M) | **Compute** | 17.538 ms | **3.999 ms** | **4.39×** | 682.6 | **273.0 (-60%)** | 54.86 | 0.01043 |
| `bonsai_30000` (1.24M) | Hardware | 6.391 ms | **4.008 ms** | 1.59× | 266.2 | **165.3** (-38%) | 59.02 | 0.00484 |
| `bonsai_30000` (1.24M) | Transmittance | 4.709 ms | **3.645 ms** | 1.29× | 266.2 | **175.8** (-34%) | 54.44 | 0.00707 |
| `bonsai_30000` (1.24M) | **Compute** | 7.952 ms | **2.970 ms** | **2.68×** | 788.4 | **315.0 (-60%)** | 59.87 | 0.00493 |
| `playroom_30000` (1.92M) | Hardware | 9.280 ms | **6.317 ms** | 1.47× | 409.6 | **254.3** (-38%) | 58.86 | 0.00687 |
| `playroom_30000` (1.92M) | Transmittance | 7.431 ms | **5.060 ms** | 1.47× | 409.6 | **264.8** (-35%) | 48.84 | 0.01702 |
| `playroom_30000` (1.92M) | **Compute** | 18.300 ms | **4.796 ms** | **3.82×** | 1205.9 | **480.9 (-60%)** | 57.13 | 0.00974 |
| `truck_30000` (2.06M) | Hardware | 9.197 ms | **5.685 ms** | 1.62× | 439.6 | **272.9** (-38%) | 56.34 | 0.00813 |
| `truck_30000` (2.06M) | Transmittance | 6.973 ms | **4.468 ms** | 1.56× | 439.6 | **283.4** (-36%) | 49.45 | 0.01415 |
| `truck_30000` (2.06M) | **Compute** | 22.089 ms | **3.848 ms** | **5.74×** | 1293.2 | **515.5 (-60%)** | 56.23 | 0.00945 |
| `drjohnson_30000` (3.18M) | Hardware | 17.483 ms | **13.213 ms** | 1.32× | 679.0 | **421.5** (-38%) | 56.77 | 0.01003 |
| `drjohnson_30000` (3.18M) | Transmittance | 13.818 ms | **10.759 ms** | 1.28× | 679.0 | **432.0** (-36%) | 48.08 | 0.01915 |
| `drjohnson_30000` (3.18M) | **Compute** | 34.780 ms | **6.900 ms** | **5.04×** | 1990.1 | **757.5 (-62%)** | 55.58 | 0.01364 |
| `bicycle_7000` (3.62M) | Hardware | 13.041 ms | **9.266 ms** | 1.41× | 772.7 | **479.6** (-38%) | 60.17 | 0.00474 |
| `bicycle_7000` (3.62M) | Transmittance | 10.800 ms | **6.708 ms** | 1.61× | 772.7 | **490.2** (-37%) | 54.33 | 0.00806 |
| `bicycle_7000` (3.62M) | **Compute** | 16.082 ms | **5.506 ms** | **2.92×** | 2262.8 | **825.7 (-64%)** | 60.54 | 0.00501 |

### 2560×1440 Stress Proxy (4× Pixels — Mobile Apple9 Scaling)

Apple M4 Pro (16-core, 273 GB/s), base M4 (10-core, 120 GB/s), and A18 Pro (6-core, 60 GB/s) share the same Apple9 TBDR GPU microarchitecture. Running **2560×1440** (4× the pixels of 720p) on M4 Pro approximates the pixel fill and memory bandwidth pressure of 720p on mobile Apple9 silicon (A18 Pro ≈ 2.67× ALU / 4.55× DRAM scaling; base M4 ≈ 1.60× ALU / 2.28× DRAM scaling):

| Scene (SH3) | Hardware (1440p) | Transmittance (1440p) | **Compute 32×16 FP16 (1440p)** | Compute FPS |
|---|---:|---:|---:|---:|
| `flowers_1` (563K) | 6.822 ms | 5.568 ms | **3.906 ms** | **256 FPS** |
| `bonsai_30000` (1.24M) | 6.873 ms | 5.775 ms | **4.925 ms** | **203 FPS** |
| `truck_30000` (2.06M) | 11.351 ms | 8.510 ms | **6.996 ms** | **143 FPS** |
| `bicycle_7000` (3.62M) | 12.195 ms | 9.986 ms | **9.349 ms** | **107 FPS** |
| `drjohnson_30000` (3.18M) | 26.144 ms | 20.014 ms | **13.957 ms** | **72 FPS** |

## Overview

3D Gaussian Splatting represents scenes as collections of 3D Gaussians, each with a position, rotation and scale (defining a 3D covariance), opacity, and view-dependent color encoded via spherical harmonics (SH). This project provides three GPU-driven rendering techniques — **hardware rasterization** (the default), **chunked transmittance culling**, and **tile-based compute rasterization** (the fastest path on Apple silicon TBDR GPUs) — selectable via `--technique` or the ImGui panel.

### Compact Scene Representation (`87 B/splat` at SH3, `-44.2%` vs 156 B)

Static scene buffers in `SplatScene` are packed for low mobile VRAM and coalesced precompute bandwidth:

- **Positions & metadata (`16 B/splat`, `PackedPosition`)**: `float3` center plus `.w = (half baseOpacity | uint16 meshIndex)`. Loaded as a single 16-byte `uint4`, eliminating a separate mesh-index buffer and allowing early alpha and frustum culling without touching color, rotation/scale, or SH buffers.
- **Rotation & scale (`16 B/splat`, `PackedQuatScale`)**: FP32 linear `scale` (preserving full dynamic range without FP16 subnormal underflow) plus a 32-bit smallest-three unit quaternion (`2-bit largest index + 3×10-bit` signed components, ~0.06° RMS error, identity exact). Projected directly to 2D screen covariance via a factored 2×3 matrix product $K = (J W \cdot \text{modelRS}) R S$ with $\Sigma_{2D} = K K^T$ — cutting covariance memory bandwidth by 50% and projection ALU by ~46% compared to storing 32-byte 3D covariances.
- **Base colors (`8 B/splat`)**: packed `half4` DC RGB and opacity (converted with `packHalf2x16` / `unpackHalf2x16ToFloat` so Vulkan needs no `shaderFloat16`).
- **MXINT8 AoSoA-32 block-scaled SH (`47 B/splat` at SH3, `25 B` at SH2, `10 B` at SH1)**: 32-splat warp-aligned blocks storing signed `int8` coefficients with per-row E8M0 base-2 exponents (`ldexp(q, e)` via IEEE-754 bitcast). Read through pure 4-byte-aligned `uint` loads and register shifts (no FP8 hardware or 8-bit storage extensions needed), cutting SH3 storage by **51%** vs 96-byte FP16 AoS and raising the single-buffer 512 MiB `Addr` scene limit from **5.59M to 11.42M splats**.
- **Per-model 63-bit Morton spatial reordering**: models with at least 64 splats are spatially reordered on load, tightening per-block MXINT8 exponent dynamic ranges while improving L2 cache and wave culling coherence.

### Hardware Rasterization

A compute precompute stage culls, projects, and stream-compacts visible Gaussians into a dense array of 32-byte `RasterSplat` records. Each visible splat is drawn as an instanced screen-aligned quad with a zero-SFU vertex shader and hardware `exp2` fragment falloff.

With the GPU sort, the pipeline is driven entirely from the GPU, with no CPU readback:

```
┌─────────────────────────────────────────────────────────────────────┐
│  SPLAT PRECOMPUTE (compute shader)                                  │
│                                                                     │
│  For each Gaussian (single 16 B uint4 load for early culling):      │
│    1. Early alpha cull + near-plane & rough frustum cull            │
│    2. Factored 2×3 projection of PackedQuatScale -> 2D ellipse      │
│    3. Post-filter alpha cull + exact ±1.0 NDC & [0, 1] depth cull   │
│    4. Evaluate MXINT8 AoSoA-32 SH (optional --sh-lod-px LOD)        │
│    5. Pre-divide centerNDC, pre-scale shrunk axes & negK -> 32 B    │
│    6. Stream-compact into dense visible array + depth sort pairs    │
│                                                                     │
│  Stream Compaction & GPU-Driven Indirects                           │
│    • Wave compaction on Metal 4 / D3D12 (portable atomics on Vulkan)│
│    • 1 device atomic per thread group; zero-CPU-readback indirects  │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  GPU RADIX SORT (DispatchIndirect)                                  │
│  Sorts the 32-bit depth keys of the visible splats                  │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  INSTANCED QUAD DRAW (DrawIndexedIndirect)                          │
│  Zero-SFU vertex shader (no log2/sqrt) + canonical [-1, 1] UV       │
│  discard for all translucent splats + exp2 Gaussian falloff         │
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
- Divide them into **geometric front-loaded chunks** (`1, 2, 4, ...` weights via `--chunks`, 1 to 8, default 4) so nearer foreground chunks saturate the stencil earlier
- After each chunk but the last, a stencil-only pass marks the pixels whose transmittance is below the threshold (`--saturation-threshold`)
- Later chunks skip those pixels with the early stencil test
- A final pass composites the accumulation texture onto the target

![Chunked Transmittance Culling](docs/figures/Chunked_Transmittance_Culling.png)

### Compute Rasterization

Splats are binned into `32×16` screen super-tiles with exact ellipse-vs-tile culling, sorted once by a packed `(superTile, quantizedDepth)` key, scheduled heavy-first, and rasterized entirely in compute shaders before a fullscreen composite onto the swapchain.

```
┌─────────────────────────────────────────────────────────────────────┐
│  PREPROCESS (compute shader, 32×16 super-tile binning)              │
│                                                                     │
│  For each Gaussian:                                                 │
│    1. Single-load alpha + frustum cull -> factored 2×3 projection   │
│    2. Opacity-adaptive tight ellipse bounds (exact 4-edge test for  │
│       small AABBs, shorter-axis slab walk for large AABBs)          │
│    3. Evaluate MXINT8 SH (optional --sh-lod-px) -> 24 B Gaussian2D  │
│       (pre-scaled Cholesky factor + log2 opacity)                   │
│    4. Emit packed pairs:                                            │
│         key = (superTile << depthBits) | monotonicDepth(z/(z+10))   │
│         val = (subTileMask4b << 28) | splatIndex28b                 │
│       (1 group atomic for small splats; async 4-frame growth ring)  │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  SINGLE GPU RADIX SORT (DispatchIndirect, 4 passes on 32-bit key)   │
│  Sorts super-tile and front-to-back depth in one pass sequence      │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  IDENTIFY RANGES & COMPACT (DispatchIndirect)                       │
│  Writes per-super-tile [start, end) and compacts pair.y into 4 B    │
│  sortedSplats (aliasing the spare sort buffer, halving tile reads)  │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  HEAVY-FIRST TILE SCHEDULE (256-bin log-linear counting sort)       │
│  Reverse Blelloch scan orders heaviest super-tiles first, skips     │
│  empty super-tiles, and writes 2D DispatchIndirectArgs (>65K tiles) │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│           ▼                                                         │
│  SUPER-TILE RASTERIZE (DispatchIndirect, 128 thr / 32×16 super-tile)│
│  • 4× 32-lane SIMD groups, each owning one 16×8 sub-tile via 2×2    │
│    pixel coarsening (skipping empty splats via 4-bit sub-tile mask) │
│  • 64-splat batches in ~4.9 KB bank-conflict-free Cholesky          │
│    row-hoisted TGSM; race-free double-buffered group early-T exit   │
│  • Dual-Gaussian half2 eval & fused half2 blend when                │
│    Capabilities::float16 is true, with zero-Float16 FP32 fallback   │
│  • Output: RGBA16Float texture -> fullscreen composite to swapchain │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Features

- GPU-driven hardware rasterization, chunked transmittance culling, and `32×16` super-tile FP16/FP32 compute rasterization
- Compact `87 B/splat` SH3 scene representation (MXINT8 AoSoA-32 SH, 16 B `PackedQuatScale`, packed `positions.w`, per-model 63-bit Morton reordering)
- Runtime `Capabilities::float16` dispatch for dual-Gaussian `half2` compute rasterization with a zero-`Float16` FP32 fallback for Android Vulkan devices without `shaderFloat16`
- GPU radix sort with two methods (prescan and bank-conflict-free coalesced integrated scan), each with portable or wave-operation shaders, plus an async CPU sort
- Optional adaptive SH degree LOD (`--sh-lod-px`) across all three rendering techniques
- SH degrees 0 to 3, with one shader permutation per degree, built offline
- PLY and `.splat` file loading, plus multi-model placement, rotation, and scaling in the panel
- Per-pass GPU timings (on Metal, compute pass scopes can under-report time, a known issue of RojoRHI v1.5.0) alongside live GPU VRAM (`GpuMemoryBytes()`) and process memory reporting (`phys_footprint` on macOS) in `--timings` and the ImGui panel
- Headless rendering to PPM files (`--capture`) without opening a window

### Code Layout

- **`core`** (`src/core/`) - Static library with foundational utilities (math, logging, timer, VFS, platform abstraction, process memory profiler)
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
- `--sh-lod-px X` - Adaptive SH degree LOD threshold in pixels across all techniques (`0` disables, default `0`)
- `--sort gpu|cpu` - Where to sort, for hardware and transmittance (default: gpu)
- `--sort-method prescan|integrated`, `--sort-variant portable|subgroup` - Which GPU sort
- `--async` - Precompute and sort on the compute queue, with the GPU sort
- `--size WxH`, `--camera px,py,pz,tx,ty,tz` - Window or image size, camera position and target
- `--frames N`, `--orbit` - Exit after N frames; circle the target
- `--capture file.ppm` - Render to a file without opening a window; `--ui` draws the panel into it
- `--no-ui` - Start with the panel hidden
- `--timings` - Print median GPU times, process memory, and live GPU memory at the end

In the window, `W`, `A`, `S`, `D`, `Q` and `E` move the camera, dragging with the right mouse button turns it, `H` shows or hides the panel and `Esc` quits.

## References & Acknowledgments

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- Selected compute rasterization, MXINT8 AoSoA-32 SH block quantization, Cholesky row-hoisted dual-Gaussian evaluation, heavy-first tile scheduling, and exact ellipse-vs-tile culling techniques are inspired by and extend *InstantGS* (Kim & Won, 2026) and *FlashGS* (Feng et al., 2024), redesigned for portable Slang + RojoRHI execution across Metal 4, D3D12, and Android Vulkan 1.3.
