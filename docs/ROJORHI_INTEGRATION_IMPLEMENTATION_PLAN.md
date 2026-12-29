# RojoRHI integration

This plan covers porting the renderer from its in-house RHI (rendering hardware interface) to
[RojoRHI](https://github.com/AmanThuL/rojo-rhi) and removing the in-house RHI. RojoRHI is pinned at the public
release [v1.5.0](https://github.com/AmanThuL/rojo-rhi/releases/tag/v1.5.0), as the submodule `rojo-rhi`. The
port was made on v1.3.3; see Move to v1.4.0, Move to v1.4.1, Move to v1.4.2 and Move to v1.5.0.

The work is experimental; it is not merged into `dev` or `main`. RojoRHI is its only backend, on macOS (Metal)
and Windows (D3D12).

In the stage results and below, "current renderer" means the renderer on the in-house RHI. It has since been
removed and is kept on the branch `archive/in-house-rhi`.

The port lives in `cmake/rojorhi.cmake`, `src/rojo/` (splat passes),
`shaders/slang/` (shaders in the [Slang](https://shader-slang.org) language), `examples/rojo-renderer/` and
`examples/rojo-tests/`.

## Build

```sh
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
build/bin/rojo-renderer
```

[README.md](../README.md) also describes the build with `scripts/configure.py`.

Run `rojo-renderer` from the repository root, or pass `--scene <file>`; repeat it for several models.
Options:

- View and output: `--camera px,py,pz,tx,ty,tz`, `--size WxH`, `--frames N`, `--orbit`,
  `--capture file.ppm` (renders to a file without opening a window), `--ui` / `--no-ui` (`--ui` needs
  `--capture`), `--timings` (prints median GPU times at the end) and `--help`.
- Technique: `--technique hardware|transmittance|compute`, and for transmittance culling `--chunks N`
  and `--saturation-threshold X`.
- Sort: `--sort gpu|cpu`, `--sort-method prescan|integrated`, `--sort-variant portable|subgroup` and
  `--async`.

The panel also switches technique and sort, and loads, places and removes models; it loads from a fixed
list of files under `assets/splats/`.

Requirements:

- macOS 26 on Apple silicon with Xcode 26 and its Metal toolchain, or Windows 11 with MSVC and a GPU with
  D3D12 feature level 12_2. D3D12 has been run on one GPU; see stage 5.
- CMake 3.22.4 or newer (4.2 or newer for the Visual Studio 2026 generator), Python 3.9 or newer, the submodules, and
  Ninja for the commands above.
- Network access on the first configure, which downloads the Slang compiler and backend dependencies that
  the release pins (on Windows DXC too).

Run the tests in Debug. RojoRHI's Debug validation is what catches missing barriers; Release tests can
pass without them.

CMake builds the Vulkan backend for Android (see Android); Vulkan on desktop is not a supported option.

## Stage 1: Build and window
- **Goal**: RojoRHI builds as an optional part of the project and clears a window on Metal 4.
- **Success Criteria**: The current renderer's build is unchanged; `rojo-renderer` presents with no validation
  errors.
- **Tests**: `rojo-tests`: `ComputeShaderWritesBuffer`, `RenderPassClearsTexture`. Window check:
  `MTL_DEBUG_LAYER=1 build/bin/rojo-renderer --frames 120`.
- **Status**: Complete

On an Apple M3 Max, both headless tests passed and the window presented 120 frames under Metal API
validation.

## Stage 2: Default-path shaders in Slang
- **Goal**: Port the shaders of the default hardware raster path: precompute (culling and projection),
  the portable radix sort (the "prescan" variant) and the splat vertex and fragment shaders. The
  spherical harmonics (SH) degree becomes a set of shader permutations built offline, and `half`
  becomes `float`.
- **Success Criteria**: GPU results equal a CPU reference; every shader packages for metal4 and vulkan.
  Packaging for d3d12 is left to stage 5.
- **Tests**: `rojo-tests`: sort, precompute and splat drawing against CPU references, and the whole
  chain against the current renderer's CPU sorter.
- **Status**: Complete

Results on an Apple M3 Max:

- 25 `rojo-tests` pass on Metal in Debug, also with Metal API and shader validation on, and in Release.
- 26 pass on RojoRHI's null backend (`-DROJORHI_BACKEND=null`), which needs no GPU and does not check
  GPU results.
- The GPU sort matches a stable CPU sort up to 1,000,003 elements.
- Precompute matches a CPU reference for SH degrees 0 to 3.
- Precompute plus sort gives the same order as the current renderer's CPU sorter for 20,000 splats.
- All shaders package for metal4 and vulkan, and the SPIR-V passes `spirv-val`.

## Stage 3: Default hardware raster path on Metal
- **Goal**: Load a scene and render it with ImGui in `rojo-renderer`.
- **Success Criteria**: Image matches `3dgs-renderer` (the current renderer) for the same scene and camera.
- **Tests**: Image comparison on `flowers_1.ply`, fetched by `scripts/download_assets.py flowers_1`.
- **Status**: Complete

Results on an Apple M3 Max at commit `89af52b`:

- `rojo-renderer` loads a scene and renders it with Dear ImGui.
- Compared with the current renderer on `flowers_1` at 1280x720 across five still views: PSNR is 63.7
  to 69.8 dB, with no channel off by more than 3 levels of 255. Causes: 32-bit instead of 16-bit colour
  arithmetic (the largest part); quads split along the other diagonal from the flipped clip space;
  small rounding differences between the two shader compilers and the order of splats at equal or
  nearly equal depth. Fed the current renderer's own splat records, the port draws its images bit for
  bit in all five views. Limits: one scene, still views, SH degree 3, one Mac.
- Moving camera: frame 40 of an orbit differs from a still taken at the same position in at most 13
  pixels, by one level each.
- Resize down to 1x1, minimise and restore produced no validation errors. These checks were scripted
  and not tried with a real mouse or keyboard.
- Tests: 63 pass on Metal in Debug with Metal validation, 63 in Release and 64 on the null backend.
  In a build without the port, 19 RHI and 72 unit tests passed and nothing was downloaded.
- About 5 ms per frame at 1280x720 in Release, measured by wall clock, not GPU timers.
- Known gaps: file names outside the system code page do not load; with `--frames`, a minimised window
  waits until restored.

Dear ImGui is the submodule `third-party/imgui`, at the commit RojoRHI's ImGui adapter is tested with.
The adapter is built by RojoRHI's own CMake target.

## Stage 4: Remaining paths
- **Goal**: Port every technique that works in the current renderer, all with equal priority. These
  include the compute raster path, the integrated-scan and wave-optimised sorts, the CPU sort backend,
  async compute, transmittance culling, GPU scope timings and multi-model scenes.
- **Success Criteria**: Each path matches the in-house RHI's output for the same technique.
- **Tests**: Image comparison of each technique with its own reference image; sort tests on every
  variant.
- **Status**: Complete on Metal. D3D12 is covered in stage 5.

Every technique that works in the current renderer is ported. Results on an Apple M3 Max; comparisons
with the current renderer apply the projection correction to it (see Known differences).

- Tests at commit `af08f82`: 178 `rojo-tests` pass on Metal with API and shader validation and 178 in
  Release; 185 pass on the null backend.
- Transmittance culling splits the render pass: a stencil-only pass between chunks samples the colour
  texture. It is faster than the hardware path: 3.9 instead of 5.1 ms a frame on view A of `flowers_1`
  (A to E name five still views of it) and 4.7 instead of 6.0 ms on train. It differs from the hardware
  path by 35.6 to 43.5 dB PSNR, as it does in the current renderer.
- Integrated-scan and subgroup sorts: written to be correct for any wave size. They bring no gain on
  this GPU, so the wave-free prescan sort stays the default.
- Compute raster matched the current renderer's to 65 to 73 dB; one close-up view reached only 52.5 dB,
  because both packed the inverse covariance to 16 bits, which distorts needle-thin splats. Its buffers,
  about 290 MB for `flowers_1`, are made when it is first used.
- CPU sort: the image equals the port's GPU sort to 89 dB or better, and the current renderer's CPU
  sort to 64 to 70 dB. A sort takes about 30 ms on a worker thread, so in a moving window the order is
  about 7 frames old; frame times stay about 5.1 ms.
- GPU timings: `--timings` prints the median GPU time of each pass, and the panel shows the times
  smoothed. At 1280x720, for `flowers_1` / train:

  | Technique             | GPU time (ms) | Share of precompute and sort |
  |-----------------------|---------------|------------------------------|
  | Hardware              | 5.0 / 6.1     | 7% / 11%                     |
  | Transmittance culling | 3.7 / 4.6     | 7% / 13%                     |
  | Compute raster        | 5.7 / 11.9    | 35% / 48%                    |

  These were measured before a faster tile sort, which saves compute raster 0.4 ms on `flowers_1` and
  1.3 ms on train.
- Several models: repeat `--scene`, or load, remove, move, rotate and scale them in the panel.
  `flowers_1` plus a moved, turned and scaled train matches the current renderer to 71 to 73 dB with
  hardware drawing. The other techniques were not compared with it for two models.
- Async compute is off by default, as in the current renderer. Frame times without and with it, in
  Release at 1280x720, offscreen, median of 5 runs of 300 frames. The camera changed position every frame,
  and every picture was read back and compared with the reference for its position; none was wrong.

  | Technique             | `flowers_1` (ms) | train (ms) |
  |-----------------------|------------------|------------|
  | Hardware              | 5.1 to 3.4       | 6.0 to 4.5 |
  | Transmittance culling | 3.9 to 3.2       | 4.7 to 3.8 |

  The picture is then one frame behind the camera and about 30 to 90 MB more memory is used. It has no
  effect with compute raster or the CPU sort. In a window most cases sit at the display's 120 Hz limit
  either way.

### Later changes to compute raster
- Each splat's ellipse is now stored as a factor in the tiles. This removes the streaks in the close-up
  view D: the largest difference from full floats falls from 97 to 2 levels of 255 on Metal and from 39 to 2
  on D3D12. Against hardware drawing view D stays at 35.3 dB, also with full floats, so that difference does
  not come from the packing. Its cause is that some splats have colours above 1: hardware drawing
  clamps each splat to 1 as it blends into an 8-bit target, while compute raster blends the full value and
  clamps the finished pixel. With each splat clamped in both paths (M3 Max), view D rises from 35.3 to
  44.4 dB and `flowers_1` from 41.4 to 52.0 dB; train rises only from 37.0 to 38.3 dB, so its difference has
  another cause, not found. The shaders are left as they are.
- Precompute reserves the tile instances of small splats once per thread group. On an NVIDIA RTX 3080 Ti
  (D3D12) its time on the garden scene falls from 1.83 to 0.89 ms; on an M3 Max it does not gain.
- Frame times on an M3 Max at 1280x720, before and after both changes, in ms: `flowers_1` 5.16 to 4.84,
  view D 7.62 to 7.18, kitchen 9.23 to 9.13, garden 10.13 to 9.39, train 9.98 to 9.34.
- Tests with these changes: 183 of 183 `rojo-tests` on Metal in Release and with API and shader validation,
  190 of 190 on the null backend, 182 of 182 on D3D12 in Release (before the last, test-only change).

## Move to v1.4.0
- Only build files changed (commit `8e67f16`): RojoRHI's ImGui target replaces our own build of the adapter,
  and the Slang options are now `ROJORHI_SLANGC` and `ROJORHI_FETCH_SLANG`.
- On an M3 Max: 183 of 183 `rojo-tests` pass in Release and in Debug with Metal's API and shader validation,
  and 190 of 190 on the null backend. Pictures of 8 modes in 4 scenes match those with v1.3.3 apart from the
  run-to-run noise that v1.3.3 also has; frame times are within 1% and start time is the same.
- On Windows (D3D12, RTX 3080 Ti), from fresh build folders with no compiler warnings: 182 of 182
  `rojo-tests` and 72 of 72 unit tests pass with Ninja in Release and with Visual Studio 2026 in Release and
  Debug. GPU-based validation was not run again.
- In v1.4.0, Ninja stops with "defined as an output multiple times" where CMake fetches both Slang and the
  third-party files, as on Metal and on D3D12: two parts of RojoRHI name `xmake/setup.lua` by different paths.
  `cmake/rojorhi.cmake` resolves Slang first and normalises its path.
- Known issues of v1.4.0 that matter here: on Metal, `--timings` and the panel can show too little time for
  compute passes (render passes are not affected; the before-and-after comparisons also used whole-frame
  intervals); and in a shader file with several compute entry points only the first could read the wave lane
  count, so our shaders kept it out of shared functions (fixed in v1.4.2).

## Move to v1.4.1
- Commit `141e399` pins v1.4.1 and removes the workaround in `cmake/rojorhi.cmake` for the Ninja "defined as
  an output multiple times" error, which v1.4.1 fixes.
- v1.4.1 refuses Vulkan pipelines that declare `Float16` on devices without `shaderFloat16`. Commit `ee2b206`
  converts half floats with `packHalf2x16` and `unpackHalf2x16ToFloat` instead of `f32tof16` and `f16tof32`,
  so no Vulkan shader of ours needs that feature.
- On Windows (D3D12, NVIDIA RTX 3080 Ti), from fresh build folders with no compiler warnings: at commit
  `141e399`, 215 of 215 `rojo-tests` and 72 of 72 unit tests pass with Ninja in Release and with Visual Studio
  2026 in Release and Debug, and a window opened, resized, minimised, restored and closed without errors. At
  commit `ee2b206`, 215 of 215 `rojo-tests` and 72 of 72 unit tests pass with Ninja in Release.
- Pictures of the flowers, garden and train scenes with the hardware, transmittance culling and compute raster
  techniques: v1.4.1 against v1.4.0 differs by at most 3 levels of 255 (train with transmittance culling), and
  every other picture by at most 1. Commit `ee2b206` against `141e399` stays within the same limits.
- With commit `ee2b206`, the compiled D3D12 shaders do the same number of half conversions, with 8 to 25 more
  instructions in the three shaders compared. D3D12 was not timed.
- On macOS (Metal, Apple M4 Pro, macOS 27.3, Xcode 27.3, Ninja), from fresh build folders at commit `1cf6703`
  (code of `ee2b206`): 216 of 216 `rojo-tests` pass in Debug with Metal's API and shader validation and in
  Release, and 226 of 226 pass on the null backend in Debug. A first configure that fetched both Slang and
  `metal-cpp` built without the Ninja workaround. There are no C++ warnings; each Metal build prints four
  "unused variable" warnings from Slang's generated Metal code for the sort shaders, and v1.4.0 prints the
  same four.
- Metal pictures at 1280x720 across 8 modes (hardware, hardware with panel, transmittance culling, compute
  raster, CPU sort, subgroup sort, integrated subgroup sort, async) in 4 views (`flowers_1` from two cameras,
  garden, train at iteration 30000), one capture each: `1cf6703` against v1.4.0 differs by at most 2 levels of
  255 in at most 33 of 2.76 million values, and 19 of 32 are identical. Seven differing cases were captured 12
  times per build: v1.4.0 against itself differs by at most 2 levels in 32 values, v1.4.1 (`141e399`) stays
  within that, and `1cf6703` reached 4 levels in 42 values in one capture of train with transmittance culling;
  later captures of one v1.4.2 build also differed by 4 levels there, so that is within run-to-run differences.
- Metal frame times in Release at 1280x720, offscreen, still camera, median of 8 interleaved rounds (each the
  mean over 500 frames), in whole-frame ms:

  | Scene       | Technique             | v1.4.0 (`1a947ea`) | v1.4.1 (`141e399`) | `1cf6703` |
  |-------------|-----------------------|--------------------|--------------------|-----------|
  | `flowers_1` | Hardware              | 6.26               | 6.25               | 6.26      |
  | `flowers_1` | Transmittance culling | 5.75               | 5.75               | 5.75      |
  | `flowers_1` | Compute raster        | 8.18               | 8.19               | 8.19      |
  | garden      | Hardware              | 16.12              | 16.07              | 16.05     |
  | garden      | Transmittance culling | 12.64              | 12.62              | 12.60     |
  | garden      | Compute raster        | 18.79              | 18.86              | 18.79     |
  | train       | Hardware              | 9.09               | 9.09               | 9.09      |
  | train       | Transmittance culling | 7.65               | 7.67               | 7.66      |
  | train       | Compute raster        | 17.45              | 17.48              | 17.42     |

  Median change between builds within a round is at most 0.6% in both directions; v1.4.0 against itself gives
  up to 0.5%. There is no measurable difference; changes well under 1% could not be seen. M4 Pro times are not
  comparable with the M3 Max times elsewhere in the plan.
- Not run with v1.4.1: Vulkan (only checked that the packaged shaders no longer declare `Float16`), Android
  builds, D3D12 GPU-based validation and D3D12 timing; on Metal, a window, the unit tests, several models, and
  timing of a moving camera, async compute, CPU sort or start time.
- Known issues and changes of v1.4.1 that matter here: on Metal, `--timings` and the panel can still show too
  little time for compute passes (render passes are not affected); v1.4.1 can present on Vulkan without present
  waits if the swapchain asks for `LatencyBound::Images` and the device has present fences, a second graphics
  queue and `PresentMode::Fifo`, which our app does not ask for, so devices without present waits are still
  refused; and v1.4.1 fixes the issue where a Metal device that records pipelines recompiles them at every
  start, while our Metal setting (`pipelineCacheData = false`) is unchanged.
- At v1.4.1 our shaders still kept the wave lane count out of shared functions; the v1.4.1 release notes did not
  list the v1.4.0 issue with it as fixed (fixed in v1.4.2).

## Move to v1.4.2
- Commit `8d6f9f9` pins v1.4.2; no build change was needed.
- Commit `2d5ba39` uses the new `Capabilities::waveOps`: on a device without wave operations, the integrated-scan
  and subgroup sorts are refused with a message, and the panel disables them and falls back to the portable
  prescan sort. This matters only for Vulkan; Metal and D3D12 always have them. The refusal is tested only with
  made-up capabilities, and several GPU tests assume wave operations.
- v1.4.2 covers the wave operations the sorts use and fixes the Metal defect with the wave lane count in shared
  functions.
- Commit `3b2cc1d` declared group-shared atomics as `Atomic<uint>`, the only form v1.4.2 covers. It made Metal
  frames slower, and commit `5cf603d` reverted it. Our `Interlocked` calls on plain group-shared variables are not
  covered by RojoRHI v1.4.2; the tests pass with them on Metal and D3D12.
- On macOS (Metal, Apple M4 Pro, macOS 27.3, Xcode 27.3, Ninja), from fresh build folders at commit `5cf603d`:
  218 of 218 `rojo-tests` pass in Debug with Metal's API and shader validation and in Release, and 228 of 228 pass
  on the null backend. There are no new compiler warnings.
- Metal pictures at `3b2cc1d` against v1.4.1 (`7cc5b2e`), 1280x720, 8 modes in 4 views: at most 1 level of 255 in
  at most 10 of 2.76 million values, and 21 of 32 are identical. v1.4.1 against itself differs by up to 2 levels
  in 32 values. Pictures were not repeated at `5cf603d`. Two captures of one v1.4.2 build differed by 4 levels on
  train with transmittance culling, so the single 4-level capture recorded under v1.4.1 is within run-to-run
  differences.
- Metal frame times in Release at 1280x720, offscreen, still camera, median of 8 interleaved rounds of 500 frames,
  in whole-frame ms:

  | Scene       | Technique             | v1.4.1 (`7cc5b2e`) | v1.4.2 without `3b2cc1d` | v1.4.2 with `3b2cc1d` |
  |-------------|-----------------------|--------------------|--------------------------|-----------------------|
  | `flowers_1` | Hardware              | 6.26               | 6.26                     | 6.38                  |
  | `flowers_1` | Transmittance culling | 5.75               | 5.77                     | 5.91                  |
  | `flowers_1` | Compute raster        | 8.18               | 8.17                     | 8.68                  |
  | garden      | Hardware              | 16.06              | 16.08                    | 16.62                 |
  | garden      | Transmittance culling | 12.63              | 12.63                    | 13.03                 |
  | garden      | Compute raster        | 18.80              | 18.82                    | 19.98                 |
  | train       | Hardware              | 9.09               | 9.09                     | 9.28                  |
  | train       | Transmittance culling | 7.65               | 7.63                     | 7.79                  |
  | train       | Compute raster        | 17.48              | 17.46                    | 18.84                 |

  v1.4.2 without `3b2cc1d` has the shader code of `5cf603d` and differs from v1.4.1 by at most 0.6% in median in
  both directions (v1.4.1 against itself gives up to 0.5%): no measurable change. `3b2cc1d` alone added 1.9% to
  7.8% and was slower in all 72 comparisons. The cause is not proven.
- On Windows (D3D12, NVIDIA RTX 3080 Ti, Ninja Release), from fresh build folders with no compiler warnings: at
  commit `3b2cc1d`, 217 of 217 `rojo-tests` and 72 of 72 unit tests pass, and pictures of flowers, garden and
  train in 7 modes differ from `7cc5b2e` by at most 1 level, the same as two runs of `7cc5b2e`. At commit
  `5cf603d`, 217 of 217 `rojo-tests` pass.
- v1.4.2 compiles D3D12 compute entries that use wave operations with DXC's optimizer off. Three wave shaders
  compared have 2 to 2.4 times as many DXIL instructions; nothing was timed. The default sort and compute raster's
  sort use no wave operations.
- Not run with v1.4.2: Vulkan; Android builds; on D3D12, Visual Studio, Debug, GPU-based validation, a window and
  timing; on Metal, a window, the unit tests, several models, and timing of a moving camera, async compute, CPU
  sort or start time.

## Move to v1.5.0
- Commit `5a63d49` pins v1.5.0, which includes v1.4.3 and v1.4.4. Only the submodule pin changed.
- v1.4.3 raises the shader ABI to 4 (from 3), and the build repackages the shader libraries by itself. We use none
  of the new features: in-pass colour attachment reads (v1.4.3), transient attachments (v1.4.4) or iOS builds
  (v1.5.0). iOS is still not implemented in this project.
- RojoRHI v1.5.0 still does not cover plain reads of our group-shared atomics; `Atomic<uint>` and `Atomic<int>`
  remain the only covered form. A rework with `Atomic<uint>` and fewer atomic loads was tried; compute raster
  stayed slower in rough timing, so the shaders are unchanged.
- On macOS (Metal, Apple M4 Pro, macOS 27.3) at commit `5a63d49`: 218 of 218 `rojo-tests` pass in Release and in
  Debug with Metal's API and shader validation, and 228 of 228 pass on the null backend.
- Metal pictures at `5a63d49` against `14a173b`, 8 modes in 4 views: 22 of 32 are identical, and the rest differ
  by at most 2 levels of 255 in at most 12 values. Two captures of `14a173b` itself differ by up to 2 levels in 32
  values.
- The generated Metal code of the five main shader files (sort, precompute, both rasters, transmittance) is
  identical apart from `#line` entries. There are no timing figures.
- On Windows (D3D12, NVIDIA RTX 3080 Ti, Ninja Release) at commit `5a63d49`: 217 of 217 `rojo-tests` and 72 of 72
  unit tests pass with no compiler warnings. An existing build folder repackaged the shader libraries by itself; no
  fresh build folder was tried.
- Known issue that remains in v1.5.0: on Metal, `--timings` and the panel can still show too little time for
  compute passes (render passes are not affected).
- Not run with v1.5.0: Vulkan; Android builds; on D3D12, Visual Studio, Debug, GPU-based validation, a window,
  pictures and timing; on Metal, a window, the unit tests, several models and timing.

## Stage 5: Windows
- **Goal**: D3D12 through CMake on Windows. Vulkan needs a RojoRHI release that builds it with CMake.
- **Success Criteria**: Every shader packages for d3d12, `rojo-tests` passes and `rojo-renderer` matches
  the macOS image.
- **Tests**: Same as stages 1 to 4.
- **Status**: In Progress

Packaging shaders for d3d12 needs DXC (the DirectX Shader Compiler). The pinned Slang package for macOS
does not include it, so this is done on Windows.

Results at commit `a635d18` on an NVIDIA RTX 3080 Ti, Windows 11, MSVC and Ninja, with no code or build
changes needed:

- All four shader libraries package for d3d12, and also for vulkan.
- 25 `rojo-tests` pass on D3D12 in Debug with RojoRHI and D3D12 validation on, also with GPU-based
  validation, and in Release.
- `rojo-renderer --frames 120` presents 120 frames without validation messages.
- A scripted window check on D3D12 passed with no validation messages: clear colour, resize larger and
  smaller, 40 quick size changes, minimise, maximise, restore and close.

Results for stage 3 at commit `89af52b`, same machine, with no source changes:

- All D3D12 shader libraries package, and MSVC Debug and Release builds have no warnings.
- 62 of 62 `rojo-tests` pass in Debug with validation, in Release, with GPU-based validation and
  on WARP (the D3D12 software adapter).
- `flowers_1` default view compared with the unfixed current renderer on Vulkan: PSNR 70.5 dB,
  largest difference 2 of 255 (WARP: 55.7 dB, 12). Four other still views in Debug: 65.0 to
  70.8 dB. The train scene: 62.8 dB, largest difference 3.
- No validation messages in the Debug captures. A window presented 120 frames in Debug.
- GPU-based validation and WARP are CMake options, set when configuring:
  `-DROJORHI_D3D12_DEBUG=gbv` and `-DROJORHI_D3D12_ADAPTER=warp`. As environment variables they have
  no effect.
- A later run found the ImGui panel, `--orbit`, and resize, minimise and close with a scene loaded
  working; what the window shows after a resize was not seen. Other GPUs are not checked.

Results for stage 4, same GPU. At commit `d815437`, which has transmittance culling and the sort
variants:

- 88 of 88 `rojo-tests` pass in Debug with validation, in Release, with GPU-based validation and on
  WARP, with no build warnings.
- The wave sorts also pass on WARP at fixed lane counts of 4, 8, 16, 32, 64 and 128, set with a
  temporary shader attribute that is not committed.

At commit `847c185`, with the current renderer on Vulkan and the projection correction applied to it:

- Hardware path: views A, B and C 70.3, 70.0 and 70.8 dB; D and E 65.1 and 68.8 dB; train (iteration
  30000) 63.0 dB.
- Transmittance culling in both renderers: views A and D 63.5 and 60.3 dB, largest difference 8 of 255.
- Culling against no culling: 41.4 dB (A) and 35.5 dB (D) in the port, 41.5 and 35.5 dB in the current
  renderer.
- WARP against the GPU, view A: 55.7 dB, and 49.7 dB with culling (largest difference 17).
- Median frame time without a window, without and with culling: `flowers_1` view A 1.03 and 1.01 ms
  (no measurable change), view D 1.95 and 1.65 ms, train 2.39 and 2.00 ms.

At commit `ec3bd7b`, which has all of stage 4:

- 177 of 177 `rojo-tests` pass in Debug with validation, in Release and on WARP. With GPU-based
  validation nothing failed either; the full run passed the time limit, so the rest ran one by one.
- All four configurations build with no warnings.
- Against the current renderer on Vulkan with the projection correction applied to it: hardware path
  63.0 to 71.1 dB, transmittance culling 60.3 to 63.5 dB (61.9 dB with two models), compute raster
  61.7 to 67.2 dB in most views. In the close-up view D compute raster reaches 48.9 dB, with
  differences in a few thin streaks (fixed since, see Later changes to compute raster).
- CPU sort, async compute, every sort method and variant, and two models in either order match the
  GPU sort: identical, or at most 5 levels of 255 apart.
- Not checked: the window with these techniques, and timings.

Remaining: the unchecked items above and Vulkan. Nothing has run with RojoRHI on Vulkan.

## Stage 6: Remove the in-house RHI
- **Goal**: RojoRHI is the only backend. The in-house RHI, the renderer built on it, its HLSL shaders and the
  Android app are removed and kept on `archive/in-house-rhi`.
- **Success Criteria**: The project builds on macOS and Windows without the Vulkan SDK or a DXC install, and
  its tests pass.
- **Tests**: `rojo-tests` and `unit-tests`.
- **Status**: Complete

Done on macOS. 178 of 178 `rojo-tests` pass on Metal with validation and in Release, 185 of 185 on the null
backend, and 72 of 72 unit tests pass. These ran before the last small fixes of commit `502c37c`, which touch
the scripts and unit test files.

On Windows 11 (NVIDIA RTX 3080 Ti), a clean clone of commit `94b28b6` with no Vulkan SDK or DXC on the path:

- 177 of 177 `rojo-tests` pass in Debug with validation and in Release, and 72 of 72 unit tests in both.
- Visual Studio 2026 builds in Debug and Release and Ninja in Debug, with no compiler warnings from the
  project's code.
- Pictures of all three techniques differ from the stage 4 ones by at most 1 level of 255.
- A window presented 300 frames in Debug and in Release without messages; what it showed was not looked at.

## Android
- **Goal**: The renderer runs on Android again, on RojoRHI's Vulkan backend.
- **Success Criteria**: The tests pass on a device or emulator, its pictures match the Metal build's, and an
  app with a window and touch input draws and survives pause and rotation.
- **Tests**: `rojo-tests` and picture captures.
- **Status**: In Progress. The build, the emulator runs and the app are done on an emulator; nothing has
  run on a phone.

Build for arm64 with the NDK (tried with r27d):

```sh
cmake -G Ninja -S . -B build/android \
    -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
    -DROJORHI_VULKAN_DEBUG=off -DCMAKE_BUILD_TYPE=Release
cmake --build build/android
```

- The target `rojo-renderer-apk` packages the app (a NativeActivity, no Java) as `bin/msplat.apk`; it needs
  `JAVA_HOME` and the Android SDK. The command-line program, which captures without a window, stays. To run
  `rojo-tests` through `adb shell`, set `TMPDIR` to a folder it can write to.
- No scene is packaged. Copy scenes to
  `/sdcard/Android/data/com.msplat.gaussiansplatting/files/assets/splats/`; the app loads the default scene, or
  else the first listed model it finds.
- One finger turns the camera; two pinch it forward and back or slide it. The panel works by touch, and
  models, camera and panel stay across pause, resume and rotation.
- With the app: 216 `rojo-tests` pass on the emulator in Debug and Release and on Metal with API and shader
  validation, and 226 on the null backend. In the app on the emulator, touch, the panel, rotation, Back, quick
  restarts, pause in every technique and with CPU and GPU sorting, and a missing or broken scene file gave no
  crash or hang. On Windows (D3D12, Ninja
  Release) 215 of 215 `rojo-tests` and 72 of 72 unit tests pass, pictures are unchanged, and a window resized,
  minimised, restored and closed by script ran without errors.
- The app needs present waits to open a window. Since v1.4.1, RojoRHI can present without them if the swapchain
  asks for `LatencyBound::Images` and the device has present fences, a second graphics queue and
  `PresentMode::Fifo`, but our app does not ask for this, so devices without present waits are still refused and
  the app exits with a logged reason (not run). RojoRHI v1.5.0's specification says 51 of 252 recent devices
  report present waits, and that it has presented on one phone chip, the Exynos 2400e.
- The app answers no events while a scene loads, so a load of more than about 5 s may bring up Android's
  "not responding" dialog.
- A Debug APK needs `ROJORHI_VULKAN_DEBUG=off`, because no validation layer is packaged. Debug and Release
  APKs are signed with different keys, so switching needs an uninstall, which deletes the copied scenes.
- On an arm64 emulator (Android API 37.2, on an M3 Max): 184 of 184 `rojo-tests` pass in Debug and in
  Release, with no message from RojoRHI's validation. The Khronos validation layer was not installed, so it
  did not run.
- Pictures from the emulator against the Metal build's, 8 modes in 4 scenes: at most 6 levels of 255 apart,
  and at most 113 of 2.76 million values differ by more than 2.
- On the same Mac after these changes: 191 of 191 on the null backend and 184 of 184 on Metal with API and
  shader validation. On Windows
  (D3D12, Ninja Release) 183 of 183 `rojo-tests` and 72 of 72 unit tests pass, and pictures are unchanged.
- Programs are linked for 16 KB memory pages; without that they crashed at once on the emulator.
- Most passes use 256 threads in a compute group and Android guarantees only 128, so a device with less than
  256 is refused with a message. The emulator allows 1024; the refusal is tested with made-up limits.
- Limits: the emulator's driver cannot time GPU passes and says nothing about phone speed; on a device without
  `Capabilities::waveOps` the integrated-scan and subgroup sorts are refused and the panel disables them (the
  default sort does not use them); a capture larger than the device's texture limit is not refused cleanly.

## Known differences from the current renderer
- The port corrects a transposed projection Jacobian that the current renderer had; `archive/in-house-rhi`
  has the same correction. Against the uncorrected renderer the port differs: views A to E 38.9, 37.2, 38.3, 27.3 and 35.5 dB, train 26.4 dB. With the same correction in
  both, they match at 63.7 to 69.8 dB (M3 Max).
- Compute raster stores the ellipse of a splat differently from the current renderer, which shows streaks
  in close-ups of needle-thin splats.
- The port does not have these features: sort verification and the cross-backend check, compute raster's
  transmittance savings analysis and heatmap, its CPU sort debug switch, pipeline statistics, memory use,
  turning sorting off, and keyboard shortcuts other than `H` and `Esc` (the camera keys work).
- PLY files with SH degree 1 and 2 load, as on `archive/in-house-rhi`. A file with more SH coefficients than
  a 32-bit number can count is refused; the current renderer does not check this.
- Compute raster always sorts with the portable prescan sort, whatever `--sort-method` and
  `--sort-variant` say.
- The integrated-scan and subgroup sorts use wave operations, which RojoRHI covers on devices with
  `Capabilities::waveOps`; on a device without it they are refused with a message and the panel falls back to the
  portable prescan sort. Precompute and compute raster use atomics instead.
- In precompute, the last workgroup no longer writes the indirect arguments. A separate one-group
  dispatch does.
- An empty sort stays empty. The current renderer's compute raster path forces at least one element.
- Indexed indirect draw records are 24 bytes with a leading `drawId`; `instanceIndex` excludes
  `firstInstance`.
- `SplatPrecompute::MaxSplats` reports the scene size limit for a device and SH degree, and the caller
  must check it. On D3D12 it is 5,592,405 splats with SH and 11,184,810 without, because one `Addr`
  (RojoRHI's buffer address type) reaches 512 MiB. A larger scene with SH needs the SH buffer (96 bytes
  per splat, read only by the SH evaluation) to be split. The limit and the sorter's also respect the
  device's largest buffer size; a scene that does not fit is refused with a message.

## Porting notes
- Pipeline recording is off on Metal (`pipelineCacheData = false`). Before v1.4.1, while RojoRHI recorded
  pipelines, Metal did not keep the compiled shaders in the system's cache, so every start compiled them again;
  on an M3 Max, creating the passes took about 60 ms from the second start on instead of about 275 ms. v1.4.1
  fixes that on Metal, and our setting is unchanged. D3D12 keeps the default, which reuses recorded pipelines
  when passes are rebuilt.
- With that setting, the first frame shows earlier than the current renderer's on an M3 Max (median of 6
  starts, shaders cached): `flowers_1` 577 against 743 ms, kitchen 181 against 387 ms, train 1062 against
  1213 ms. The first start after a shader change takes about 0.2 s longer.
- The renderer passes `Camera`'s projection matrix unchanged (`[1][1]` negative) with a negative
  `focal[1]`. RojoRHI's clip space has +y up, and the image is meant to have world +y at the bottom,
  as in the current renderer.
- Since `instanceIndex` excludes `firstInstance`, the chunked draws of transmittance culling pass the
  chunk number in the root block (per-draw shader parameters), and the vertex shader reads the chunk's
  first instance from the draw arguments.
- Compute raster reaches the swapchain through a fullscreen pass: there is no scaled blit, and
  swapchain images can only be colour attachments.
