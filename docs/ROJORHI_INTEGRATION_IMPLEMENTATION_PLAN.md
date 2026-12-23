# RojoRHI integration

This plan covers porting the renderer from its in-house RHI (rendering hardware interface, in `rhi/`) to
[RojoRHI](https://github.com/AmanThuL/rojo-rhi). RojoRHI is pinned at the public release
[v1.3.3](https://github.com/AmanThuL/rojo-rhi/releases/tag/v1.3.3), as the submodule `third-party/rojo-rhi`.

The work is experimental; it is not merged into `dev` or `main`. It is behind the CMake option
`MSPLAT_ENABLE_ROJORHI`, which is off by default. The in-house RHI remains the default. It also stays
in use on Android and Linux, where RojoRHI v1.3.3 opens no GPU device.

The port lives in `cmake/rojorhi.cmake`, `src/rojo/` (splat passes), `shaders/slang/` (shaders in the
[Slang](https://shader-slang.org) language), `examples/rojo-renderer/` and `examples/rojo-tests/`.

## Build

```sh
git submodule update --init third-party/rojo-rhi
cmake -S . -B build-rojo -G Ninja -DCMAKE_BUILD_TYPE=Debug -DMSPLAT_ENABLE_ROJORHI=ON
cmake --build build-rojo --target rojo-tests rojo-renderer
ctest --test-dir build-rojo --output-on-failure
build-rojo/bin/rojo-renderer
```

`rojo-renderer` does not draw splats yet. It clears its window.

Requirements:

- macOS 26 on Apple silicon with Xcode 26 and its Metal toolchain, or Windows 11 with MSVC (D3D12).
  On Windows, D3D12 has been run on one GPU; see stage 5.
- The dependencies of the normal build, including the Vulkan SDK and the other submodules. The
  current renderer is configured in the same build tree.
- Network access when configuring, which downloads the Slang compiler and backend dependencies that
  the release pins.

Run the tests in Debug. RojoRHI's Debug validation is what catches missing barriers; Release tests can
pass without them.

RojoRHI v1.3.3 does not build its Vulkan backend with CMake, and CMake packages shaders only for the
selected backend. To package them for Vulkan, run this from the repository root:

```sh
python3 third-party/rojo-rhi/Tools/package_shaders.py --slangc <slangc> \
    --module-dir third-party/rojo-rhi/Shaders/RojoRHI -I shaders/slang --target vulkan --out <dir> \
    shaders/slang/RadixSort.slang shaders/slang/SplatPrecompute.slang \
    shaders/slang/SplatRaster.slang shaders/slang/TestSquares.slang
```

`<slangc>` is the compiler CMake downloads, under `<build>/_deps/starter_slang-*/bin/`. On Windows it
must be given as an absolute path.

## Stage 1: Build and window
- **Goal**: RojoRHI builds behind `MSPLAT_ENABLE_ROJORHI` and clears a window on Metal 4.
- **Success Criteria**: Default build unchanged; `rojo-renderer` presents with no validation errors.
- **Tests**: `rojo-tests`: `ComputeShaderWritesBuffer`, `RenderPassClearsTexture`. Window check:
  `MTL_DEBUG_LAYER=1 build-rojo/bin/rojo-renderer --frames 120`.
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

No scene is drawn yet, and no image has been compared with the current renderer.

## Stage 3: Default hardware raster path on Metal
- **Goal**: Load a scene and render it with ImGui in `rojo-renderer`.
- **Success Criteria**: Image matches `3dgs-renderer` (the current renderer) for the same scene and camera.
- **Tests**: Image comparison on `flowers_1.ply`, fetched by `scripts/download_assets.py flowers_1`.
- **Status**: Not Started

ImGui support is still to be solved: the CMake build of RojoRHI v1.3.3 does not include its ImGui
adapter. Also, `cmake/imgui.cmake` always links Vulkan and `imgui_impl_vulkan`; a D3D12 build must use
neither.

## Stage 4: Remaining paths
- **Goal**: Port every technique that works in the current renderer, all with equal priority. These
  include the compute raster path, the integrated-scan and wave-optimised sorts, the CPU sort backend,
  async compute, transmittance culling and GPU scope timings.
- **Success Criteria**: Each path matches the in-house RHI's output for the same technique.
- **Tests**: Image comparison of each technique with its own reference image; sort tests on every
  variant.
- **Status**: Not Started

The current renderer's techniques were checked on Vulkan on an NVIDIA RTX 3080 Ti. Each needs its own
reference image because, in the current renderer too, transmittance culling and compute raster differ
from the hardware path by about 41 dB PSNR.

What some techniques need:

- **Wave (subgroup) operations**, which RojoRHI v1.3.3 does not promise. The scatter shaders of both
  integrated-scan sort variants, including the one called portable, use them, sized for 32 lanes. So do
  the subgroup histogram and prefix scan of the wave-optimised sort, and compute raster's preprocess
  shader, which also uses `half`. Only the prescan portable sort is wave-free, and it is the one ported.
- **Transmittance culling** needs to read the colour attachment in the pass that writes it. v1.3.3
  offers no such read. The technique is deferred, not dropped.
- **The CPU sort backend** needs `splat_raster.vert.hlsl` ported and a per-frame upload of sorted
  indices. For transmittance culling it also needs ascending order, which the current CPU backend does
  not provide.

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
- `rojo-renderer --frames 120` presents 120 frames without validation messages. The colour on screen
  has not been checked by eye, nor have resize, minimise and manual close.

Other GPUs and WARP (the D3D12 software adapter) are not tested.

Remaining: everything that depends on stages 3 and 4, and Vulkan. Nothing has run with RojoRHI on
Vulkan or Android.

## Known differences from the current renderer
- Pipeline statistics and heap usage are not available.
- Wave operations compile, but RojoRHI v1.3.3 does not promise them. Precompute therefore compacts
  each workgroup with groupshared atomics.
- In precompute, the last workgroup no longer writes the indirect arguments. A separate one-group
  dispatch does.
- An empty sort stays empty. The current renderer's compute raster path forces at least one element.
- Indexed indirect draw records are 24 bytes with a leading `drawId`; `instanceIndex` excludes
  `firstInstance`.
- `SplatPrecompute::MaxSplats` reports the scene size limit for a device and SH degree, and the caller
  must check it. On D3D12 it is 5,592,405 splats with SH and 11,184,810 without, because one `Addr`
  (RojoRHI's buffer address type) reaches 512 MiB. A larger scene with SH needs the SH buffer (96 bytes
  per splat, read only by the SH evaluation) to be split.

## Notes for later stages
- The renderer must fill `SplatFrame` with a projection that does not flip y and a positive `focal[1]`,
  unlike the current renderer: RojoRHI's clip space has +y up.
- Chunked draws (used only by transmittance culling) must pass their first instance through the root
  block (per-draw shader parameters) or `drawId`, or every chunk draws the first chunk's splats.
- The compute raster path needs a fullscreen pass to reach the swapchain: there is no scaled blit, and
  swapchain images can only be colour attachments.
