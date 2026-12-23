# RojoRHI integration

Port the renderer from the in-house RHI to [RojoRHI](https://github.com/AmanThuL/rojo-rhi), pinned at
v1.3.3 in `third-party/rojo-rhi`. The in-house RHI stays the default, and stays in use on Android and
Linux, where RojoRHI v1.3.3 opens no device. This branch is not merged into `dev` until those work.

## Build

```sh
git submodule update --init third-party/rojo-rhi
cmake -S . -B build-rojo -G Ninja -DCMAKE_BUILD_TYPE=Debug -DMSPLAT_ENABLE_ROJORHI=ON
cmake --build build-rojo --target rojo-tests rojo-renderer
ctest --test-dir build-rojo --output-on-failure
build-rojo/bin/rojo-renderer
```

Needs macOS 26 on Apple silicon with Xcode 26 and its Metal toolchain, or Windows 11 with MSVC (D3D12).
Configuring downloads the Slang compiler and backend dependencies that the release pins.
RojoRHI v1.3.3 has no Vulkan backend under CMake.

## Stage 1: Build and window
**Goal**: RojoRHI builds behind `MSPLAT_ENABLE_ROJORHI` (off by default) and clears a window on Metal 4.
**Success Criteria**: Default build unchanged; `rojo-renderer` presents with no validation errors.
**Tests**: `rojo-tests`: `ComputeShaderWritesBuffer`, `RenderPassClearsTexture`.
**Status**: Complete

## Stage 2: Default-path shaders in Slang
**Goal**: Port precompute, the portable radix sort (prescan) and the splat vertex and fragment shaders.
SH degree becomes offline permutations and `half` becomes `float`.
**Success Criteria**: GPU results equal a CPU reference; every shader packages for metal4 and d3d12.
**Tests**: `rojo-tests`: sort of random and edge-case keys, precompute against a CPU projection.
**Status**: In Progress

## Stage 3: Default hardware raster path on Metal
**Goal**: Load a scene and render it with ImGui in `rojo-renderer`.
**Success Criteria**: Image matches `3dgs-renderer` for the same scene and camera.
**Tests**: Image comparison on `flowers_1.ply`.
**Status**: Not Started

## Stage 4: Remaining paths
**Goal**: Compute raster path, wave-optimised sort, async compute, GPU scope timings.
**Success Criteria**: Each path matches the in-house RHI's output.
**Tests**: Per-path image comparison; sort tests on the wave variant.
**Status**: Not Started

## Stage 5: Windows
**Goal**: D3D12 through CMake on Windows; Vulkan once RojoRHI offers it.
**Success Criteria**: `rojo-tests` passes and `rojo-renderer` matches the macOS image.
**Tests**: Same as stages 1 to 4.
**Status**: Not Started

## Known differences
- Transmittance culling is left out: it reads the colour attachment in the pass that writes it.
- Pipeline statistics and heap usage are not available.
- Wave operations compile but RojoRHI does not yet promise them. Only precompute needs them by default.
- Indexed indirect records are 24 bytes with a leading `drawId`; `instanceIndex` excludes `firstInstance`.
- The last-workgroup-writes-arguments step in precompute becomes a separate one-group dispatch.
