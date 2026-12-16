# NOTICE

This project ports substantial portions of the Godot Engine lightmapper and
depends on or reuses ideas and code from the following projects. Their
copyright notices and MIT licenses apply to the derived code; the full license
texts are retained in the source files and linked below.

## Godot Engine

- **What:** `modules/lightmapper_rd/*` (C++ orchestration and GLSL shaders),
  `scene/3d/lightmapper.h` (interface), `core/templates/hashfuncs.{h,cpp}`
  (hashing), `modules/xatlas_unwrap/register_types.cpp` (xatlas configuration
  reference), `scene/resources/3d/importer_mesh.cpp` (lightmap unwrap glue),
  `modules/gltf/*` and `scene/3d/lightmap_gi.cpp` (glTF import and bake
  conventions).
- **Source:** https://github.com/godotengine/godot
- **Reference commit:** `67421f36e5069e62573c44beb8dd2f8f91e065b0` (master,
  2026-11-20). Files derived from `4.5`-stable carry their own provenance
  headers where they differ.
- **License:** MIT — https://github.com/godotengine/godot/blob/master/COPYRIGHT.txt
- **Copyright:** (c) 2014-present Godot Engine contributors, (c) 2007-2014
  Juan Linietsky, Ariel Manzur.
- Every ported file begins with a provenance header identifying the upstream
  file and commit. Behavioral quirks preserved deliberately are marked with
  `// GODOT-QUIRK:`; deliberate deviations are marked with `// PORT:`.

## JNLM denoiser

- **What:** the denoise kernel (`lm_denoise.wgsl` / `lm_denoise_shadowmask.wgsl`
  via `lm_denoise_inc.wgsl`) is a port of the JNLM implementation inside
  Godot's `lm_compute.glsl`, which itself derives from YoctoImageDenoiser and
  the paper "Nonlinearly Weighted First-order Regression for Denoising Monte
  Carlo Renderings" (Bitterli et al.).
- **Upstream:** https://github.com/ManuelPrandini/YoctoImageDenoiser (MIT,
  Copyright (c) 2020 ManuelPrandini) — the attribution block is preserved in
  the ported shader.
- **Paper:** https://benedikt-bitterli.me/nfor/nfor.pdf

## xatlas / xatlas-wasm

- **What:** UV charting, parameterization and atlas packing for lightmap UVs
  (`@lightmapper/unwrap`), together with the port of Godot's xatlas glue
  (`xatlas_unwrap/register_types.cpp` and
  `ImporterMesh::lightmap_unwrap_cached`).
- **Upstream xatlas:** https://github.com/jpcy/xatlas (MIT) — Godot vendors an
  unmodified copy.
- **Browser runtime:** the `xatlas-wasm` npm package
  (https://github.com/mode777/xatlas-wasm, MIT) — a WebAssembly build of
  upstream xatlas consumed as a runtime dependency of `@lightmapper/unwrap`.
- **watlas** (https://github.com/toji/watlas, MIT) was evaluated as the
  original ADR-0002 dependency; the shipped package uses `xatlas-wasm`
  instead (ADR-0002 note).

## Unocclusion technique

The texel un-occlusion approach follows
https://ndotl.wordpress.com/2018/08/29/baking-artifact-free-lightmaps/
(as documented in Godot's `lm_raster.glsl` / `lm_compute.glsl` comments).

## WebGPU type definitions

`@lightmapper/core` uses and depends on `@webgpu/types`
(https://github.com/gpuweb/types, BSD-3-Clause) for its public TypeScript
declarations.
