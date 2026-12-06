# Design

*Last updated: 2026-12-05 (M3). This document is the **authoritative**
specification for the public API, data contracts and WGSL binding map.
Implementation files (TS + WGSL) must stay in lock-step with it.*

## 1. Public API sketch (M1 target; refinements welcome via ADR)

> **Realized so far (ADR-0017):** `bakeGBuffer(scene, options)` (M2),
> `bakeDirectLight(scene, options)` (M3) and `bakeIndirectLight(scene,
> options)` (M4) — one public entry point per milestone over one internal
> pipeline; the `bake()` below is the target once the stage graph is
> complete. All take the options that apply from the sketch (`bias`,
> `atlasMaxSize`, `supersampling`, `denoise`, `exposureNormalization`,
> `onProgress`, `device`) and resolve to `{ ok: false, error }` or
> `{ ok: true, …readbacks, destroy() }`:
>
> ```ts
> bakeGBuffer(scene, opts)       // → position / unocclude / normal atlases (M2)
> bakeDirectLight(scene, opts)  // + `quality` ('low'|'medium'|'high'|'ultra'), `regionSize`
>   // → lightmap: Uint16Array[] (rgbah)  — light_accum_tex, the direct lightmap
>   // → lightSource: Uint16Array[]        — light_source_tex, what bounces read (§6)
>   // → rayCount                           — the clamped ray count the pass ran with
> bakeIndirectLight(scene, opts) // (M4) + bounces, bounceIndirectEnergy, textureForBounces,
>   //                               raysPerPass, probeQuality, bakeDirectionalSH
>   // → lightmap: Uint16Array[] — light_accum_tex after the bounce pass: direct + indirect
>   //                          (4 entries per slice with bakeDirectionalSH, L1 packed)
>   // → directLight / lightSource — the primary pass's two atlases (§6)
>   // → probes: { positions, sh9 } | null, probeRayCount, rayCount
> ```

> **A lone flat mesh is refused** (ADR-0016, playbook §9.5): a scene whose
> geometry lies in a single plane can produce an acceleration grid without
> any triangle — Godot's own float32 fragility — and the bake rejects with
> an explanation instead of tracing nothing.

```ts
import { Lightmapper, BakeScene } from '@lightmapper/core';

const baker = new Lightmapper({
  // device?: GPUDevice        — bring your own; otherwise a private one is created
  // powerPreference?: 'high-performance' | 'low-power'
  // maxStorageBufferBindingSize?: number — requested limit raise for big scenes
});

const scene = new BakeScene();

scene.addMesh({
  // Triangle soup or indexed geometry, world space.
  positions: Float32Array,            // xyz *
  normals?: Float32Array,             // xyz; computed flat if omitted
  indices?: Uint32Array,              // triangle list; sequential if omitted
  uv2?: Float32Array,                 // xy *; if omitted, unwrapped via xatlas (M1)
  texelSize?: number,                 // world units per lightmap texel (unwrap hint)
  lightmapSizeHint?: [number, number],// texels; drives gbuffer image size (default 64×64)
  // Either user-supplied UV2-space images …
  albedoOnUv2?:  { width: number; height: number; data: Uint8Array },   // rgba8, alpha = opacity
  emissionOnUv2?:{ width: number; height: number; data: Uint16Array },  // rgbah
  // … or material description rendered by @lightmapper/gbuffer (M2)
  material?: GltfLikeMaterial,
  cullMode?: 'back' | 'front' | 'none',
});

scene.addDirectionalLight({ direction, color, energy, indirectEnergy,
  angularSizeDeg, shadowBlur, static: true });
scene.addOmniLight({ position, color, energy, indirectEnergy,
  range, attenuation, size, shadowBlur, static: true });
scene.addSpotLight({ position, direction, color, energy, indirectEnergy,
  range, attenuation, angleDeg, spotAttenuation, size, shadowBlur, static: true });

scene.setEnvironment({
  panorama?: ImageBitmap | { width; height; data: Float32Array },  // equirect; converted to rgba16f (ADR-0006)
  rotation?: Mat3,                                                  // env_transform
});

scene.addProbe([x, y, z]);
scene.generateProbes('subdiv_8');       // Godot GenerateProbes enum

const result = await baker.bake(scene, {
  quality: 'low' | 'medium' | 'high' | 'ultra',   // rayCount 32/128/512/2048
  probeQuality?: same,                            // probe ray count 64/256/512/2048
  bounces: 3,
  bounceIndirectEnergy: 1,
  bias: 0.01,                      // world units
  atlasMaxSize: 2048,
  supersampling: 1,
  denoise: { strength: 1, range: 8 } | null,      // JNLM; null disables
  bakeDirectionalSH: false,                       // 4-slice L1 lightmaps
  bakeShadowmask: false,
  textureForBounces: true,                        // USE_LIGHT_TEXTURE_FOR_BOUNCES
  exposureNormalization: 1,
  regionSize: 512,                                // watchdog chunking
  raysPerPass?: number,                           // default 4, raise on desktop
  onProgress?: (fraction: number, message: string) => boolean,  // false cancels
});

if (result.ok) {
  result.lightmaps   // { width, height, slices, data: Uint16Array /*rgbah*/ }[]
  result.meshRects   // [{ slice, offset: [x,y], scale: [x,y] }] per addMesh
  result.probes      // { positions: Float32Array, sh9: Float32Array /* 9*3 per probe */ } | null
  result.shadowmasks // per-slice r8 arrays | null
} else {
  result.error       // typed BakeError
}
```

Semantics notes:

- Units/coordinates: world-space right-handed, Y-up assumed (Godot convention);
  equirect panorama sampled via `atan(x,z)` mapping exactly as
  `trace_environment_color` in `lm_compute.glsl`.
- **Winding (ADR-0014):** a triangle's front face is the side its vertices
  appear *clockwise* from (Godot convention); geometric front normal
  `-(v1 - v0) × (v2 - v0)`. The kernels derive `face_normal` and front/back
  hits from it, and `flatFaceNormal` (normals omitted) computes the same
  expression. Reverse the index order of counter-clockwise-front data.
- Rasterized atlas orientation: texel row 0 is uv `v = 0`, as upstream on
  Vulkan (the port flips clip-space Y — playbook §3).
- Cancellation is cooperative between regions/draws; see ARCHITECTURE §6.
- **Probes (M4).** `addProbe` positions come first, then those of
  `generateProbes(mode)`. With generation *disabled* Godot still creates 8
  probes on the grown bounds' endpoints, so a bake with one user probe
  reports nine; the n-th user probe is index n. Probes integrate *indirect*
  light only and trace at least one bounce even at `bounces: 0` (§6 has
  the coefficient layout; `probeIrradiance` evaluates them with Godot's
  renderer math).
- **SH lightmaps (M4, `bakeDirectionalSH`).** Each ray adds
  `light × (¼, dir.y, dir.z, dir.x)` to four layers; after the bounce pass
  `lm_pack_l1.wgsl` stores L1 as ratios of L0 on a 0.5-centred scale (§6).

## 2. Quality presets (Godot defaults, `register_types.cpp`)

| Preset | rayCount | probeRayCount |
|---|---|---|
| low | 32 | 64 |
| medium | 128 | 256 |
| high | 512 | 512 |
| ultra | 2048 | 2048 |

Fixed performance knobs (Godot defaults): `maxRaysPerPass = 4`,
`maxRaysPerProbePass = 64`, `maxTransparencyRays = 8`, `regionSize = 512`
(rounded up to a power of two), `gridSize = 128`, `clusterSize = 16`.

The direct-light pass clamps its ray count to 16–8192 like Godot
(`CLAMP(ray_count, 16u, 8192u)`); only the presets are offered, because
below 32 rays Godot's soft-shadow code divides 0 by 0 for lights with
`size > 0` (playbook §9.2).

## 3. WGSL module conventions

- One file per kernel where practical: `lm_primary.wgsl`, `lm_secondary.wgsl`,
  `lm_unocclude.wgsl`, `lm_light_probes.wgsl`, `lm_dilate.wgsl` (✅ reference
  example), `lm_denoise.wgsl`, `lm_pack_l1.wgsl`, `lm_raster.wgsl`,
  `lm_blendseams_lines.wgsl`, `lm_blendseams_triangles.wgsl`.
- Shared declarations are **include snippets**: `lm_common_inc.wgsl` (the
  port of `lm_common_inc.glsl` — base set + structs), `lm_trace_inc.wgsl`
  (the `trace_ray` traversal core and its hit queries), `lm_params_inc.wgsl`
  (the compute `Params` push constant, group 2) and
  `lm_direct_light_inc.wgsl` (the direct-light section shared by the
  primary, bounce and probe kernels: PCG hash RNG, omni attenuation,
  Halton/Vogel disks, `trace_direct_light`). An include must stay valid on
  its own (`tools/wgsl-check` validates every `.wgsl`), so a snippet that
  reads `params` includes `lm_params_inc.wgsl` itself. Kernels reference them with
  `#include "name.wgsl"`, resolved before compilation by
  `@lightmapper/shaders` (`resolveIncludes`) and `tools/wgsl-check` —
  same-directory includes, **include-once** (Godot preprocessor semantics).
  PORT: WGSL has no preprocessor; keep the TS and Rust resolvers in
  lock-step.
- Variants that Godot expresses as `#define` (`USE_SH_LIGHTMAPS`,
  `USE_SHADOWMASK`, `USE_LIGHT_TEXTURE_FOR_BOUNCES`) are **pipeline
  override constants** (ADR-0015):
  `override USE_SH_LIGHTMAPS: u32 = 0u;` … `if (USE_SH_LIGHTMAPS != 0u) { … }`,
  selected by the driver with `createComputePipeline({ compute: { constants } })`.
  The file as written is the whole kernel and validates under naga with
  every variant off. An override does not remove a binding from a pipeline's
  interface: a variant that adds a resource keeps that binding in every
  layout (the driver binds a 1×1×1 stand-in while it is off). Godot's
  `#define` *values* (`CLUSTER_SIZE`) stay `const`s. *(Earlier
  realizations: the raster split passes (ADR-0004) are two fragment entry
  points in one module, and the merged cluster buffer's AABB offset
  (ADR-0005) is also an override constant, `cluster_aabb_offset_u32`.)*
- Kernels declare only the upstream bindings they read. WebGPU requires
  *statically used* bindings only, where GLSL sets must be complete;
  omissions are recorded in the kernel header and in the §5 table.
- Reserved words: WGSL reserves `type`, `size`, `range`, `filter`, `from`,
  `pad`, … — suffix with `_` (`type_`, `size_`, `range_`) and keep the GLSL
  name in comments.
- Provenance header + `// GODOT-QUIRK:` / `// PORT:` markers are mandatory.

## 4. GPU data contracts (byte-exact with Godot — ADR-0008)

All little-endian. TS writers: `packages/core/src/layout/structs.ts`
(unit-tested offsets). WGSL declarations must match.

### 4.1 `Vertex` — 32 bytes (storage buffer)

| Offset | Field | Type |
|---|---|---|
| 0 | position | vec3⟨f32⟩ |
| 12 | normal_z | f32 |
| 16 | uv | vec2⟨f32⟩ (atlas space) |
| 24 | normal_xy | vec2⟨f32⟩ |

### 4.2 `Triangle` — 48 bytes (storage buffer)

| Offset | Field | Type |
|---|---|---|
| 0 | indices | uvec3 |
| 12 | slice | u32 |
| 16 | min_bounds | vec3⟨f32⟩ |
| 28 | cull_mode | u32 (0 disabled, 1 front, 2 back) |
| 32 | max_bounds | vec3⟨f32⟩ |
| 44 | pad1 | u32 |

### 4.3 `Light` — 128 bytes (storage buffer)

| Offset | Field | Type |
|---|---|---|
| 0 | position | vec3⟨f32⟩ |
| 12 | type | u32 (0 dir, 1 omni, 2 spot, 3 area) |
| 16 | direction | vec3⟨f32⟩ |
| 28 | energy | f32 |
| 32 | color | vec3⟨f32⟩ |
| 44 | size | f32 |
| 48 | range | f32 |
| 52 | attenuation | f32 |
| 56 | cos_spot_angle | f32 |
| 60 | inv_spot_attenuation | f32 |
| 64 | indirect_energy | f32 |
| 68 | shadow_blur | f32 |
| 72 | static_bake | u32 (bool) |
| 76 | pad | u32 |
| 80 | area_width | vec4⟨f32⟩ |
| 96 | area_height | vec4⟨f32⟩ |
| 112 | area_texture_rect | vec4⟨f32⟩ |

### 4.4 `ClusterAABB` — 32 bytes; `Seam` — 16 bytes (`uvec2 a; uvec2 b`)

### 4.5 `BakeParameters` — 128 bytes (uniform, group 0 binding 0)

| Offset | Field |
|---|---|
| 0 | world_size vec3 + bias f32 |
| 16 | to_cell_offset vec3 + grid_size i32 |
| 32 | to_cell_size vec3 + light_count u32 |
| 48 | env_transform mat3x4 (3 columns × vec4, 48 B) |
| 96 | atlas_size ivec2 + exposure_normalization f32 + bounces u32 |
| 112 | bounce_indirect_energy f32, shadowmask_light_idx i32, transparency_rays u32, supersampling_factor f32 |

### 4.6 `Params` — 32 bytes (uniform, group 2 binding 0, **dynamic offset**)

| Offset | Field |
|---|---|
| 0 | atlas_slice u32, ray_count u32, ray_from u32, ray_to u32 |
| 16 | region_ofs ivec2, probe_count u32, denoiser_range u32 |

### 4.7 `DenoiseParams` — 32 bytes (uniform)

spatial/light/albedo/normal bandwidths (f32), half_search_window i32,
filter_strength f32, slice_count u32, pad u32.

### 4.8 `RasterPushConstant` — 64 bytes (uniform, group 2 binding 0, dynamic offset)

The push constant of `lm_raster.glsl` (std430). Note `atlas_size` is
**float2** here, unlike `BakeParameters.atlas_size` (int2). Writers:
`writeRasterPushConstant`; pinned by `test/structs.test.ts`.

| Offset | Field | Type |
|---|---|---|
| 0 | atlas_size | vec2⟨f32⟩ |
| 8 | uv_offset | vec2⟨f32⟩ (−0.5/atlas half-pixel quirk) |
| 16 | to_cell_size | vec3⟨f32⟩ |
| 28 | base_triangle | u32 |
| 32 | to_cell_offset | vec3⟨f32⟩ |
| 44 | bias | f32 |
| 48 | grid_size | vec3⟨i32⟩ |
| 60 | pad2 | u32 |

## 5. Canonical WGSL binding map

Mirrors `lm_common_inc.glsl` with the deltas called out (ADR-0005).

### group 0 — shared base set (all kernels)

| Binding | Resource | Notes |
|---|---|---|
| 0 | `BakeParameters` uniform | |
| 1 | `vertices` storage (read) | `Vertex[]` |
| 2 | `triangles` storage (read) | `Triangle[]` |
| 3 | `triangle_indices` storage (read) | `u32[]` |
| 4 | `lights` storage (read) | `Light[]` |
| 5 | `seams` storage (read) | `Seam[]` |
| 6 | `probes` storage (read) | `vec4[]` positions |
| 7 | `grid` texture_3d⟨u32⟩ | rg32uint, 128³; `textureLoad` |
| 8 | `albedo_tex` texture_2d_array⟨f32⟩ | rgba8unorm |
| 9 | `emission_tex` texture_2d_array⟨f32⟩ | rgba16float |
| 10 | `linear_sampler` sampler | |
| 11 | `area_light_sampler` sampler | clamp-to-edge |
| 12 | `cluster_data` storage (read) | **PORT:** merged `u32[] indices` then `u32[]`-viewed `ClusterAABB[]` (Godot uses two buffers at 12/13) |
| 13 | *(reserved)* | kept free for future base-set additions |

### group 1 — kernel I/O

Per kernel, mirroring Godot's set 1 (e.g. dilate: 0 = dest storage image,
1 = source texture array; primary adds 2–5 position/normal/accum/shadowmask,
6 area-light atlas). See each `lm_*.wgsl` header.

Realized so far:

| Kernel | group 1 |
|---|---|
| `lm_raster` | *(none — groups 0 + 2 only; the driver binds an empty placeholder at index 1)* |
| `lm_unocclude` | 0 = `position_src` texture_2d_array (rgba32f, unfilterable-float), 1 = `unocclude_src` (same), 2 = `position_dst` storage rgba32f write, 3 = `unocclude_dst` storage rgba32f write — **PORT** ping-pong, upstream uses read_write images |
| `lm_dilate` | 0 = dest storage rgba16f write, 1 = source texture array |
| `lm_primary` | 0 = `dest_light` storage rgba16f write (driver: `light_source_tex`), **1 omitted** (upstream binds `light_dest_tex` here, "will be unused"), 2 = `source_position` texture (rgba32f, unfilterable-float), 3 = `source_normal` texture (rgba16f), 4 = `accum_light` storage rgba16f write (driver: `light_accum_tex`), 5 = `shadowmask` storage rgba8unorm write — **PORT** (ADR-0015): only used with `USE_SHADOWMASK`; the driver binds a 1×1×1 stand-in while the variant is off, 6 = area-light atlas (post-M6, not declared) |
| `lm_secondary` | 0 = `dest_light` storage rgba16f write — the ping-pong *destination* (upstream's "unused" binding, ADR-0018), 1 = `source_light` texture (the primary pass's `light_source_tex`; declared by `lm_indirect_light_inc.wgsl`, the same number in the probes kernel), 2 = `source_position` texture (rgba32f), 3 = `source_normal` texture (rgba16f), 4 = `accum_light` texture (rgba16f, sampled — **PORT** ping-pong: upstream reads and writes one read_write image), 5 = `environment` texture_2d (rgba16f, ADR-0006), 6 = area-light atlas (post-M6, not declared) |
| `lm_light_probes` | 0 = `light_probes` storage buffer **read_write** (`vec4<f32>[]`, 9 per probe, 144 B — the port's one read_write buffer; with the base set's seven that is WebGPU's core guarantee of 8 per stage exactly, ADR-0005), 1 = `source_light` texture (as above), 2 = `environment` texture_2d (rgba16f) — the same panorama at another binding number than in `lm_secondary`, which is why the include takes it as a function parameter, 6 = area-light atlas (post-M6, not declared) |
| `lm_pack_l1` | 0 = `dest_light` storage rgba16f write, 1 = `source_light` texture (sampled) — source and destination must differ (upstream SWAPs its two light textures); no pipeline override constant (an `override` nothing reachable uses is not in the module's interface, playbook §5.21) |

### group 2 — per-dispatch `Params`

Single binding 0: `Params` uniform with **dynamic offset** (256 B-aligned ring
buffer; ADR-0003). The binding declares an explicit `size` of one ring slot and
`minBindingSize` 64 B (the largest push constant, `RasterPushConstant`). Render
passes reuse it for their push constants (`RasterPushConstant`,
`RasterSeamsPushConstant` — same mechanism); a pipeline layout's index is the
`@group()` index, so render pipelines carry an empty placeholder layout + bind
group at index 1.

## 6. Outputs

- Lightmaps: per-slice `Uint16Array` (rgba16float), plus `meshRects` (slice,
  offset, scale in atlas UV terms) — directly consumable as WebGPU textures or
  convertible by `@lightmapper/io` to PNG (tonemapped) / EXR (HDR).
- Direct light (M3, `bakeDirectLight`): `lightmap` is Godot's
  `light_accum_tex` after the primary pass (the static lights' direct
  contribution, `exposure_normalization` applied — what later passes
  accumulate into); `lightSource` is `light_source_tex` (every light × its
  `indirect_energy`, the bounce and probe passes' input — upstream's
  `2_light_primary_*.exr` dump). Alpha is 1 where the kernel stored a texel
  and 0 where the atlas is empty.
- Indirect light (M4, `bakeIndirectLight`): `lightmap` is `light_accum_tex`
  after the secondary pass — direct + bounces (§5, ADR-0018 for how it
  accumulates across ray chunks); `directLight` is the same texture right
  after the primary pass, so `lightmap − directLight` is the indirect
  contribution; `lightSource` as above. With `bakeDirectionalSH` there are
  four entries per atlas slice, after `lm_pack_l1.wgsl`: L0 as stored by
  the bounce pass, and L1n1 / L1n0 / L1p1 each as
  `clamp(c / (L0·8 + 1e-6) + 0.5, 0, 1)` — the format the renderer samples
  (it reconstructs `L0·4·(p − 0.5)`), kept as upstream writes it.
- Probes (M4): `positions` (xyz per probe) and `sh9` — 9 coefficients × rgb
  per probe, 27 floats, in Godot's order (L0, L1n1 (y), L1n0 (z), L1p1 (x),
  L2n2, L2n1, L20, L2p1, L2p2), already scaled by the kernel's
  `4 / ray_count`. With probe generation disabled the bake still carries
  Godot's 8 bounds-endpoint probes after the user's.
  `probeIrradiance` / `probeIrradianceOverPi` (`core/scene/probe-sh.ts`)
  evaluate them with the renderer's own math — consumer-side helper, not a
  port of lightmapper code.
- Shadowmasks (optional): r8 per slice.

## 7. Naming & style

- Files `lowercase-dash`; WGSL `snake_case` matching GLSL; TS `camelCase`,
  exported types `Gpu*` for wire structs (`GpuVertex`, …).
- Keep Godot's function names in WGSL comments next to ports
  (`// trace_ray()` etc.) to make diffs against upstream reviewable.
