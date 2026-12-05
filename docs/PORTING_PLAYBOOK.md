# Porting playbook

*The manual for porting Godot's lightmapper units into this repo — written for
AI agents and humans doing the porting. Read the relevant section **before**
touching a kernel or CPU function. The reference implementation is always the
Godot source at the pinned commit — never intuition.*

Reference checkout commands: `AGENTS.md § Godot reference source`.
Pinned commit: `67421f36e5069e62573c44beb8dd2f8f91e065b0` (master 2026-11-20;
4.5-stable has identical layout except `lm_area_lights_inc.glsl`).

---

## 1. Non-negotiable rules

1. **Fidelity.** Port behavior exactly, including quirks (mark `// GODOT-QUIRK:`).
   Improvements require an ADR *before* implementation.
2. **Provenance header.** Every ported file begins with upstream path, commit,
   license pointer. Copy the format from `packages/shaders/wgsl/lm_dilate.wgsl`.
3. **Float32 discipline.** Godot's floats are binary32. In TS: `Float32Array`
   storage; `Math.fround` for intermediates that matter (hashing, bias math,
   grid coordinates). Hashes always via `murmur3OneFloat` (it narrows).
4. **Wire format.** Struct layouts are frozen (DESIGN §4, ADR-0008). Do not
   reorder, do not repad.
5. **Scope.** One kernel / one CPU function per PR. No drive-by refactors of
   unrelated units.

## 2. Unit inventory & tracking

### 2.1 Shaders (WGSL ports)

| Target file | Godot source | Kernel | Workgroup | Difficulty | Gotchas |
|---|---|---|---|---|---|
| `lm_raster.wgsl` (+split variant) | `lm_raster.glsl` | gbuffer raster (vertex+fragment) | raster | M | **DONE (M2)** — split passes are two fragment entry points (ADR-0004 note); `dpdx/dpdy` for texel size; half-pixel uv_offset; `FA_SMOOTHEN_POSITION`; wireframe→edge expansion (ADR-0007); flat varyings; vertex pulling |
| `lm_blendseams_lines.wgsl` | `lm_blendseams.glsl#lines` | raster | raster | M | line-list; seams indexing (`seam_subidx` 0..3 pairing); push constants per draw |
| `lm_blendseams_triangles.wgsl` | `lm_blendseams.glsl#triangles` | raster | raster | E | z-mask draw; blend=0 |
| `lm_secondary.wgsl` | `lm_compute.glsl#secondary` | compute | 8×8 | H | `trace_indirect_light` full path loop; `depth -= 1` transparency juggling; Russian roulette; emission × albedo_alpha.a; `USE_LIGHT_TEXTURE_FOR_BOUNCES` → override constant (ADR-0015); reads `source_light` = the M3 `lightSource` readback; env equirect mapping. Note `trace_indirect_light` calls `trace_direct_light(…, false, …)` — the hard-shadow branch with `p_position` reassignment |
| `lm_unocclude.wgsl` | `lm_compute.glsl#unocclude` | compute | 8×8 | M | **DONE (M2)** — ping-pong instead of read_write rgba32f images (sampled sources + write-only destinations); `bias×10` quirk; store mask into unocclude.r; validated analytically by `tools/verify-demo-remote.py` |
| `lm_primary.wgsl` | `lm_compute.glsl#primary` | compute | 8×8 | H | **DONE (M3)** — traversal via `lm_trace_inc.wgsl` (+`trace_ray_closest_hit_triangle_albedo_alpha`); `trace_direct_light` and its helpers in `lm_direct_light_inc.wgsl`; `Params` from `lm_params_inc.wgsl`. SH L1 and shadowmask variants are override constants (ADR-0015) — compiled, not yet executed (their driver support is M4/M5 work). Reproduces the upstream defects §9.1–9.3 on purpose. Verified analytically: 9 micro-scenes + fixture regions, 0 mismatches (`verify-demo-remote.py --stage m3`) |
| `lm_light_probes.wgsl` | `lm_compute.glsl#light_probes` | compute | 64×1×1 | M | one invocation per probe; SH L2 table; accumulate across dispatches when `ray_from > 0`; final-chunk `×4/ray_count`; `generate_sphere_uniform_direction` still to port (the direction generators are the one piece of lm_compute.glsl's common section M3 did not need) |
| `lm_pack_l1.wgsl` | `lm_compute.glsl#pack_coeffs` | compute | 8×8 | E | divide-by-8L0 quirk; clamp + 0.5 |
| `lm_dilate.wgsl` | `lm_compute.glsl#dilate` | compute | 8×8 | E | **DONE — reference example** |
| `lm_denoise.wgsl` | `lm_compute.glsl#denoise` | compute | 8×8 | H | JNLM: verbatim constants; patch window 3; feature weights; SH 4-slice mode (`×4` L0 delta); region chunking (size/2 for SH); keep MIT attribution block |

(`lm_area_lights_inc.glsl` is master-only — port only with area-light support,
post-M6.)

### 2.2 CPU functions (TS ports into `packages/core`)

| Target module | Godot source (function) | Difficulty | Gotchas |
|---|---|---|---|
| `math/hash.ts` | `hashfuncs.h` | — | **DONE** (bit-exact, reference-vector tested) |
| `layout/structs.ts` | `lightmapper_rd.h` structs | — | **DONE** (offset-tested) |
| `atlas/pack.ts` | `_blit_meshes_into_atlas`, `Geometry2D::partial_pack_rects` | M | bruteforce size loop; `mem_used = w·h·slices` minimization; `+1` centering offset; padding scaling with supersampling |
| `accel/dedup.ts` | vertex dedup loop in `_create_acceleration_structures` | M | exact `vertexHash`; equality must compare all 8 floats; UV pre-transform `uv2 * uv_scale + uv_offset` happens *before* dedup |
| `accel/seams.ts` | edge/seam detection | M | `edgeHash` (no fmix); canonical edge ordering (`b < a` swap incl. normals & indices); `seam_found` guard; per-slice counts |
| `accel/grid.ts` | `_plot_triangle_into_triangle_index_list` | M | recursive 8-way; `triangle_box_overlap` port (core/math/geometry_3d.h — read it!); `cell_index = x + y·g + z·g²`. A lone flat mesh can fall exactly on the split planes and plot nothing — upstream fragility, §9.5 (the driver refuses such a bake with an explanation) |
| `accel/clusters.ts` | `_sort_triangle_clusters` | M | median split on longest axis; `next_pow2(count/2)` lower-bounded by cluster size; cluster indices layout for merged buffer (ADR-0005) |
| `accel/bounds.ts` | AABB merge/grow | E | grow by 0.1; include probe positions |
| `driver/*.ts` | `bake()` stage graph | H | M2+M3 subset ✅ — one orchestrator (`bake.ts`: CPU steps, then `createGpuBake` shared state → `stages/gbuffer.ts` → `stages/direct-light.ts`), entered through `bakeGBuffer` / `bakeDirectLight` (ADR-0017); region loop with submit + `onSubmittedWorkDone` per region (ADR-0009), `markSynced` on the params ring after each; validation scopes per unit (`error-scope.ts`). Still to port with M4+: ray-chunk loops, texture ping-pongs (`SWAP`s), probe buffer retrieval. Unit-tested against a recording fake device (`test/m3-driver.test.ts`) |
| `driver/readback.ts` | `texture_get_data` usage | M | 256 B row alignment; rgbah/rgba8 decode; per-slice staging buffers |
| `lights.ts` | `add_*_light` field packing | E | `size = tan(angular_distance)`; `inv_spot_attenuation = 1/attenuation`; area fields unused until post-M6 |
| `unwrap/index.ts` | `xatlas_unwrap/register_types.cpp` | E | watlas options: `fixWinding`, `padding 1`, `maxChartSize 4094`, `blockAlign`, `texelsPerUnit 1/texelSize`; normalize UVs by atlas dims; degenerate-triangle epsilon filter |

### 2.3 Engine helpers to port (as needed, into `core/src/math/`)

- `Geometry3D::triangle_box_overlap` (core/math/geometry_3d.h) — needed by
  grid plotting; port the exact SAT variant Godot uses.
- `AABB` ops used above (expand_to, merge_with, get_longest_axis_index,
  grow_by) — trivial; keep f32 semantics.
- `Math::next_power_of_2`, `nearest_power_of_2_templated`,
  `division_round_up` — one-liners.
- `SortArray` semantics: JS `Array.prototype.sort` is fine *only* where the
  comparator is a total order on the sorted key (it is, in our uses — key
  equality must preserve relative order only for `triangles.sort()` by slice;
  verify stability requirements case-by-case, prefer explicit stable sorts).

## 3. GLSL → WGSL cheat sheet

| GLSL | WGSL | Notes |
|---|---|---|
| `layout(local_size_x=8, local_size_y=8)` | `@compute @workgroup_size(8, 8)` | probes: `(64,1,1)` |
| `layout(set=s, binding=b)` | `@group(s) @binding(b)` | binding map: DESIGN §5 |
| push constants | group 2 binding 0 uniform + dynamic offset | ADR-0003; keep struct bytes identical |
| `gl_GlobalInvocationID.xy` | `@builtin(global_invocation_id) gid` | |
| `texelFetch(tex, ivec3(p, layer), 0)` | `textureLoad(tex, p, layer, 0)` | WGSL OOB → zero; keep explicit bounds checks where GLSL relied on them |
| `textureLod(sampler2DArray(t, s), uvw, 0)` | `textureSampleLevel(t, s, uv, layer, 0)` | |
| `imageLoad/Store(img, ivec3(p, layer))` | `textureLoad/Store(img, p, layer)` | storage textures. `read_write` is NOT portable (Dawn: "RGBA32Float does not support storage texture access ReadWrite") — bind a sampled source + a write-only destination (ping-pong), see `lm_unocclude.wgsl` |
| `findLSB(x)` | `firstTrailingBit(x)` | |
| `textureLod(sampler2DArray(albedo_tex, linear_sampler), vec3(uv, float(layer)), 0)` | `textureSampleLevel(albedo_tex, linear_sampler, uv, layer, 0.0)` | explicit LOD → valid in compute (`textureSample` is fragment-only); bilinear, so uncovered (alpha 0) texels next to a chart bleed in — §9.4 |
| `float(value / 4294967296.0)` (uint ÷ float) | `f32(*value) / 4294967296.0` | GLSL's uint→float conversion in mixed arithmetic is implicit; WGSL has none |
| `hash(ivec3 component)` (int argument) | `hash(bitcast<u32>(seed.x))` | int↔uint argument passing is implicit in GLSL |
| `vec3 x = cond ? a : b;` picking a helper **parallel to the input** | keep as-is, mark `GODOT-QUIRK` | the test is on the *signed* component (`p_normal.y < 0.777`): a normal facing straight down makes `normalize(cross(n, aux))` NaN — §9.2 |
| `float f;` left undefined on an early `return` | WGSL zero-initializes `var f: f32;` | harmless for every caller so far; say so in a PORT note |
| `out vec3 r_v` written in some branches only | `*r_v = …` through `ptr<function, vec3<f32>>` | the pointer targets a `var` in the *caller* — writes survive early returns, as `out` does |
| reserved words (`type`, `size`, `range`, `filter`, `from`, `pad`, …) | suffix `_` | `type_`, `size_`, `range_`, `from_`, `pad_` |

Layout equivalence (why our bytes match): WGSL aligns `vec3<f32>` to 16 and
`vec2<f32>` to 8 exactly like std140/std430 for these struct shapes. Every
Godot vec3+scalar pair packs into one 16 B row. Keep new fields following the
same pattern and re-run the struct tests.

## 4. Porting procedure (per unit)

### 4.1 Shaders

1. Read the GLSL top-to-bottom, including comments (they encode intent and
   paper references — copy them).
2. Create `packages/shaders/wgsl/lm_<name>.wgsl` with the provenance header.
3. Translate mechanically via §3; keep function names and order identical
   (`trace_ray`, `trace_direct_light`, …) so diffs against upstream review.
4. Mark quirks `// GODOT-QUIRK:` and deviations `// PORT:`.
5. `npm run check:shaders` locally (or rely on CI) — must validate under naga
   with core capabilities.
6. Update the status table in `packages/shaders/README.md`.

### 4.2 CPU functions

1. Read the C++ incl. callees you must port alongside (§2.3).
2. Write TS with typed arrays; no classes where plain functions suffice.
3. Unit tests: bit-exact where deterministic (hashes, packing, layout);
   property tests where combinatorial (packing always fits, no overlap).
4. Where Godot depends on `HashMap` iteration order — it doesn't in the
   lightmapper's hot paths except *seam pairing stability*: seam detection
   iterates triangles in order and uses first-inserted edge wins; replicate
   with insertion-ordered maps (JS `Map` is insertion-ordered — good).

### 4.3 Define variants (`#[versions]` / `#VERSION_DEFINES`)

Godot compiles the same GLSL with `#define MODE_X` etc. **Realized mechanism
(ADR-0015): pipeline override constants.** A variant is

```wgsl
override USE_SH_LIGHTMAPS: u32 = 0u;      // GLSL: #ifdef USE_SH_LIGHTMAPS
…
if (USE_SH_LIGHTMAPS != 0u) { … }         // GLSL: #ifdef … #endif
```

and the driver selects it with `createComputePipeline({ compute: { constants: { USE_SH_LIGHTMAPS: 1 } } })`.
The file as written is valid WGSL with every variant off, so naga
validates all of the code in CI; the shader compiler constant-folds the
dead branches. Rules learned in M3:

- Use `u32`, not `bool`: WebGPU's `constants` are numbers.
- An override does **not** remove a binding from the pipeline interface. A
  variant that adds a resource (`USE_SHADOWMASK` → binding 5) keeps that
  binding in every layout; with the variant off the driver binds a 1×1×1
  stand-in texture.
- Godot's `#VERSION_DEFINES` *values* (`#define CLUSTER_SIZE 16`) remain
  what they were: fixed knobs become `const`s.
- The string-substitution sketch that used to live here (a `// DEFS:` marker
  block) was not needed and is not implemented.

### 4.4 Driver wiring

Kernels never touch WebGPU directly — the driver owns devices, buffers,
layouts, bind groups, dispatch loops and readback, mirroring the C++ `bake()`
flow stage by stage. When wiring a new kernel:

1. Add pipeline + bind group construction next to its siblings.
2. Wire the stage into the region/ray-chunk loops with progress fractions
   copied from Godot's `p_step_function` calls (they define the UX).
3. Respect ping-pong texture swaps (`SWAP(light_accum_tex, light_accum_tex2)`
   etc.) — these are load-bearing for denoise/dilate/pack ordering.
4. Pure arithmetic (region tiling, ray-count clamp, progress fractions)
   lives in exported functions next to the stage so it is unit-testable
   (`stages/direct-light.ts`: `planRegions`, `clampRayCount`,
   `directLightProgress`); the GPU loop only consumes their plan.
5. A loop that awaits between dispatches must `ring.markSynced()` after
   each `onSubmittedWorkDone()` — the ring is sized for one submit.
6. Godot binds resources a kernel never reads ("will be unused") because
   GLSL sets must be complete. WebGPU only needs *statically used*
   bindings: declare what the kernel reads, skip the rest, and say so in
   the kernel header so the binding map stays auditable.

## 5. WebGPU-specific hazards (the §5 of the research report, expanded)

1. **G-buffer split pass** (ADR-0004): pass A {position, unocclude} 32 B,
   pass B {normal}. Two pipelines via define. Same clear values (0,0,0,0) and
   depth 1.0/0? — Godot clears color to 0 and depth 1.0 with compare `LESS`;
   replicate exactly (`depthClearValue: 1.0`).
2. **Params ring buffer**: 256 B-aligned slots (min uniform offset alignment);
   write with `queue.writeBuffer` at `slot * 256`; bind with dynamic offset.
   Writes happen at *encode* time, so a slot is only stable until the ring
   hands it out again: size the ring for every write of one submit (the
   G-buffer stage uses two per slice) and call `markSynced()` after
   `await onSubmittedWorkDone()`. `ParamsRing.next()` throws instead of
   wrapping — the original default silently corrupted bakes above 128
   atlas slices.
3. **Dispatch ordering**: WebGPU executes dispatches in order within a pass —
   probe/accum read-modify-write across dispatches is safe. Textures used as
   read_write in the *same* pass are fine; do not alias dest/source.
4. **Readback**: `bytesPerRow` must be 256-aligned (`roundUp(width *
   bytesPerPixel, 256)`); copy per layer view into a staging buffer, `mapAsync`
   after `onSubmittedWorkDone`, strip padding.
5. **Storage textures**: bind as `TEXTURE_ATTACHMENT`? No — `STORAGE_BINDING |
   TEXTURE_BINDING` as needed; render-pass targets are separate texture views.
   Godot's `texture_create_shared_from_slice` → `texture.createView({
   dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 })`.
6. **Blend state for seam pass**: color = {srcFactor:'src-alpha',
   dstFactor:'one-minus-src-alpha'} with alpha = {srcFactor:'zero',
   dstFactor:'one'} (matches Godot's override), on rgba16float.
7. **Depth format**: depth32float; `depthWriteEnabled: true`, compare 'less'.
8. **Vertex pulling**: reading storage buffers in the vertex stage is core —
   but keep an indexed-draw fallback path behind a capability flag.
9. **Texture usage transitions**: WebGPU computes usage per pass; a texture
   used as storage in one pass and sampled in the next needs both usages set
   at creation and views built per usage (`STORAGE_BINDING` view vs
   `TEXTURE_BINDING` view of the same GPUTexture).
10. **Validation errors never throw.** An invalid pipeline/bind group/draw
    is a silent no-op that reports to the console — the bake "succeeds"
    with empty textures. Every stage runs inside
    `device.pushErrorScope('validation')` and rejects on the first error
    (`runGBufferStage` shows the pattern). Do the same for new stages; the
    M2 bugs below were all invisible until that scope existed.
11. **Pipeline-layout indices are `@group()` indices.** A kernel using
    groups 0 and 2 needs `[base, empty, params]` — and a bind group (even
    an empty one) set for *every* slot, or draws fail with "No bind group
    set at group index 1".
12. **Dynamic-offset bindings need an explicit `size`** (one ring slot);
    with the default whole-buffer range every non-zero offset is out of
    bounds.
13. **Texture `dimension`** must be set (`'3d'` for the grid) — the default
    is a 2D array, and a `'3d'` view of it is a validation error.
14. **NDC handedness** — see the Y-flip row in §3. Applies to every raster
    kernel (`lm_raster`, later `lm_blendseams_*`).
15. **Winding is semantics.** Godot's front faces are *clockwise*; the
    kernels derive `face_normal` (bias direction, tangents) and `trace_ray`'s
    front/back from it, exactly like `SurfaceTool::generate_normals()`
    (`Plane(v0, v1, v2, CLOCKWISE)` = `-(v1-v0)×(v2-v0)`). Mesh inputs follow
    that contract (DESIGN §1) and so does `flatFaceNormal`; a mesh wound the
    other way is lit from its back side.
16. **Bind only what the kernel reads.** Godot's uniform sets are complete
    because GLSL requires every declared binding; WebGPU requires only
    *statically used* ones. `lm_primary` does not declare upstream's binding
    1 (`source_light`, "will be unused"), so the driver allocates no
    `light_dest_tex` for the primary pass. Keep such omissions in the kernel
    header — the binding map in DESIGN §5 stays auditable against upstream.
17. **An override constant does not prune bindings** (ADR-0015): a variant
    gated by `override USE_SHADOWMASK` keeps its storage texture in every
    pipeline layout, so the bind group must always supply *something* valid
    there (a 1×1×1 stand-in while the variant is off).
18. **Error scopes must pop exactly once.** The M2 stage popped again in its
    failure path after the pop had already reported the error — harmless on a
    private device, but on a caller-owned device with its own scope pushed it
    consumed the *caller's* scope. `withGpuValidation` tracks the open scope
    (`error-scope.ts`, pinned by tests against a recording fake device); new
    stages go through it instead of hand-rolling push/pop.
19. **Awaiting between dispatches changes the params-ring contract.** The
    G-buffer stage writes all its params, submits once, and syncs the ring
    once. A region loop submits per region: `markSynced()` must follow every
    `onSubmittedWorkDone()`, or the ring throws (`ParamsRing` refuses to
    wrap).
20. **The verification box is shared.** Its disk filled up during M3 (other
    projects' artifacts); SFTP then lands zero-byte uploads and `paramiko`
    raises a baffling "size mismatch in put". The script now checks free
    space first (`require_disk_space`). When a run misbehaves, check `df`
    before anything else — but then keep looking for the real cause: two
    "flaky GPU" symptoms seen during that episode were not flaky at all.
    One was a deterministic bug (§9.5) and the other a misread diagnostic.
    A full-readback hash (`tools/selfcheck`-style: FNV + sum over every
    f16 word, same bake at several positions in a page, across page loads)
    settles determinism in a minute; three such runs agreed bit for bit.

## 6. Memory & performance notes

- Destroy stage targets as soon as their last consumer runs (raster targets
  after unocclude; source/dest light textures after final dilate) — improves
  on Godot which frees at the end.
- Keep dispatch loops chunked (R5); make `raysPerPass` adaptive: start at
  Godot's 4; on desktop adapters (no `powerPreference: 'low-power'`) default
  to 16–64 and reduce on `device.lost`/slow-region heuristics.
- Avoid `DataView` in hot loops after correctness is proven — swap in
  typed-array views during M6 polish only (keep behavior identical; tests
  guard this).
- Measured on the verification box (SwiftShader, 3 vCPU), to plan runs by:
  the fixture's G-buffer stage ≈ 5 s; its direct-light stage ≈ 127–193 s at
  the `low` preset (≈ 400 k covered texels × 32 shadow rays, one submit per
  512² region); the nine micro-scenes ≈ 1 min in total. The cost is in the
  shadow rays, so a micro-scene is the cheap way to probe a kernel path and
  the fixture bake is the expensive confirmation.
- Upstream's soft-shadow early inference (§9.2) means only the first half of
  each sample's soft rays is ever traced: a soft light costs
  `16 × ray_count / 32` rays per texel (low 16, medium 64, high 256,
  ultra 1024).

## 7. Golden testing against native Godot (on-demand)

**Step 0 — no GPU needed (run this first).** `python3 tools/verify-demo-remote.py`
(after `npm run build:demo`) runs the demo's M2 stage on the verification
box's chrome-headless-shell with SwiftShader WebGPU and checks the result
*analytically*. `--stage m2` (default) checks the G-buffer against the
fixture geometry: wall positions exact to < 0.01 texel, the edge-expansion
ring covered without bleed, and the un-occlusion mask predicted for every
floor texel. `--stage m3` checks the direct lightmap against closed-form
lighting expectations (`tools/selfcheck/m3-direct-light.js`): three fixture
regions (the omni attenuation law on the ceiling and on the front wall, the
short box's umbra) and nine micro-scenes, one per code path of
`trace_direct_light` — directional, hard shadow, spot cone + rim, range
cut-off, the transparency chain, light masks / exposure, the up/down-facing
shadow asymmetry, and a Vogel-disk penumbra against a Monte-Carlo replay of
the kernel's own sampling. It only needs `SSH_HOST/SSH_USER/SSH_PASSWORD`
from the environment. A failing run means a driver bug or a regression in a
kernel; a passing M3 run says the direct lighting equals the *math* on
software WebGPU — it still says nothing about parity with a real GPU or
with native Godot; that is what the goldens below are for. Extend the
self-check when a new stage lands, and keep its harness executable against
a stub in CI (`packages/core/test/m3-selfcheck-harness.test.ts`): a typo
there costs a 3-minute remote round trip.
Once the Pages deploy is green, point it at the published build instead —
`--url https://mode777.github.io/lightmapper-web/` — which is the only
check that the *deployed* site works (asset URLs, worker, embedded shaders),
not just the local one.

Reading a `--screenshot` of it: the capability swatch comes out **white** —
already so in the M2 build, at page load, before any bake, while a 2D canvas
in the same frame is captured correctly. That is how a WebGPU canvas
photographs in chrome-headless-shell + SwiftShader, not a probe failure (the
"WebGPU is working." line and the checks are the evidence). And the page's
own Run button bakes at the select's default, medium (128 rays, about 6
minutes on the box), where `--stage m3` asks for `quality=low` (32 rays,
about 2 minutes): a slower bake from the button is not a regression.

1. Build a headless Godot (or use a desktop install) at the pinned commit;
   uncomment `#define DEBUG_TEXTURES` in `lightmapper_rd.cpp` — it saves
   numbered EXRs per stage (`0_albedo_*`, `1_position_*`, `2_light_primary_*`,
   `4_light_secondary_*`, `5_dilated_*`, `5_blendseams*`, `6_lightprobes.exr`)
   under `res://`.
2. Bake the fixture scene (same meshes/lights/options as the repo fixture,
   defined in `demos/cornell/src/fixture.ts` — keep it in lock-step).
3. Export the upload buffers too: add a temporary dump after
   `_create_acceleration_structures` (vertex/triangle/index/cluster/grid
   arrays) — byte-compare with our packed buffers (ADR-0008 makes this exact).
4. Store dumps out-of-band (git-ignored `golden/`), compare with a small
   script: max-abs-diff + RMSE thresholds per stage (suggest: buffers
   identical; EXRs RMSE < 1e-3 relative for pre-denoise stages, perceptual
   eyeball for final).
5. Never make golden dumps a CI gate (no GPU in CI — ADR-0011); run this when
   porting M2/M3/M5 or after risky changes.
6. When a golden for the primary pass (`2_light_primary_*.exr`) disagrees
   with ours, read §9 before suspecting the port: ceilings without shadows,
   the half-traced soft shadows, silhouette light leaks and junction leaks
   are all *upstream* behavior the port reproduces. Our `lightSource`
   readback is the texture that dump comes from.

## 8. Reviewer checklist (for humans reviewing agent PRs)

- [ ] Provenance header present and correct
- [ ] No struct/binding map drift (DESIGN §4/§5)
- [ ] Quirks marked, not silently "fixed"
- [ ] Float32 discipline maintained
- [ ] Tests added/extended for deterministic logic
- [ ] Roadmap checkbox + shader status table updated
- [ ] If demo-visible: PR body mentions what to verify on Pages

## 9. Upstream defects the M3 port reproduces on purpose

Rule 1 says port the behavior, quirks included. These are not odd tastes
but outright bugs in `lm_compute.glsl` at the pinned commit (the first two
are still in upstream's `4.6` branch). They are marked `// GODOT-QUIRK:` in
the kernels, pinned by `tools/selfcheck/m3-direct-light.js` so that a
change is deliberate (ADR-0016), and listed here because anyone comparing
against native Godot will meet them.

**9.1 — no direct shadows on surfaces facing straight down.**
`trace_direct_light` builds its anti-aliasing frame with
`aux = p_normal.y < 0.777 ? up : right`. The test is on the *signed* y, so a
normal of exactly `(0, −1, 0)` — every flat ceiling — picks `up`, which is
antiparallel to it: `normalize(cross(n, aux))` is `normalize(0)` = NaN, the
NaN reaches every shadow ray's origin, `trace_ray` misses, and the penumbra
stays 1 for every light. Ceilings are always fully lit, whatever hangs below
them. (The sibling `generate_ray_dir_from_normal` uses `abs()` and is fine;
the same expression for `light_aux` degenerates for a ray pointing exactly
straight down, i.e. the single texel right under a light.) Evidence: mirror
scenes — a floor under a box that hides the light is exactly 0 on 13,680
texels, its exact mirror on a ceiling is the unshadowed value on 13,689; in
the demo fixture the lamp panel casts no shadow on the ceiling, which is
exactly what the first M3 verification run flagged.

**9.2 — soft shadows trace only half of their rays, and NaN below 32 rays.**
The early-inference optimization counts *traced rays*, not shadowed samples
(`soft_shadow_hits += 1` on a hit and on a miss alike), so
`soft_shadow_hits == j` is always true at the check and the "assume totally
lit" branch always fires after half the per-sample rays. The "totally dark"
branch is unreachable; only the first half of each AA sample's Vogel rays is
ever traced (low: 1, medium: 4, high: 16, ultra: 64 per sample). With
`ray_count` in 16–31 the check fires at `j == 0` before any ray is traced
and the `power / float(power_accm)` average divides 0 by 0: NaN lightmaps
for lights with `size > 0`. Godot's presets never go below 32, and
`clampRayCount` keeps Godot's 16–8192 clamp, so the demo offers the presets
only.

**9.3 — light leaks of about one occluder texel at silhouettes.** The
shadow ray reads the occluder's albedo **bilinearly** at the hit, and the
albedo atlas is zero (alpha 0) wherever no chart covers a texel. A hit
within about one of the *occluder's* lightmap texels of its chart edge
reads alpha < 1, counts as partly transparent, and the ray continues to the
light. Seen from a light, this is a band along every direction that grazes
an occluder edge (with the light on the axis of a box: its two diagonals).
Evidence: the Monte-Carlo penumbra check read +0.05 too lit across the
transition until the occluder's albedo was made fully opaque
(`albedoOnUv2`), after which the mean deviation was −0.0035 over 105 texels.
Keep occluders in analytic checks opaque or edge-free.

**9.4 — three ordinary lightmapper leaks**, noted so they are not mistaken
for port bugs. (a) Near a wall–ceiling junction a shadow ray that meets the
ceiling within `bias` of its origin has that hit rejected
(`r_distance > bias`) — the top texel row of a wall leaks. (b) Where a
shadow ray passes within the AA jitter of a seam between two quads (in the
fixture: the diagonal where the directional light's ray grazes the
ceiling/left-wall edge) some of the 16 samples slip through. (c) Floor
texels within `texel_size × denoiser_range` of an occluder's base are
pushed out by the un-occlusion kernel and end up lit — a band about 0.37
world units wide along every occluder wall in the fixture-scale scenes,
independent of the shadow mode. (a) and (b) are why `frontWallLit` in the
self-check keeps clear of the junction strip and that diagonal.

**9.5 — a lone flat mesh can vanish from the acceleration grid.** The grid
plot (`_plot_triangle_into_triangle_index_list`) recurses by halving the
acceleration bounds. For a scene that lies in a single plane the bounds are
symmetric about that plane — the mesh's own — so its triangles sit exactly
on a split plane at *every* level, and whether
`triangle_box_overlap` accepts the touching child cells is decided by a few
float32 rounding units (`position + quarter_size` and `p − center` do not
invert each other exactly; the SAT test is `min > half`, touching passes
only when the rounding agrees). The outcome flips from case to case:

| scene (one quad) | with Godot's 8 endpoint probes | without |
|---|---|---|
| wall, plane z = −2 | **0** triangles plotted | 15,106 indices |
| floor, plane y = 0 | 30,196 | 30,200 |
| wall, plane x = +2 | 15,110 | **0** |

The probes are the ones `LightmapGI::_bake` creates even with probe
generation *disabled* ("generate 8 probes on bound endpoints"); upstream
feeds them to the lightmapper, which widens its bounds to them before the
fixed 0.1 grow — moving the bounds off round values. So this is upstream
behavior with the same arithmetic (op-for-op f32, the M1 port). In Godot
the empty index buffer is uploaded and the bake runs without a single ray
hit — no shadows, no un-occlusion, silently. WebGPU rejects the empty
binding; the M2 code reported that as "Binding size for [Buffer
…] is zero", which hides the cause. `createGpuBake` now refuses up front
with an explanation (`lone-flat-mesh.test.ts` pins the plot outcomes and
the refusal). A fix — e.g. widening the bounds by one ulp per axis, or a
tolerance in the plot's overlap test — is an algorithm change and needs an
ADR.
