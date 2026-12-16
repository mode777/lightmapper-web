# Architecture

*Last updated: 2026-12-15 (showcase page + HDRI input, ADR-0026). Keep this document current with reality.*

## 1. Mission & non-goals

**Mission:** a standalone, MIT-licensed, browser-native package that bakes
lightmap atlases and light probes on the GPU via WebGPU, feature-parity with
Godot 4.5's RD lightmapper for the features that matter on the web.

**Non-goals:**

- being a renderer (we only *bake*; consuming the lightmaps is the app's job),
- hardware ray tracing (Godot's lightmapper doesn't use it either),
- running inside a Godot web export (impossible by design; that's why this repo exists),
- a CPU/WebGL2 fallback path (may be delegated to other packages via adapters later),
- exhaustive e2e/browser test automation (visual verification via Pages instead — see `ROADMAP.md §Verification`).

## 2. System shape

```
                        ┌──────────────────────────────────────────────────────────┐
                        │                      Browser (main thread)               │
                        │                                                          │
  glTF / raw buffers ──▶│  @lightmapper/io: GLB/.gltf → BakeScene (M6)             │
                        │   + @lightmapper/unwrap (importer path, worker)          │
                        │                                                          │
                        │  BakeScene (packages/core)                               │
  meshes, lights,       │   ├── MeshInput: positions/normals/uv2/indices           │
  probes, environment   │   │     + albedoOnUv2 / emissionOnUv2 images             │
                        │   │     (rendered by packages/gbuffer or user-supplied)  │
                        │   ├── LightInput[] (directional/omni/spot[/area])        │
                        │   ├── ProbeInput[] / generateProbes(subdiv)              │
                        │   └── Environment (equirect panorama + rotation)         │
                        │                                                          │
                        │  unwrap (packages/unwrap → watlas/xatlas-wasm, worker)   │
                        │   └── uv2 = chart+pack(positions, texelSize)             │
                        │                                                          │
                        │  accel (packages/core/src/accel, Web Worker)             │
                        │   ├── vertex dedup (murmur3 float hash — bit-exact)      │
                        │   ├── seam detection (edge hash)                         │
                        │   ├── 128³ grid plotting + 16-tri clusters (AABBs)       │
                        │   └── outputs byte-exact Godot-compatible buffers        │
                        │                                                          │
                        │  atlas packer (packages/core)                             │
                        │   └── bruteforce power-of-2 rect packing → size/slices    │
                        │                                                          │
                        │  bake driver (packages/core/src/driver)                   │
                        │   ├── owns a private GPUDevice (no canvas needed)         │
                        │   ├── stage graph: raster → unocclude → primary →        │
                        │   │   secondary → probes → packL1 → denoise → dilate →   │
                        │   │   blendseams → readback                              │
                        │   ├── region-chunked dispatches, await onSubmitted…()     │
                        │   └── progress / cancellation callbacks                   │
                        │                                                          │
                        │  result → rgbah arrays / PNG downloads                   │
                        │           → the demo's viewer (M6): lightmap + probes    │
                        │           → packages/adapters (three.js …) — post-M6     │
                        └──────────────────────────────────────────────────────────┘
                                        │
                                        ▼
                        WGSL kernels (packages/shaders, group 0/1/2 binding map)
```

## 3. Package responsibilities

| Package | Responsibility | Milestone |
|---|---|---|
| `@lightmapper/core` | Scene model, atlas packing, acceleration structure, struct packing, bake driver, GPU resource management | M1–M5 ✅ |
| `@lightmapper/shaders` | WGSL kernels + shared struct declarations; consumed as source strings | M2 ✅ (dilate, raster, unocclude, common/trace includes) → M3 ✅ (primary; params + direct-light includes) → M4 ✅ (secondary, light probes, pack L1; indirect-light include) → M5 ✅ (denoise + its shadowmask twin, dilate + twin, blend-seams lines/triangles; dilate and denoise includes) |
| `@lightmapper/unwrap` | watlas wrapper with Godot's chart/pack presets | M1 |
| `@lightmapper/gbuffer` | Rasterizes albedo/emission-on-UV2 from glTF-ish materials (replaces Godot's `bake_render_uv2`) | M2 ✅ (minimal CPU rasterizer) |
| `@lightmapper/io` | glTF 2.0 input (GLB/`.gltf` → `BakeScene`, ADR-0022) and Radiance `.hdr` equirect decoding (`parseRadianceHdr`, ADR-0026) | M6 ✅ / showcase ✅ (PNG preview helpers are in core; EXR is post-M6) |
| `@lightmapper/adapters` | three.js integration helpers | post-M6 (the demo's viewer consumes the outputs directly, ADR-0024) |
| `examples/basic` | Minimal consumer app (Vite + TS) using the built packages | M7 ✅ |
| `tools/wgsl-check` | naga validation of all `.wgsl` (CI gate) | M0 ✅ |
| `demos/cornell` | The responsive GitHub Pages showcase (Cornell Box, Sponza-inspired Atrium, Suzanne HDRI Studio, glTF upload + viewer); M2–M5 stage diagnostics in a collapsed developer panel | M0 (shell) ✅ → stage cards M2–M5 ✅ → M6 ✅ → showcase ✅ (ADR-0026) |

**Package dependency graph (ADR-0025):** `shaders`, `gbuffer` and `unwrap`
are leaves (`unwrap` depends only on `xatlas-wasm`); `core` depends on
`gbuffer` and bundles `shaders` (removed from its runtime dependencies);
`io` depends on `core` and `unwrap`. Every package's root entry point exports
a curated public surface; the monorepo resolves sources through `tsconfig`
paths and Vite/Vitest aliases, while published `exports` map to built ESM +
`.d.ts` only.

## 4. Bake pipeline (port of `LightmapperRD::bake`)

Stage-by-stage mapping from Godot's `lightmapper_rd.cpp` to this repo:

| # | Godot stage | Port lives in | GPU work | Notes / deltas |
|---|---|---|---|---|
| 0 | atlas layout bruteforce | `core/src/atlas/pack.ts` | — | port `Geometry2D::partial_pack_rects` semantics; padding = `max(2, denoiserRange) × supersampling` |
| 1 | blit albedo/emission | `core/src/atlas/blit.ts` | copy | typed-array blits, rgbah emission ✅ (M2); images rendered by `@lightmapper/gbuffer` |
| 2 | acceleration structure | `core/src/accel/*` (worker) | — | byte-exact buffers; cluster indices+AABBs merged into **one** buffer (ADR-0005); worker host ✅ (M2) |
| 3 | G-buffer raster (UV2 space) | `core/src/driver/stages/gbuffer.ts` + `lm_raster.wgsl` | render | ✅ M2 — **split into two passes** (48 B/sample > WebGPU 32 B cap, ADR-0004); wireframe pass replaced by edge-expansion (ADR-0007) |
| 4 | un-occlude | `lm_unocclude.wgsl` | compute 8×8 | ✅ M2 — **ping-pong** (sampled sources → write-only destinations): read-write rgba32f storage textures are not portable (Dawn rejects them) |
| 5 | direct light | `lm_primary.wgsl` + `lm_direct_light_inc.wgsl` | compute 8×8 | ✅ M3 — Halton texel AA, Vogel-disk soft shadows, transparency via albedo alpha; SH/`shadowmask` variants as override constants (ADR-0015); one submit per ≤ region-size² block with `await onSubmittedWorkDone()` (ADR-0009); `dest_light` → `lightSource`, `accum_light` → `lightmap` (DESIGN §6); reproduces upstream's defects (playbook §9.1–9.3, ADR-0016); verified analytically against closed-form expectations (9 micro-scenes + fixture regions, 0 mismatches) |
| 6 | indirect light | `lm_secondary.wgsl` + `lm_indirect_light_inc.wgsl` | compute 8×8 | ✅ M4 — one submit per ray chunk (ADR-0009); accumulation **ping-pongs** between two rgba16f textures, parity per slice (ADR-0018); env panorama as **rgba16f** (ADR-0006); SH L1 variant as override constant; reproduces the f16 chunk drift (playbook §9.7) and the double-ray-bias and coplanar-face quirks (§9.9, §9.10); verified analytically (15 light-map checks + fixture, 0 mismatches) |
| 7 | light probes | `lm_light_probes.wgsl` | compute 64×1 | ✅ M4 — SH L2 accumulation across dispatches in a read-modify-write **storage buffer** (the port's one; 8 storage buffers per stage with the base set), `4 / ray_count` on the final chunk; verified analytically (7 probe checks + the fixture's 406 probes) |
| 8 | pack L1 | `lm_pack_l1.wgsl` | compute 8×8 | ✅ M4 — SH mode only; into the other light texture (upstream SWAPs); names no pipeline override constant (playbook §5.21); verified by both `shLightmaps` checks |
| 9 | JNLM denoise | `core/src/driver/stages/denoise.ts` + `lm_denoise.wgsl` (+ `lm_denoise_shadowmask.wgsl`) | compute 8×8 | ✅ M5 — verbatim incl. the MIT attribution block (`lm_denoise_inc.wgsl`); region-chunked, the regions a quarter the size for SH lightmaps (all four layers of a slice in one dispatch); runs again over the shadowmasks with an **rgba8unorm** twin (ADR-0019); verified against a model of the kernel to the last f16 unit |
| 10 | dilate | `core/src/driver/stages/dilate.ts` + `lm_dilate.wgsl` ✅ (+ `lm_dilate_shadowmask.wgsl`) | compute 8×8 | ✅ M5 — one dispatch per atlas layer (`atlas_slices × 4` with SH) in one compute list; reproduces the first-lit-neighbour shift of playbook §9.11; verified bit for bit |
| 11 | seam blend | `core/src/driver/stages/blendseams.ts` + `lm_blendseams_{lines,triangles}.wgsl` | render | ✅ M5 — the pre-pass copy, then per layer: seam lines, the triangle depth mask, eight shifted line draws under depth LESS; blend src-alpha / one-minus-src-alpha with the alpha kept; the push constant as upstream leaves it (the mask inherits the half-pixel offset, the shifted draws blend 0.5); verified: the debug paint is exactly the predicted texels, the blend equals the model |
| 12 | readback | `core/src/driver/readback.ts` | copy | 256 B row padding, per-slice staging; shadowmasks as r8 (the red channel) |

## 5. Execution model

- **Private device.** The driver creates its own `GPUDevice` (compute + raster,
  offscreen; no canvas is required). Mirrors Godot's *local rendering device*.
- **Region-chunked dispatches.** Godot submits+syncs per ≤512² region to avoid
  GPU watchdog resets; we keep the chunking but `await
  device.queue.onSubmittedWorkDone()` instead of blocking (ADR-0009). This
  yields to the event loop, feeds progress callbacks and enables cancellation
  between regions.
- **Ray chunking.** The secondary and probe passes split their ray counts
  into chunks (Godot defaults 4 and 64 rays per pass) — one submit and one
  `await` per chunk, where upstream submits and syncs. The lightmap
  **ping-pongs between `light_accum_tex` and `light_dest_tex`** from chunk
  to chunk, per atlas slice (ADR-0018); the probes accumulate in a single
  read-modify-write buffer. Raising `raysPerPass` is allowed but is *not*
  result-neutral: each lightmap chunk is rounded to f16 on its way into the
  accumulator and the rounding does not average out (playbook §9.7: +16 f16
  ulp at 512 rays in 128 chunks, none in a single chunk).
- **The finishing passes swap the light pair.** After the bounce pass the
  lightmap sits in one of the two light textures; every finishing pass of
  Godot starts with `SWAP(light_accum_tex, light_accum_tex2)` and reads the
  one into the other (`_denoise`, `_dilate`), or copies it across and
  renders into it (BLEND SEAMS). The driver keeps the pair and swaps it at
  the same points, so the finished lightmap is read back from whichever
  texture the last swap left it in — which depends on the bounce parity and
  on whether the denoiser ran. The shadowmask pair swaps the same way.
- **Params-ring batching.** The dilate writes one push constant per atlas
  layer and the seam blend up to ten per layer, all meant for one submit
  (Godot: one compute list / one sequence of draw lists). The ring holds a
  bounded number of writes per submit (ADR-0003), so a stage submits, awaits
  and continues when the next layer would not fit — each layer's work is
  independent, so the result is the same.
- **Workers.** The acceleration-structure build is pure CPU (sorts, hashing,
  recursion) and runs in a Web Worker with transferable typed arrays. The bake
  driver stays on the main thread (it is I/O-bound around GPU submissions).
- **Memory.** Targets are destroyed as soon as their last consumer completes
  (improvement over Godot, which frees everything at the end). ~70–100 bytes
  per atlas texel × slice; see RISKS.md R3 for the budget table.
- **Shared per-bake GPU state.** `createGpuBake` uploads what every kernel
  reads — albedo/emission atlases, vertex/triangle/index/light/cluster
  buffers, the grid, `BakeParameters`, the base bind group and the Params
  ring — once; stages receive it, add their own targets and return what the
  next stage needs (ADR-0017). A registry tracks every resource of the
  bake; the orchestrator frees them all on success (`destroy()`), failure
  or cancellation.
- **The class fronting the graph.** `Lightmapper` (ADR-0021) owns a device
  (created on first use, reused, never a caller's to destroy), runs
  `bakeLightmap` per bake and returns the DESIGN §1 names. Its capability
  gates run before the first GPU allocation: a device below a limit the
  driver needs (`driver/capabilities.ts`, all core defaults) or a scene whose
  atlas layers or buffers do not fit fails with a typed error that names the
  limit — otherwise WebGPU's silent validation errors would leave an empty
  lightmap behind a "successful" bake.
- **glTF in.** `@lightmapper/io` maps a glTF node graph onto `BakeScene` with
  Godot's import conventions: the ccw→cw index swap, `TEXCOORD_1` or an
  xatlas unwrap at load (the importer's path, hosted in a worker in the
  browser), world-space positions and inverse-transpose normals, materials
  as the gbuffer's products, `KHR_lights_punctual` lights (ADR-0022). A
  primitive without UV2 and without unwrapping is refused by the bake, not
  silently baked.
- **Pre-flight refusal.** WebGPU rejects zero-sized storage bindings, so a
  bake whose acceleration structure is empty is refused before any GPU
  allocation, with an explanation. That state is real: a lone flat mesh can
  vanish from the acceleration grid by float32 rounding — upstream behavior
  that Godot silently bakes on from (ADR-0016, playbook §9.5).

## 6. Error handling & cancellation

- `bake()` is async and accepts `onProgress(fraction, message)` → returning
  `false` cancels at the next region boundary (mirrors Godot's `BakeStepFunc`).
- GPU device loss surfaces as a `BakeError.deviceLost` result after the in-flight
  region completes; partial results are not returned.
- WebGPU validation errors never throw by themselves — an invalid pipeline or
  bind group is a silent no-op — so every unit (shared setup, each stage) runs
  inside one validation error scope and rejects on its first error with a
  `GpuValidationError` that names the unit. The scope is popped exactly once,
  on success, failure and cancellation alike (`withGpuValidation`, pinned by
  tests against a recording fake device).
- A failed or cancelled stage frees every GPU resource it created — also on a
  caller-owned device, where nothing else would — and leaves the device's
  error-scope stack balanced. Cancellation at any step resolves to
  `{ ok: false, error: 'aborted' }` (never a rejected promise).
- Capability mismatches (missing WebGPU, atlas > device limits) fail fast with
  typed errors before any GPU allocation.

## 7. Verification architecture

- **CI (no GPU):** `tsc`, vitest unit tests (bit-exact ports: hashes, struct
  layouts, packers, accel structure), naga WGSL validation, demo build.
- **Visual:** `deploy-demo.yml` publishes `demos/cornell` to GitHub Pages on
  every push to `main`; humans verify visually.
- **Analytic, on demand (software WebGPU):** `tools/verify-demo-remote.py`
  runs the demo on the verification box's headless Chrome (SwiftShader) and
  checks the bake against closed-form expectations.
  `--stage m2` (default): the G-buffer vs. the fixture geometry — positions,
  edge ring, un-occlusion mask (which exercises `trace_ray`).
  `--stage m3`: the direct lightmap vs. the lighting math
  (`tools/selfcheck/m3-direct-light.js`: three fixture regions and nine
  micro-scenes, one per code path of `trace_direct_light`, including a
  Monte-Carlo reference for the soft-shadow penumbra; it also fails on any
  uncaptured GPU error). `--stage m4`: indirect light and probes
  (`tools/selfcheck/m4-indirect-light.js`, `--scenes-only` for the
  micro-scenes alone) — on the fixture, bounce light on every lit texel,
  colour bleeding on the floor and in the probes, and probes outside the
  closed room no brighter than a rim leak; on 23 micro-scenes, every rule
  of the shared path loop where it closes to a formula, the f16 ray-chunk
  accumulation bit for bit, and all four packed SH-lightmap layers. Every
  micro-scene also bakes its G-buffer, because each reference is evaluated
  at the texel's *real* ray origin (playbook §9.8). `--stage m5`: the
  finishing passes against a **model of each kernel**
  (`tools/selfcheck/m5-finishing-passes.js`, `--scenes-only` for the
  micro-scenes alone) — the dilate bit for bit, the JNLM denoiser at three
  parameter sets and on SH lightmaps, the seam blend (with Godot's debug
  flag the painted texels exactly, then the blend's value), and the
  shadowmask raw, denoised, absent and duplicated; on the fixture, every
  texel's coverage after the dilate and the smoothing. The models read what
  the kernels read: the bake's un-finished lightmap, the albedo atlas and a
  G-buffer bake of the same scene. `--stage m6`
  (`tools/selfcheck/m6-demo.js`): the working demo — the card's bake
  (stages and timings), the result viewer's own pixels read back offscreen
  (red and green walls on their sides, a lit ceiling, a dynamic sphere lit by
  the probes at its projected place), and the glTF round trip on the
  deployed build (the same Cornell box through `@lightmapper/io` reproduces
  the fixture's atlas layout and byte-identical acceleration buffers; the
  unwrapped variant runs xatlas in the page's worker). All five stages catch
  silent driver/kernel regressions (WebGPU validation errors never throw). A
  passing run says the kernels equal the *math* on software WebGPU — not
  parity with a real GPU or with native Godot, which is what the goldens
  below are for. The verdict logic is unit-tested
  (`tools/selfcheck/test_verdict.py`), the M3 and M4 harnesses are executed
  against a stub bake in the unit tests (the M4 one including its fixture
  part), the M5 harness against a *model-consistent* stub — one that runs
  the check's own reference models, so every micro-scene check must pass
  against it — the M6 verdict against synthetic frames and a stub page — and
  the driver's dispatch loops are tested against a recording fake device that
  also applies WebGPU's pipeline-constant rule.
- **Packages (CI):** `npm run build:packages` (tsup; ADR-0023) then
  `tools/check-packages.mjs` (imports every `dist` entry and checks the
  public surface, worker URLs and bundled WGSL); `tools/check-packs.mjs`
  (`npm pack --dry-run` contents/exports assertions, `publint --strict`,
  `@arethetypeswrong/cli --profile esm-only`); and
  `tools/check-consumer.mjs` (packs all tarballs, installs them into a clean
  temp project, runs Node resolution + `tsc` with `types: []` + a Vite build
  that must emit both workers, the `xatlas-wasm` wasm asset and bundled WGSL).
  Public-API snapshot tests pin each package's exported symbols. The
  monorepo's tests and Vite builds resolve source through `tsconfig` paths /
  aliases (there is no published `development` condition, ADR-0025);
  `check:legal` verifies the per-package LICENSE/NOTICE copies; `docs:api`
  builds TypeDoc from the curated entry points.
- **Golden (optional, on-GPU machines):** stage dumps compared against native
  Godot `DEBUG_TEXTURES` output — methodology in `PORTING_PLAYBOOK.md §7`.
  None has been run yet (no GPU machine so far); the demo's M5 card can load
  PNG exports of a native bake beside ours.
- The SSH build/verification server available to maintainers has **no usable
  GPU**; its software WebGPU is enough for the analytic check above and for
  builds, not for timing or lighting parity (see RISKS.md R12).
