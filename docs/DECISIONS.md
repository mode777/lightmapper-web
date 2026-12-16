# Architecture decision records

Chronological. New decisions are appended; superseding happens by adding a
new ADR that references the old one — never edit history.

---

## ADR-0001: TypeScript + WGSL core (Option A)

- **Status:** Accepted (2026-11-21)
- **Context:** Three extraction architectures were evaluated
  (research/REPORT.md §7): (A) TS orchestration + WGSL kernels,
  (B) C++/Emscripten + mini-RD shim over `webgpu.h`,
  (C) Rust/wgpu compiled to wasm.
- **Decision:** Option A. The CPU side of Godot's lightmapper is small and
  glue-shaped; the GPU side is self-contained GLSL. Web-native tooling wins.
- **Consequences:** wasm appears only as optional leaves (`watlas` now; a
  possible accel-structure leaf later — R8). Architecture B remains a
  documented escape hatch if bit-exact upstream tracking ever dominates.

## ADR-0002: UV unwrapping via watlas (xatlas-wasm)

- **Status:** Accepted (2026-11-21) — dependency realized as `xatlas-wasm`
  (2026-11-22, see note)
- **Context:** Arbitrary input meshes need lightmap UVs; Godot's glue around
  xatlas is ~240 lines with known options (`fixWinding`, `padding=1`,
  `blockAlign=true`, `maxChartSize=4094`, `texelsPerUnit=1/texelSize`).
- **Decision:** Consume **watlas** (xatlas → wasm) with Godot's presets as
  defaults; expose chart/pack phases.
- **Consequences:** Chart layout parity with Godot. Fallback if watlas stalls:
  build our own emscripten wrapper of unpatched upstream xatlas (1–2 days).
- **Note (2026-11-22):** M1 landed on the documented fallback path — the
  `xatlas-wasm` package (same wrapper concept, MIT, worker-capable, published
  on npm) is consumed by `@lightmapper/unwrap` instead of `watlas`. The Godot
  preset surface and output contract are identical; no decision change.

## ADR-0003: Push constants → dynamic-offset uniform buffer

- **Status:** Accepted (2026-11-21)
- **Context:** WebGPU has no push constants; Godot's kernels take a 32–64 B
  struct per dispatch/draw.
- **Decision:** Group 2 binding 0 holds the struct as a uniform buffer bound
  with **dynamic offsets** from a 256 B-aligned ring buffer. One write +
  rebind per dispatch.
- **Consequences:** Negligible cost at our dispatch rates; uniform struct
  layouts stay byte-identical to the GLSL push-constant layouts.
- **Note (2026-11-26, M2 realization):** two WebGPU details this relies on.
  (1) A pipeline layout's array index *is* the `@group()` index, so render
  kernels (groups 0 + 2) take an empty placeholder layout and bind group in
  slot 1. (2) The dynamic-offset binding must declare an explicit `size`
  (one ring slot) — with the default whole-buffer range every non-zero
  offset is a validation error, and validation errors are silent no-ops
  (see the playbook §5.10). (3) The ring is sized for the writes of one
  submit and `markSynced()` is awaited afterwards — `next()` throws rather
  than overwrite a slot the GPU may still read (the 256-slot default would
  silently corrupt bakes above 128 atlas slices).

## ADR-0004: Split the G-buffer raster pass

- **Status:** Accepted (2026-11-21)
- **Context:** Godot renders position(rgba32f) + normal(rgbah) +
  unocclude(rgba32f) = 48 B/sample; WebGPU core caps
  `maxColorAttachmentBytesPerSample` at 32.
- **Decision:** Two render passes: A {position, unocclude} (32 B), B {normal}
  (8 B). Two pipeline variants via a define; same vertex shader.
- **Consequences:** One extra pass per slice; negligible. Enables future
  request-limit raise to collapse the passes back.
- **Note (2026-11-22, M2 realization):** WGSL cannot make *output structs*
  conditional on constant overrides, so the "two pipeline variants via a
  define" materialized as **two fragment entry points** (`fa_main` /
  `fb_main`) in one `lm_raster.wgsl` module sharing the same vertex stage —
  the WGSL-native equivalent. Each pass clears depth to 1.0 exactly like the
  single upstream pass; identical geometry yields identical depth outcomes
  across the split.

## ADR-0005: Merge cluster buffers to stay ≤ 8 storage buffers per stage

- **Status:** Accepted (2026-11-21)
- **Context:** Godot's set 0 declares 8 storage buffers; the probe kernel adds
  a 9th in set 1 — above WebGPU's core guarantee of 8
  (`maxStorageBuffersPerShaderStage`).
- **Decision:** Merge `cluster_indices` (u32[]) and `cluster_aabbs` into a
  single `cluster_data` storage buffer at binding 12 (AABBs viewed as u32
  pairs at a known element offset). Keep Godot numbering elsewhere.
- **Consequences:** Worst-case storage-buffer usage is exactly 8. Documented
  delta from `lm_common_inc.glsl` (DESIGN §5).
- **Note (2026-11-26, M2 realization):** the "known element offset" travels
  as a WGSL **pipeline override constant** (`override
  cluster_aabb_offset_u32`), set by the driver at pipeline creation from
  `packClusterData().aabbOffsetU32`; the include ships
  `load_cluster_aabb()` so kernels never index the merged buffer by hand.
  This keeps `BakeParameters` byte-identical to the GLSL struct (ADR-0008).

## ADR-0006: Environment panorama as rgba16f

- **Status:** Accepted (2026-11-21)
- **Context:** Godot bilinearly samples an rgba32f panorama; WebGPU core does
  not guarantee filterable rgba32f (`float32-filterable` is optional).
- **Decision:** Convert panoramas to rgba16f at upload by default;
  feature-detect `float32-filterable` and keep rgba32f when available.
- **Consequences:** Slight precision loss in env lighting; matches the
  precision of the lightmap accumulator anyway.

## ADR-0007: Wireframe pass replaced by edge-expansion

- **Status:** Accepted (2026-11-21)
- **Context:** Godot's raster stage re-draws triangles as *wireframe* to
  cover texels missed by fill rasterization (conservative-rasterization trick
  for artifact-free lightmaps). WebGPU has no wireframe fill mode.
- **Decision:** Emulate with an "edge-expanded" draw: vertex shader pushes each
  vertex outward from the UV-space triangle centroid by ~1 texel. Keep the
  two-draw structure (fill, then expanded) and the shared depth behavior.
- **Consequences:** Must be validated visually against native dumps (R2);
  fallback if insufficient: line-list topology over edges.
- **Note (2026-11-26, M2 measurements):** implemented as decided
  (`vs_edges_main`). Measured on the fixture with
  `tools/verify-demo-remote.py`: the expanded draw covers exactly the ring
  the fill pass cannot reach (984 texels, 0 missed) and stops there (0 bled
  past 1.12 texels). Two deltas from upstream's 1-px wire are inherent to
  "move the clip position, keep the vertex attributes" and remain **open**
  until native goldens can be compared:
  1. *Ring width is shape-dependent.* A 1-texel centroid push moves an edge
     out by the push's perpendicular component: 0.45–0.71 texel for the
     fixture's right triangles, but as little as ~0.17 texel on the long
     edges of thin triangles (upstream: ~0.5 texel everywhere).
  2. *Ring positions are not exact extrapolations.* The interpolant still
     passes through the original corner values, so a ring texel reads the
     plane at (sample − barycentric-weighted push): up to ~1 texel along
     the surface (measured 0.87 texel at a corner), on-plane and
     tangential. Upstream's lines interpolate exactly.
  Options if goldens show a difference, in order of fidelity: extrapolate
  the expanded vertices' attributes through the uv→world Jacobian (exact
  positions, still an "edge-expanded" draw), a miter offset of 0.5 texel
  (matches the wire's width for every shape), or the line-list fallback.

## ADR-0008: Byte-compatible wire format with Godot

- **Status:** Accepted (2026-11-21)
- **Context:** WGSL alignment rules can reproduce Godot's std140/std430
  layouts byte-for-byte for all lightmapper structs.
- **Decision:** Keep layouts identical (DESIGN §4); pin with unit tests on the
  TS side and keep WGSL declarations in lock-step.
- **Consequences:** Golden-testing against native Godot buffer/EXR dumps
  becomes possible; diffs against upstream stay reviewable.

## ADR-0009: Region-chunked async execution

- **Status:** Accepted (2026-11-21)
- **Context:** Godot submits+syncs per ≤512² region to avoid GPU watchdog
  resets; browsers additionally require event-loop yielding for long work.
- **Decision:** Keep region chunking; after each region, submit and
  `await device.queue.onSubmittedWorkDone()`, then run progress/cancel
  callbacks. Region size adaptive (smaller on `device.lost` heuristics /
  mobile defaults).
- **Consequences:** Matches Godot's TDR mitigation; enables cancellation and
  responsive UI. Slightly more submit overhead than one mega-batch — accepted.

## ADR-0010: JNLM denoiser ported verbatim

- **Status:** Accepted (2026-11-21)
- **Context:** The denoiser is the most iteration-sensitive kernel; it embeds
  an MIT attribution block from YoctoImageDenoiser.
- **Decision:** Port `MODE_DENOISE` verbatim (constants included), preserve the
  attribution block, expose Godot's parameter surface (`strength`, `range`).
  No "improvements" without a dedicated ADR.
- **Consequences:** Predictable parity; MIT obligations met (NOTICE.md).

## ADR-0011: GPU-free CI, visual verification via Pages

- **Status:** Accepted (2026-11-21)
- **Context:** No GPU in CI or on the maintainer verification box (R12);
  project policy is to avoid extensive e2e test suites.
- **Decision:** CI = typecheck + unit tests + naga WGSL validation + demo
  build. Visual/runtime verification happens by humans on the GitHub Pages
  deployment (auto-deployed from `main`). Golden-dump comparison is available
  for on-demand use on GPU machines but is not a CI gate.
- **Consequences:** Fast, reliable CI; runtime regressions are caught late by
  humans — mitigated by the faithful-port discipline and naga coverage.

## ADR-0012: npm workspaces monorepo, source-first packages

- **Status:** Accepted (2026-11-21)
- **Context:** Multiple packages (core/shaders/unwrap/gbuffer/io/adapters) +
  demo; no need for published artifacts yet.
- **Decision:** npm workspaces; packages export TypeScript source until M6
  (then add `tsup` builds if external consumers want them). Demo consumes
  source via Vite alias.
- **Consequences:** Zero build step for contributors; publish story deferred.

## ADR-0013: Godot reference commit & provenance discipline

- **Status:** Accepted (2026-11-21)
- **Context:** The port must stay auditable against upstream.
- **Decision:** Reference commit
  `67421f36e5069e62573c44beb8dd2f8f91e065b0` (master, 2026-11-20; 4.5-stable
  layout equivalent minus area lights). Every ported file carries a
  provenance header; quirks/deviations are marked `GODOT-QUIRK`/`PORT`.
- **Consequences:** Mechanical re-diffs when we choose to track 4.6/4.7
  features (e.g. area lights) later.

## ADR-0014: Mesh winding follows Godot — clockwise front faces

- **Status:** Accepted (2026-11-26)
- **Context:** The lightmapper derives geometry-facing information from the
  triangle *winding*: `face_normal` in `lm_raster.glsl` (the un-occlusion
  tangent frame and bias direction) and `normal` in `trace_ray` (front/back
  hits, hence `cullMode`). Godot's rasterizer convention is clockwise front
  faces (`RD::PipelineRasterizationState` defaults to
  `POLYGON_FRONT_FACE_CLOCKWISE`), and both expressions equal
  `SurfaceTool::generate_normals()` (`Plane(v0, v1, v2, CLOCKWISE)`). Until
  M2, `MeshInput` left the winding undefined and the `flatFaceNormal`
  convenience used the right-hand rule (counter-clockwise front), so a
  normals-less mesh contradicted the kernels and was un-occluded from its
  back side — invisible in M1, caught by the M2 analytic check on the demo
  fixture (0.1 % of the floor flagged instead of ~1 %).
- **Decision:** `MeshInput` triangles follow Godot: a front face is the side
  its vertices appear *clockwise* from, geometric front normal
  `-(v1 - v0) × (v2 - v0)`. `flatFaceNormal` computes exactly the kernels'
  expression. Shaders stay verbatim; `cullMode: 'front' | 'back'` keeps
  Godot's meaning. glTF and most WebGPU data are counter-clockwise front —
  input adapters (`@lightmapper/io`, M6) reverse the index order, exactly
  as Godot's own glTF importer does (`modules/gltf/gltf_document.cpp`:
  "Swap around indices, convert ccw to cw for front face").
- **Consequences:** Verbatim kernels and Godot-meaningful cull modes at the
  cost of a documented surprise for web-native mesh data (DESIGN §1).
  The verification fixture follows the contract, so the analytic checks in
  `tools/verify-demo-remote.py` would catch a regression in either side.

## ADR-0015: Godot's `#define` shader variants become pipeline override constants

- **Status:** Accepted (2026-12-05)
- **Context:** Godot compiles `lm_compute.glsl` from one source with
  `#define`s — the version (`MODE_*`), options (`USE_SH_LIGHTMAPS`,
  `USE_SHADOWMASK`, `USE_LIGHT_TEXTURE_FOR_BOUNCES`) and values
  (`CLUSTER_SIZE`). WGSL has no preprocessor. DESIGN §3 and the playbook
  sketched driver-side string substitution on a `// DEFS:` marker block
  (never implemented); the raster split (ADR-0004) used two entry points,
  which does not scale to `#ifdef` blocks *inside* a kernel.
- **Decision:** A variant is a module-scope **pipeline override constant**:
  ```wgsl
  override USE_SH_LIGHTMAPS: u32 = 0u;        // GLSL: #ifdef USE_SH_LIGHTMAPS
  …
  if (USE_SH_LIGHTMAPS != 0u) { … }           // the #ifdef block, in source order
  ```
  selected by the driver with
  `createComputePipeline({ compute: { constants: { USE_SH_LIGHTMAPS: 1 } } })`.
  Rules: the type is numeric (WebGPU's `constants` are numbers, not
  booleans); an override never removes a binding from a pipeline's
  interface, so a variant that adds a resource keeps that binding in every
  layout and the driver binds a 1×1×1 stand-in while the variant is off;
  Godot's `#define` *values* stay `const`s. A kernel declares only the
  upstream bindings it actually reads (WebGPU requires statically used
  bindings only); omissions are recorded in the kernel header and in the
  DESIGN §5 table.
- **Consequences:** naga validates every variant in CI from the one file
  as written; there is no second resolver to keep in lock-step.
  First use: `lm_primary.wgsl` (`USE_SH_LIGHTMAPS`, `USE_SHADOWMASK`); M4
  adds `USE_LIGHT_TEXTURE_FOR_BOUNCES`. `lm_primary` omits upstream's
  binding 1 (`source_light`, commented "will be unused" in `bake()`), so no
  `light_dest_tex` is allocated for the primary pass. The
  string-substitution sketch is retired (playbook §4.3 rewritten).

## ADR-0016: Upstream defects are reproduced, not fixed — and pinned

- **Status:** Accepted (2026-12-05)
- **Context:** Porting the direct-light kernel and running it on small
  scenes showed that several odd behaviors are outright bugs in upstream at
  the pinned commit, not design: (9.1) surfaces facing straight down get no
  direct shadows — `trace_direct_light` picks its anti-aliasing helper from
  the *signed* `normal.y`, so a ceiling's frame is NaN and every shadow ray
  misses; (9.2) the soft-shadow early inference always fires after half the
  rays, and divides 0 by 0 below 32 rays; (9.3) shadow rays read the
  occluder's albedo bilinearly, so a chart-edge gutter makes silhouettes
  leak; (9.5) a lone flat mesh can vanish from the acceleration grid by
  float32 rounding on the plot's split planes. AGENTS.md rule 1 says port
  the behavior, quirks included. They are visible: the demo's ceiling shows
  no shadow of its lamp panel.
- **Decision:** Reproduce all of them. Mark each at the code
  (`// GODOT-QUIRK`), describe it with evidence in playbook §9, and **pin**
  each with a test — the analytic self-check's micro-scenes for 9.1–9.3
  (`tools/selfcheck/m3-direct-light.js`), `lone-flat-mesh.test.ts` for 9.5 —
  so that a change is deliberate and visible in a diff. Where WebGPU cannot
  follow upstream's *silent* continuation (9.5: Godot uploads an empty
  index buffer and bakes without a single ray hit; WebGPU rejects the
  binding), the driver refuses before any GPU allocation, with an error that
  names the cause and the remedy. The demo page states 9.1 next to its
  output. Godot's 16–8192 ray clamp is kept; the demo offers the presets
  only (≥ 32 rays).
- **Consequences:** Output stays faithful and golden-comparable, at the
  price of showing upstream's bugs on the Pages demo. Fixing one requires a
  new ADR that supersedes this one *for that item* and updates its pin.
  They are candidates for upstream PRs; when a later reference commit
  includes an upstream fix (ADR-0013), the pin changes with the commit bump.
  *Addendum (2026-12-06, M4):* the indirect pass added §9.6–9.10 to the
  list — the chart-edge band, the f16 accumulation across ray chunks,
  rasterizer snapping, the double ray bias and coplanar faces — each
  reproduced and pinned by `tools/selfcheck/m4-indirect-light.js`.
   *Addendum (2026-12-13, M5):* the finishing passes added §9.11 (the
   dilate overwriting lit texels) and §9.13 (the seam blend's fixed blend
   factor and inherited offset), each reproduced and pinned by
   `tools/selfcheck/m5-finishing-passes.js` — the dilate bit for bit.

## ADR-0018: The lightmap ping-pongs per slice instead of a read-modify-write image

- **Status:** Accepted (2026-12-06)
- **Context:** Upstream's secondary pass accumulates into `accum_light`, a
  read_write rgba16f storage image (`imageLoad` + `imageStore` in one
  dispatch), one submit-and-sync per ray chunk. Core WebGPU admits
  read-write storage textures for r32uint / r32sint / r32float only; Dawn
  rejects rgba16float ReadWrite (RISKS R4, as for un-occlusion in
  ADR-0004). Alternatives: (a) accumulate in r32float and convert at the
  end — changes every texel's arithmetic and with it the f16 chunk drift of
  playbook §9.7, i.e. the result; (b) accumulate in a storage buffer and
  blit — a full-atlas copy per chunk; (c) ping-pong between two rgba16f
  textures.
- **Decision:** (c). `lm_secondary.wgsl` reads one texture and writes
  another of the same format (`accum_light` sampled, `dest_light`
  write-only — upstream binds `light_dest_tex` at that binding with the
  comment "Unused"). The driver alternates them per ray chunk exactly where
  upstream submits and syncs, **with the parity tracked per atlas slice**
  (`secondaryChunkParity`): each slice's running sum starts in
  `light_accum_tex` (the direct lightmap) and its chunk k reads what its
  chunk k−1 wrote. The texel arithmetic is upstream's (load → add in f32 →
  store f16), so the drift of §9.7 is reproduced bit for bit. Should a
  dispatch plan ever give slices different chunk counts, the stage gathers
  the odd ones back into `light_accum_tex` — upstream's invariant after the
  pass: one texture holds the whole lightmap.
- **Consequences:** No optional feature needed; two atlas-sized rgba16f
  textures per bake (one already existed as the primary pass's unused
  `light_dest_tex` stand-in). The parity is the price. The first version of
  the loop counted chunks *globally*; since a chunk rewrites only its own
  slice's texels, the second slice of every two-slice scene then read a
  texture that was still empty where it looked and came back black —
  invisible to every one-slice unit test and micro-scene, caught by the
  two-slice `backPane` check on the device. It is pinned three ways in
  `test/m4-driver.test.ts`: the pure parity, the bind-group sequence, and
  which texture each slice's lightmap is read back from.

## ADR-0017: One orchestrator, one public entry point per milestone

- **Status:** Accepted (2026-12-05)
- **Context:** DESIGN §1 sketches a single `Lightmapper.bake(scene, options)`
  returning lightmaps and probes. M2 shipped `bakeGBuffer(scene, options)`
  (the G-buffer atlases); M3's direct-light pass needs that stage as a
  prerequisite and returns different outputs (`lightmap`, `lightSource`);
  M4/M5 add further stages. Alternatives: a stage flag on one function, or
  a class with one method per stage.
- **Decision:** One internal pipeline — CPU steps (atlas, acceleration
  structure, parameters) → `createGpuBake` (the per-bake GPU state every
  kernel shares) → stages (`runGBufferStage`, `runDirectLightStage`) — and
  one public entry point per milestone: `bakeGBuffer` (M2) and
  `bakeDirectLight` (M3). Both share options, progress and cancellation,
  and the failure contract (a failed or cancelled bake frees every resource
  it created and destroys a device it created; typed failures never
  reject), and are tested together. The `bake()` of DESIGN §1 becomes a
  thin wrapper once the stage graph is complete (M5).
- **Consequences:** No stage flags; later milestones add stages without
  touching earlier entry points; the two functions remain useful as
  diagnostics after `bake()` exists. Pure planning arithmetic (region
  tiling, ray-count clamp, progress fractions) lives in exported functions
  next to its stage and the GPU loop only consumes that plan, which is what
  makes the driver unit-testable against a recording fake device
  (`test/m3-driver.test.ts`).
   *Addendum (2026-12-13, M5):* the stage graph is complete —
   `stages/denoise.ts`, `stages/dilate.ts`, `stages/blendseams.ts` follow
   the pack pass — and the M5 entry point is `bakeLightmap` (ADR-0020).

## ADR-0019: A kernel Godot runs over two storage formats becomes two modules

- **Status:** Accepted (2026-12-13)
- **Context:** Godot's `denoise` and `dilate` SPIR-V declare their
  destination `layout(rgba16f)`, and `bake()` binds the shadowmask atlases
  (created `R8G8B8A8_UNORM`) to them like the lightmaps
  (`_denoise(shadowmask_tex2, normal_tex, shadowmask_tex, …)`,
  `_dilate(shadowmask_tex2, shadowmask_tex, …)`). Vulkan leaves a mismatch
  between a shader's image format and the view's undefined; in practice the
  hardware writes through the view's format, so a denoised shadow is
  quantized to 8 bits before the dilate reads it. WGSL binds the storage
  format into the binding's *type*: one module cannot serve both.
  Alternatives: (a) keep the shadowmasks rgba16f and convert at the end —
  another texture format than Godot's and no quantization between the
  denoise and the dilate; (b) run the rgba16f kernel into a temporary and
  blit into rgba8 — a pass Godot has no equivalent of, with the same
  rounding-order problem; (c) a module per format around one body.
- **Decision:** (c). `lm_denoise_inc.wgsl` and `lm_dilate_inc.wgsl` hold the
  verbatim bodies (and, for the denoise, its bindings 2–4 and the MIT
  attribution block); `lm_denoise.wgsl` / `lm_dilate.wgsl` declare a
  `rgba16float` destination, `lm_denoise_shadowmask.wgsl` /
  `lm_dilate_shadowmask.wgsl` an `rgba8unorm` one. The driver picks by
  variant (`DenoiseVariant`, `DilateVariant`).
- **Consequences:** each kernel exists once, reviewable against upstream;
  the twins are three lines each and naga validates them in CI. The
  shadowmask is rounded to a byte exactly where Godot's hardware rounds it.
  The self-check's shadowmask scenes agree with the model to the byte —
  raw (4,084 texels) and denoised (2,504).

## ADR-0020: `bakeLightmap` is the M5 entry point; the `Lightmapper` class is M6's

- **Status:** Accepted (2026-12-13)
- **Context:** ADR-0017 promised that the `bake()` of DESIGN §1 becomes a
  thin wrapper once the stage graph is complete (M5). The sketch has
  `new Lightmapper({ device, … }).bake(scene, options)` returning
  `lightmaps`, `meshRects`, `probes`, `shadowmasks`.
- **Decision:** M5 adds `bakeLightmap(scene, options)` to the family of the
  earlier entry points — same options, progress, cancellation and failure
  contract — running the complete graph and returning the finished lightmap
  (`lightmap`), the un-finished one it was derived from (`rawLightmap`),
  the primary pass's atlases, the probes, the shadowmasks (`r8` per slice,
  or null) and Godot's warnings. The class wrapper, the `lightmaps` naming
  and the package builds are polish and stay with M6 (ADR-0012's
  follow-through).
- **Consequences:** `rawLightmap` is not a Godot output: the demo shows the
  two side by side and the self-check reads it as the finishing passes'
  input; it costs one readback per bake. The earlier entry points keep
  their results as diagnostics. One fidelity fix landed with the stage and
  applies to all of them: with the denoiser off, the un-occlusion runs with
  reach 1, as Godot passes it (`push_constant.denoiser_range =
  use_denoiser ? range : 1.0`); the atlas padding still reserves the range.

## ADR-0021: `Lightmapper` owns a device; capability gates fail typed, naming the limit

- **Status:** Accepted (2026-12-15)
- **Context:** DESIGN §1's sketch is `new Lightmapper({ device?, … }).bake(scene,
  options)`. ADR-0020 left the class and the naming with M6. Separately, the
  driver relies on WebGPU's *core default* limits (eight storage buffers in
  the probe pass — ADR-0005 — three storage textures, 32 B of colour
  attachments, the 128³ grid texture, …), and `LightmapperRD` checks nothing:
  `Lightmapper::create()` instantiates it whenever the module is built, and a
  device below a limit only produces validation errors — which never throw
  (playbook §5.10) — leaving empty lightmaps behind a "successful" bake.
- **Decision:** `Lightmapper` wraps `bakeLightmap`: a private device on first
  use, reused across bakes, never destroyed for a caller-supplied one; a
  bake's `destroy()` frees that bake only; a device lost in a bake is dropped
  and the next bake gets a new one; use after `destroy()` throws. The result
  carries the sketch's names (`lightmaps`, `meshRects`, `probes`,
  `shadowmasks`, `warnings`) and nothing of the diagnostics. Two typed
  failures are decided before any GPU allocation, each with a `message` that
  names the limit: `deviceLimitsTooLow` (a limit the driver needs is below
  its required number — `driver/capabilities.ts`) and
  `sceneExceedsDeviceLimits` (this bake's atlas layers, storage buffer or
  staging buffer does not fit). `maxStorageBufferBindingSize` can be asked
  for when the private device is created, clamped to the adapter, with
  `maxBufferSize` raised in step.
- **Consequences:** A caller-owned device with lowered limits fails with a
  sentence instead of an empty bake; a conformant device never meets gate 1
  (every requirement is a core default). The gates are pure functions over a
  limits object, unit-tested without a GPU. Buffer sizes are computed from
  the acceleration structure and atlas before `createGpuBake`, so gate 2 also
  runs before the first GPU resource exists.

## ADR-0022: glTF input follows the importer, and generates lightmap UVs at load

- **Status:** Accepted (2026-12-15)
- **Context:** M6 adds `@lightmapper/io` (glTF 2.0 in) and a demo that loads a
  glTF scene. Godot's glTF importer is not one step: `GLTFDocument::_parse_meshes`
  swaps each triangle's last two indices ("convert ccw to cw for front face"),
  maps `TEXCOORD_0`/`TEXCOORD_1` onto the mesh's UV/UV2 (through the
  material's texture coordinates), and `ResourceImporterScene` calls
  `ImporterMesh::lightmap_unwrap_cached` for meshes without UV2 — which keeps
  only the node's *scale* for the chart density, drops degenerate triangles,
  rebuilds the soup from the original vertices, and sets the mesh's lightmap
  size hint to the unwrap atlas. Materials reach the bake as
  `bake_render_uv2` images: `albedo × (1 − metallic)`, the alpha scissor's
  0/1, `emission × energy`; lights become `Light3D`s (the glTF importer
  leaves their bake mode at Light3D's default, *dynamic*).
- **Decision:** The adapter reproduces those conventions. Winding is swapped;
  `TEXCOORD_1` is the lightmap UV when present, otherwise `unwrapForLightmap`
  (the port of `lightmap_unwrap_cached`) generates it with the node's world
  scale, unwrapped *per primitive* (Godot unwraps a whole ImporterMesh and
  gives every surface the same hint — PORT note: per primitive, each gets a
  tightly sized hint); positions/normals are transformed to world space as
  `LightmapGI::_bake` does (inverse transpose, normalized), identity
  transforms are skipped so an export/import round trip stays bit-exact;
  missing `NORMAL` gets glTF's flat normals; materials become the gbuffer's
  products, with sRGB decoding for base colour and emissive textures and
  `KHR_materials_emissive_strength`; `KHR_lights_punctual` lights follow
  `GLTFLight::to_node` (range clamped to 0…4096, attenuation 2, the
  inner/outer cone → `spot_attenuation` line of best fit, −Z of the node as
  the direction, shadow blur 1.0), with `staticLights: true` for bakes that
  want them in the lightmap. `mesh.extras.lightmap_size_hint` is honoured
  (a PORT addition: Godot ignores extras) so a scene exported from this
  repo keeps its per-mesh sizes through a round trip. Skins (bind pose),
  morph targets (base shape), compressed textures, non-triangle primitives
  and unsupported light types are documented limitations, warned where they
  change a result. The demo's exporter (`demos/cornell/src/gltf-export.ts`)
  is demo-only code, not part of the package.
- **Consequences:** The same Cornell box as glTF bakes byte-identically to the
  procedural one (`demos/cornell/test/m6-gltf-roundtrip.test.ts` compares the
  acceleration buffers), and the page's `--stage m6` check repeats that on
  the deployed build. A *differently authored* glTF bakes as Godot would
  import it, not as a creative tool would preview it.

## ADR-0023: ESM package builds with tsup, source-first outside publish

- **Status:** Accepted (2026-12-15)
- **Context:** ADR-0012 deferred `tsup` builds and an `exports` map until
  external consumers wanted them (M6). The packages import WGSL with
  `?raw` (Vite/esbuild convention), construct workers with
  `new Worker(new URL('./worker.js', import.meta.url))`, and a published
  package must not point a consumer at TypeScript sources or an unbuilt
  worker file.
- **Decision:** Each package ships one ESM bundle per entry (`dist/index.js`,
  plus `dist/worker.js` where the package has a worker — the URL then
  resolves beside the bundle) with `.d.ts` files, built by a shared
  `tsup.shared.ts` that inlines `?raw` imports and leaves npm dependencies
  external (core bundles `@lightmapper/shaders` so its kernels travel with
  it; `@lightmapper/gbuffer` stays external — it is core's own dependency
  and is loaded lazily). The `exports` map puts a `development` condition on
  the TypeScript sources (Vite, vitest and the monorepo's `tsc` keep
  resolving source) and everything else on `dist`; `files` ships both.
  `npm run build:packages` + `tools/check-packages.mjs` (CI) import the
  built entries and check the surface, the worker URLs and the bundled WGSL.
- **Consequences:** Zero build step for contributors and tests, publishable
  artifacts for consumers. No CJS build (browser-first, ESM-only); a
  consumer's bundler must handle the `new URL('./worker.js', import.meta.url)`
  pattern (Vite, webpack 5 and Rollup do; `optimizeDeps.exclude` may be
  needed for aggressive pre-bundlers).

## ADR-0024: The demo's viewer consumes a bake; it is not a renderer

- **Status:** Accepted (2026-12-15)
- **Context:** M6's exit criterion is "see the scene lit by its own baked
  lightmap + probes". ARCHITECTURE §1 rules out *being* a renderer; a demo
  still needs pixels. The verification model forbids extensive browser tests,
  and a WebGPU canvas photographs white on the verification box (playbook §7).
- **Decision:** `demos/cornell/src/viewer/` is a small consumer of the
  public outputs (DESIGN §6): one WGSL module with two pipelines, static
  meshes sampling their finished lightmap per fragment over their atlas
  rects, a dynamic sphere lit per vertex from the blended SH of the nearest
  baked probes (inverse-square weights — a documented approximation of the
  renderer's tetrahedral interpolation), probe markers, orbit camera,
  exposure, and a `1 − e^(−x·exposure)` tone map. It lives in the demo, not
  a package; it is not exported, not a general renderer, and the three.js
  adapter stays a post-M6 candidate. The analytic check renders the viewer's
  frames **offscreen** (rgba8unorm + `copyTextureToBuffer`) and accepts or
  rejects them on their content (wall tints, ceiling brightness, the dynamic
  sphere's pixels near its projection), never by photographing the canvas.
- **Consequences:** The demo proves the outputs are consumable, and the
  self-check can fail a broken viewer for a real reason; anyone wanting a
  scene renderer should use three.js/Babylon with the atlas, which is what
  `packages/adapters` is for (post-M6).


## ADR-0025: Published library surface — curated exports, dist-only conditions, fixed-group releases

- **Status:** Accepted (2026-12-15)
- **Context:** The packages are now meant to be consumed as a library by
  external projects, not only by the monorepo's demo. M6's package polish
  (ADR-0023) left consumer-breaking details: every package pointed `types`
  and the `exports` `types`/`development` conditions at TypeScript sources
  (which import `?raw` WGSL that is not shipped), `@webgpu/types` was only a
  root devDependency although `GPUDevice` appears in the public `.d.ts`,
  tarballs shipped `src` but no `LICENSE`/`NOTICE.md`, `@lightmapper/gbuffer`
  and `@lightmapper/core` depended on each other, core's `index.ts` exported
  every driver internal with `export *`, and there was no release/publish
  path or tarball-level consumer check.
- **Decision:**
  1. **Curated public entry points.** Each package's root `index.ts` exports
     an explicit list of public symbols; driver internals are not exported
     (tests import them through test-only re-export helpers). A
     `public-api.test.ts` snapshot in every package pins the runtime surface.
     The core surface is the `Lightmapper`/`bake*` API, scene model, output
     helpers, capability checks, and the documented CPU helpers
     (`blitMeshesIntoAtlas`, `createAccelerationStructures`).
  2. **Dist-only package conditions.** `exports` maps `types` →
     `./dist/index.d.ts`, `import`/`default` → `./dist/index.js`, plus
     `./package.json`; `main`/`types` match. The `development` condition is
     removed. The monorepo keeps source resolution through `tsconfig.base.json`
     `paths` and Vite/Vitest aliases, so contributors still need no build
     step; `files` ships only `dist` (source maps include `sourcesContent`)
     plus `README.md`, `LICENSE`, `NOTICE.md`.
  3. **Self-contained types.** `@lightmapper/core` depends on
     `@webgpu/types` and its emitted `index.d.ts` starts with
     `/// <reference types="@webgpu/types" />` (via tsup's dts banner), so
     consumers typecheck without adding a global `types` entry.
  4. **Clean package DAG.** `core → gbuffer` only: material/UV2-image types
     live in `@lightmapper/gbuffer` (re-exported by core) and gbuffer's
     binary16 writer is a leaf copy of core's, pinned bit-identical by
     `packages/gbuffer/test/float16-parity.test.ts`. Core bundles
     `@lightmapper/shaders` and no longer lists it as a runtime dependency.
     `unwrap` and `shaders` remain leaves; `io → core + unwrap`.
  5. **Legal and metadata per package.** Identical `LICENSE`/`NOTICE.md`
     copies are synced by `tools/sync-legal.mjs` (checked in CI); each
     package has its own README, repository/homepage/bugs/keywords,
     `sideEffects: false`, `publishConfig.access: public` and a version in
     the fixed group (0.1.0).
  6. **Verification at the consumer boundary.** `check:packs` runs
     `npm pack --dry-run` (contents/exports assertions), `publint --strict`
     and `@arethetypeswrong/cli --profile esm-only`; `check:consumer` packs
     the tarballs, installs them into a clean temp project, runs a Node
     import check, `tsc` with `types: []` (strict, `skipLibCheck: false`) and
     a Vite build that must emit both workers and the `xatlas-wasm` wasm
     asset with the WGSL bundled.
  7. **Release flow.** Coordinated versions via `tools/version.mjs`; a
     `v*` tag runs `release-check`, all checks, and publishes the five
     packages in dependency order with `npm publish --provenance --access
     public` (`.github/workflows/publish.yml`, `docs/RELEASING.md`).
     TypeDoc (`npm run docs:api`), a usage guide, package READMEs and
     `examples/basic` document the library surface.
- **Consequences:** External consumers resolve built ESM + declarations with
  no source/WGSL assumptions and get WebGPU types automatically; the
  monorepo still resolves sources directly via aliases/paths. Shipping only
  `dist` means the source maps carry the original TS for debugging. Package
  versions move together; a change in one package bumps all five. The
  consumer checks are the guard against packaging regressions that unit tests
  cannot see. Structural changes to the public symbol list are deliberate
  (snapshot test + changelog).


## ADR-0026: Showcase page, procedural showcase scenes, and Radiance HDR input

- **Status:** Accepted (2026-12-15)
- **Context:** The GitHub Pages demo grew out of the milestone diagnostics:
  it had a Roadmap status card, per-stage M2–M5 cards up front, and a
  Cornell-only bake card. It is now the public showcase of the library and
  needs to feel like one on phones as well as desktops, show several famous
  demo scenes, and demonstrate HDRI image-based lighting. The core already
  accepted equirect environment panoramas as linear float RGB/RGBA or
  `ImageBitmap` (`EnvironmentPanorama`, ADR-0006), but browser image decoding
  cannot read Radiance `.hdr` files, so there was no easy path from an HDRI
  file to `scene.setEnvironment`.
- **Decision:**
  1. `demos/cornell` is rebuilt as a mobile-first **showcase**: a scene
     picker, a large viewer, compact bake/display controls in a responsive
     grid, and collapsible details for advanced settings, timings and
     downloads. The Roadmap status card is removed. The M2–M5 stage
     diagnostics stay in the DOM (inside a collapsed developer-diagnostics
     panel) with their IDs intact so `tools/verify-demo-remote.py` and the
     self-checks keep working unchanged.
  2. Scene presets:
     - **Cornell Box** (`fixtureScene()`, unchanged; keeps the `procedural`
       kind and its frozen golden-comparison geometry),
     - **Sponza Atrium** — a procedural Sponza-inspired open-air colonnade
       (`sponzaScene()`): checker floor, arched back portal, columns and roof
       beams, colored banners, a warm static sun and a procedural sky
       environment float panorama,
     - **Suzanne Studio** (`suzanne-hdri`) — the Khronos glTF Sample Assets
       Suzanne (CC0, `demos/cornell/public/models/suzanne/`), unwrapped on
       load by the xatlas worker, on a checker floor and pedestal, lit only by
       the Poly Haven `studio_small_08_1k.hdr` environment (CC0,
       `demos/cornell/public/hdri/`). Its metallic texture is overridden to
       metallic 0 in the showcase because the lightmapper bakes diffuse
       albedo only; environment-only lighting requires at least one bounce
       (the UI clamps the bounce minimum to 1 for this scene),
     - **Your glTF** (existing file path).
  3. `@lightmapper/io` gains `parseRadianceHdr(bytes)` → `{ width, height,
     data: Float32Array }` (linear RGB, row 0 = +Y): a dependency-free
     Radiance RGBE decoder supporting flat, old-RLE and new-RLE scanlines,
     resolution sign flips, and validation errors. This is the missing
     browser-side HDRI decoder; the result is directly accepted by
     `scene.setEnvironment({ panorama })`.
  4. The viewer supports a transparent canvas clear (CSS backdrop preview
     generated from the scene's float environment by
     `panoramaPreviewDataUrl`, or the default dark gradient), per-scene
     default cameras and probe-sphere orbits, and two-pointer pinch zoom for
     touch devices. The offscreen self-check target keeps the opaque clear.
  5. Showcase scenes are covered by CPU-pipeline tests (atlas layout,
     acceleration structure, probes, materials, HDRI parsing and composition).
- **Consequences:** The showcase demonstrates both analytic and environment
  lighting, glTF + xatlas import, and multiple material/geometry styles; it
  stays within 1024² × 1 slice per scene for the new presets. HDRI lighting
  is supported end to end (float panorama upload in core, `.hdr` decoding in
  io) with the documented caveat that environment-only scenes need bounces
  ≥ 1. The new CC0 assets add ~3.2 MB to the demo's static files, fetched
  lazily only when their scenes are selected. Existing verification hooks
  and the M2–M6 analytic checks are preserved.
