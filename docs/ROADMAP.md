# Roadmap

*From empty repo → a browser demo that bakes a scene. Effort estimates assume
senior-dev or capable-AI-agent pace, calendar-time with review cycles.
Each milestone ends with something a human can see or a test can prove.*

## Verification model (applies to all milestones)

- **CI (every push/PR, no GPU):** typecheck, unit tests, naga WGSL validation,
  demo build. Non-negotiable green.
- **Visual:** anything user-visible lands in `demos/cornell` and is verified by
  a human on GitHub Pages after merge (deploy is automatic from `main`).
- **Analytic (on demand):** `tools/verify-demo-remote.py` runs the demo on
  the verification box's headless Chrome with *software* WebGPU (SwiftShader)
  and checks the baked atlases against closed-form expectations
  (`--stage m2`: G-buffer vs. fixture geometry; `--stage m3`: direct light
  vs. the lighting math, nine micro-scenes; `--stage m4`: indirect light
  and probes, the fixture's colour bleeding and 23 micro-scenes;
  `--stage m5`: the finishing passes against a model of each kernel —
  denoise, dilate, seam blend, shadowmask — and the fixture's coverage
  after the dilate; `--stage m6`: the whole demo — the card's bake and
  timings, the viewer's pixels (walls, ceiling, the probe-lit sphere) and
  the glTF round trip, byte-identical through the deployed build). Not a CI gate,
  but run it before asking for visual verification — WebGPU validation
  errors never throw, so a broken stage otherwise looks like an empty bake.
- **Golden (on-demand):** byte/image comparison against native Godot dumps on
  a GPU machine (methodology: PORTING_PLAYBOOK §7). Recommended at M2, M3, M5
  boundaries; not a CI gate. Still open for every milestone so far — no GPU
  machine has been available; the M5 exit criteria name it explicitly.
- **No extensive e2e suites** (project policy, ADR-0011). One smoke check that
  the demo page loads without console errors is the maximum browser
  automation we want.
- The maintainer SSH box has no GPU — treat it as a build machine, plus the
  software-WebGPU analytic check above (R12).

---

## M0 — Foundations ✅ (done 2026-11-21)

- [x] Public repo, MIT license, NOTICE with upstream attribution
- [x] npm-workspaces monorepo (core / shaders / demo), Vite + Vitest + strict TS
- [x] CI: typecheck + unit tests + demo build (node) and naga WGSL validation (rust)
- [x] Pages deployment workflow + demo shell with WebGPU capability probe
- [x] `packages/core`: bit-exact Godot hash ports (`murmur3One32/OneFloat`,
      `fmix32`, `vertexHash`, `edgeHash`) with independent reference vectors
- [x] `packages/core`: byte-exact GPU struct layouts + offset-pinning tests
- [x] `packages/shaders`: `lm_dilate.wgsl` ported as the **reference kernel**
      (conventions, provenance header, quirk markers)
- [x] Docs: architecture, design, tech stack, risks, decisions, playbook, roadmap

## M1 — Data plane (CPU: scene → GPU buffers) ✅ (done 2026-11-22)

Everything here is unit-testable without a GPU.

- [x] `BakeScene` / input types per DESIGN §1 (meshes, lights, probes, env)
- [x] `@lightmapper/unwrap`: watlas integration, Godot presets (ADR-0002),
      worker-hosted, `uv2` normalization to atlas-space inputs — consumed
      via `xatlas-wasm` (ADR-0002's "own emscripten wrapper of unpatched
      upstream xatlas" fallback, materialized); presets and the xref + UV
      normalization contract ported from `xatlas_unwrap/register_types.cpp`
- [x] Atlas packer: port `_blit_meshes_into_atlas` bruteforce sizing +
      `partial_pack_rects`; padding rule `max(2, denoiserRange) × supersampling`
      — unit tests incl. Godot's "center in oversized region" `+1` offset quirk
- [x] Accel structure (worker): vertex dedup via `vertexHash` (M0 ✅), seam
      detection via `edgeHash` + `EdgeUV2` equality rules, grid plotting
      (recursive 8-subdivision + `triangle_box_overlap`), cluster median-split
      + AABBs, grid texture data (`rg32uint`, `count | cluster_index` pairs)
      — byte-verified against a C++ extraction of the upstream code on 400
      random scenes (worker host lands with the driver wiring, M2)
- [x] Buffer packing: `pack*()` helpers into the M0 struct writers;
      `cluster_data` merged buffer layout (ADR-0005)
- [x] Light list assembly + type-sort (Godot sorts by type — preserve!)
- [x] Probe generation (`subdiv_4/8/16/32` bounds grid → probe positions)
- [x] Unit tests: known-scene accel dumps (hand-computed small cases),
      seam detection on a seam-bearing quad pair
- **Exit criteria:** met — the accel-structure, atlas and packer ports were
  compared byte-for-byte against standalone C++ extractions of the pinned
  upstream code (hash funcs, SAT, SortArray, stb_rect_pack) on randomized
  scene streams; hashes/structs/lights/probes are pinned by reference
  vectors. A native `DEBUG_TEXTURES` golden pass stays recommended at the
  M2 boundary per the verification model.

## M2 — G-buffer stage (first GPU) ✅ (done 2026-11-27)

- [x] Driver skeleton: private `GPUDevice`, resource registry, bind-group
      factory for the canonical map, `Params` ring buffer (ADR-0003)
- [x] `lm_raster.wgsl` port: vertex pulling from storage buffer (fallback:
      indexed draw with real vertex buffers), position smoothing
      (`FA_SMOOTHEN_POSITION`), unocclude texel-size via `dpdx/dpdy`
- [x] Split-pass A/B (ADR-0004) + depth32; half-pixel `uv_offset` quirk
- [x] Edge-expansion emulation of the wireframe pass (ADR-0007)
- [x] `lm_unocclude.wgsl` port (4-tangent push-out, `bias × 10` quirk)
- [x] Readback path: per-slice `copyTextureToBuffer` with 256 B rows, rgbah
      → `Uint16Array` + PNG preview helper
- [x] `@lightmapper/gbuffer` (minimal): albedo/emission-on-UV2 raster from
      simple materials (albedo texture × (1−metallic), alpha, emission) —
      the `bake_render_uv2` replacement
- [x] Demo page upgrade: "run M2 stage" button rendering the position/normal
      textures of the fixture scene
- Notes: the accel-structure **worker host** deferred from M1 landed with
  the driver wiring (`AccelWorkerHost`); WGSL sharing uses a tiny
  `#include` resolution (include-once, like Godot's preprocessor) in both
  `@lightmapper/shaders` and `tools/wgsl-check` — `lm_common_inc.wgsl`
  maps 1:1 to upstream. The indexed-draw vertex-pulling fallback was not
  needed (storage buffers in the vertex stage are core).
- Porting findings worth knowing (all in the playbook): clip-space Y must be
  flipped for WebGPU; read-write rgba32f storage is not portable (unocclude
  is a ping-pong); WebGPU validation errors never throw, so every stage
  runs in an error scope; meshes use Godot's clockwise-front winding
  (ADR-0014). Also fixed on the way: an integer-division bug in the SortArray
  heap path that only the 128³ grid reaches, and a params-ring wrap that
  would have corrupted bakes above 128 atlas slices (now a loud error).
- **Verified** on software WebGPU with `tools/verify-demo-remote.py`: wall
  positions exact to < 0.01 texel, normals exact, edge ring covered without
  bleed, and the un-occlusion mask predicted for all 58k floor texels
  (0 mismatches) — which exercises the ported `trace_ray` DDA.
- **Exit criteria:** analytic checks pass; humans verify the position/normal/
  unocclude atlases on the Pages deployment after merge; golden EXR
  comparison of `1_position_*.exr` / `1_normal_*.exr` vs native remains
  recommended when a GPU machine is available (playbook §7) — it is also
  what decides the open edge-expansion deltas noted in ADR-0007.

## M3 — Direct light ✅ (done 2026-12-05)

- [x] `lm_primary.wgsl` port: `trace_ray` DDA + cluster/triangle bit-trick
      traversal (`firstTrailingBit`), `ray_hits_triangle` with bias rules
      (front-face `distance − bias` quirk), cull-mode handling — the
      traversal core was already ported and verified in M2
      (`lm_trace_inc.wgsl`); M3 added the shadow ray's hit query
      (`trace_ray_closest_hit_triangle_albedo_alpha`)
- [x] `trace_direct_light` port: directional/omni/spot attenuation, spot rim,
      Halton-disk AA over texel, Vogel-disk soft shadows incl. the
      early-inference optimization, transparency continuation
      (`transparency_rays`), shadow tracing — in `lm_direct_light_inc.wgsl`,
      shared with the M4 bounce/probe kernels
- [x] Region-chunked dispatch loop + `onSubmittedWorkDone` awaits (ADR-0009),
      progress callbacks, cooperative cancel between regions
- [x] Demo upgrade: bake direct-only lightmap of the fixture scene, render
      result in-page (2D view of the atlas slices, live exposure)
- Notes: the kernel's `USE_SH_LIGHTMAPS` / `USE_SHADOWMASK` variants are
      compiled in as pipeline override constants (ADR-0015); the SH variant
      runs end to end since M4, the shadowmask variant is still compiled
      only (its driver support lands with M5). One orchestrator, one entry point per milestone
      (`bakeDirectLight`, ADR-0017); the shared per-bake GPU state lives in
      `driver/gpu-bake.ts`. Upstream's binding 1 ("will be unused") is not
      declared, so no `light_dest_tex` exists in the primary pass.
- **Verified** on software WebGPU with `tools/verify-demo-remote.py --stage
  m3`: the fixture's ceiling (58,081 texels) and front wall (44,929) equal
  the omni attenuation law to f16 precision, the short box's umbra is
  exactly 0, and no NaN/Inf/negative texel exists in 397,780 lit ones; nine
  micro-scenes match closed-form expectations with 0 mismatches (directional
  light, hard shadow, spot cone + rim, range cut-off, transparency chain,
  light masks/exposure, the up/down-facing shadow asymmetry, and a
  Vogel-disk penumbra that is unbiased against a Monte-Carlo reference).
  A micro-scene's whole readback was bit-identical across repeated bakes
  in a page and across page loads (determinism probe). Both checks,
  `--stage m2` and `--stage m3`, also pass against the deployed Pages
  site (`--url`, 2026-12-05).
- Porting findings worth knowing (all in playbook §9, kept on purpose —
  ADR-0016): Godot's lightmapper casts **no direct shadows on surfaces
  facing straight down** (ceilings), traces only half of its soft-shadow
  rays and yields NaN below 32 rays, leaks light along occluder silhouettes
  through the bilinear albedo lookup, and can drop a lone flat mesh from its
  acceleration grid entirely. The last one no longer surfaces as a cryptic
  GPU error: the bake refuses with an explanation.
- Also fixed on the way: the M2 stage's validation scope was popped twice on
  the failure path (it could consume a caller's scope on a caller-owned
  device) — `withGpuValidation` pops exactly once, pinned by tests.
- **Exit criteria:** analytic checks pass; humans verify the direct-light
  atlas on the Pages deployment after merge (shadows of the two boxes on
  floor and walls, soft penumbrae; the ceiling is unshadowed *by design*
  here — §9.1); golden `2_light_primary_*.exr` comparison recommended when a
  GPU machine is available (playbook §7) — compare against our `lightSource`.

## M4 — Indirect light + probes — est. 2–4 weeks

- [x] `lm_secondary.wgsl`: `trace_indirect_light` path loop (Russian
      roulette, transparency depth juggling, emission gathering, albedo
      throughput), `USE_LIGHT_TEXTURE_FOR_BOUNCES` variant,
      env-panorama miss color (rgba16f, ADR-0006) — the loop is in
      `lm_indirect_light_inc.wgsl`, shared with the probes kernel
- [x] Ray-chunk accumulation across dispatches — a **ping-pong between two
      light textures, parity per atlas slice** (ADR-0018): a read-modify-
      write rgba16f image is not portable
- [x] `lm_light_probes.wgsl`: SH L2 accumulation, `4 / ray_count` final-chunk
      scaling quirk, cross-dispatch accumulation in a read_write storage
      buffer
- [x] `lm_pack_l1.wgsl` (SH L0/L1 packing, `×8 + 1e-6` divisor quirk),
      wired as `bakeDirectionalSH`
- [x] Demo upgrade: bounces slider, probes overlay visualization (debug
      spheres not required — color pickers on a grid acceptable)
- Notes: `bakeIndirectLight(scene, options)` is the entry point (ADR-0017) —
  G-buffer → primary → secondary → probes → SH pack → readback — returning
  the lightmap (direct + indirect), the primary pass's two atlases and the
  probes; `probeIrradianceOverPi` evaluates the latter with Godot's renderer
  math. With probe generation disabled a bake still carries Godot's 8
  bounds-endpoint probes after the user's.
- **Verified** on software WebGPU with `tools/verify-demo-remote.py --stage
  m4`. On the fixture (1024×512 × 2 slices, 32 rays per texel, one bounce,
  406 probes × 64 rays): 397,780 lit texels, none NaN/Inf/negative, and
  every one of them receives bounce light (mean indirect 0.43 / 0.39 /
  0.32; the ceiling's 61,009 included). The room's own light is warm, so
  colour bleeding is measured against controls: the floor next to the red
  wall is 34 % redder than the middle of the floor (r/g 1.50 against 1.12)
  and next to the green wall 26 % greener (g/r 1.13 against 0.89); the
  probes' two halves control each other (red side r/g 1.31 against the
  green side's 0.87; green side g/r 1.15 against 0.76). All 126 probes in
  the room's air see bounce light (median L0 0.54), the 16 inside the two
  boxes only the shadowed floor under them (largest coefficient 0.019), and
  no probe outside the room more than a rim leak (117 clear of it: largest
  0.023). On 23 micro-scenes (27 bake checks) every rule of the shared path
  loop matches its closed form with 0 mismatches: the first bounce and
  emission gathering against Lambert's view factors, the back-face and
  front-face transparency paths, the panorama mapping with and without
  rotation, the f16 ray-chunk accumulation bit for bit, all four packed
  SH-lightmap layers, zero bounces, and the probes — a constant panorama,
  an emissive cube, a single face, the bounce chain for 0–3 bounces, a
  transparent shell, the double ray bias behind a wall and a coplanar
  floor. Two full runs agreed on every reported number — and so did a third
  against the deployed Pages site: `--stage m4 --url
  https://mode777.github.io/lightmapper-web/` passes with the same numbers
  (2026-12-06), as do `--stage m2` and `--stage m3` on that build.
- Porting findings worth knowing (playbook §9.6–9.10, kept on purpose —
  ADR-0016): bilinear lookups at a chart's edge blend with empty texels,
  so a hit near a rim reads partly transparent; the f16 accumulation across
  ray chunks drifts by a deterministic number of units (+16 ulp at 512 rays
  in 128 chunks); the rasterizer snaps vertices to 1/16 pixel on the
  verification box, which moves a chart corner by up to 1/32 texel; a path
  skips every surface within 2·bias of its biased origin, so probes just
  behind a wall look into the room; and of two coplanar faces the front one
  wins, so a closed box on a floor shows the floor to probes inside it.
  An analytic check has to know all of them to be worth running.
- Also fixed on the way, both found by the analytic check on the device:
  the first ping-pong counted chunks globally and lost every second atlas
  slice's bounce light (ADR-0018, pinned three ways); and the SH pack pass
  named a pipeline override its shader never reaches — a silent validation
  error no unit test could see, so the recording fake device now derives a
  module's real override interface and applies the same rule.
- **Exit criteria: met** (2026-12-06) — the analytic checks pass on the
  deployed build, and bounce light, colour bleeding and the probe overlay
  were verified by a human on the Pages deployment. Optional, and still
  open: a golden `4_light_secondary_*` / `6_lightprobes.exr` comparison
  when a GPU machine is available (playbook §7) — probes and lightmap
  against ours.

## M5 — Finishing passes ✅ (code done 2026-12-13; see the exit criteria)

- [x] `lm_denoise.wgsl`: verbatim JNLM port (ADR-0010) incl. SH 4-slice mode
      and `region_size / 2` chunking for SH
- [x] Seam blend raster passes (`lm_blendseams_{lines,triangles}.wgsl`), the
      9-offset `uv_offsets` schedule, z-buffer masking, alpha-blend state
- [x] Wire dilate into the driver (kernel already ported in M0 ✅)
- [x] Shadowmask mode (optional flag; `USE_SHADOWMASK` define)
- [x] Tone-mapped PNG + rgbah download buttons in the demo
- Notes: `bakeLightmap(scene, options)` is the entry point — the whole stage
      graph (ADR-0017), G-buffer → direct → indirect → probes → denoise →
      dilate → blend seams → readback — returning the finished lightmap, the
      un-finished one it was derived from, the probes and, on request, the
      shadowmasks. The two light textures swap exactly where Godot
      `SWAP`s them, so each pass reads the one the previous one wrote. The
      shadowmasks are rgba8unorm, and WGSL binds a storage format into the
      binding's type, so the denoise and dilate runs over them use kernel
      twins with an `rgba8unorm` destination (ADR-0019). The fixture has no
      seams of its own — separate meshes, flat boxes, charts that touch in
      the atlas — so the M5 demo scene adds a platform of four coplanar
      quads in four charts (`finishingScene`), and the demo's seam-lines
      toggle shows where they are.
- **Verified** on software WebGPU with `tools/verify-demo-remote.py --stage
      m5`, against a model of each kernel written from the GLSL
      (`tools/selfcheck/m5-finishing-passes.js`), on 12 micro-scene checks:
      the dilate bit for bit (4,096 texels; 992 of them lit texels that took
      their left neighbour's light, 451 padding texels filled); the JNLM
      denoiser at three parameter sets — every texel equal to the model to
      the last f16 unit — and on SH lightmaps (16,384 texels, one unit at
      most); the seam blend on a 2×2 block of coplanar quads: with Godot's
      debug flag exactly the 223 predicted texels painted yellow and the
      609 predicted chart texels magenta, then the blend itself equal to the
      model to the last f16 unit, alone and after the denoiser; and the
      shadowmask — raw the slab's footprint to the byte (4,084 texels; 12
      within a quarter texel of the umbra's edge left out), denoised to the
      byte (2,504), absent with Godot's warning, and of the first of two
      dynamic lights. On the fixture (1024×512 × 2 slices, 32 rays per
      texel, one bounce, denoiser on; ≈ 507 s on the box): no NaN/Inf or
      negative texel before or after, every one of the 1,048,576 texels'
      coverage after the dilate as predicted (34,654 padding texels lit),
      the mean step between lit neighbours down from 0.167 to 0.017 and the
      mean light within 2 % (1.132 → 1.112). Three full runs agreed on
      every reported number, and so did a fourth against the deployed Pages
      site: `--stage m5 --url https://mode777.github.io/lightmapper-web/`
      passes with the same numbers (2026-12-13), as do `--stage m2`,
      `--stage m3` and `--stage m4` on that build — the M5 driver work (the
      light pair handed from stage to stage, the un-occlusion reach with
      the denoiser off) regressed none of the earlier stages. CI and the
      Pages deploy of the push are green.
- Porting findings worth knowing (playbook §9.11, §9.12): the dilate
      replaces every lit texel that has a lit left neighbour with that
      neighbour's light — the finished lightmap is the baked one shifted by
      one texel; and a seam line covers a half-open run of texels on the
      verification box — the texel at its larger-coordinate end is not
      drawn. A blend factor Godot never varies (`uv_offsets[0].z` for all
      eight shifted draws), a triangle pass that inherits the line pass's
      half-pixel offset, and a debug flag that paints the depth mask magenta
      are marked in the driver.
- **Exit criteria:** the analytic checks pass on the deployed build and
      the kernels equal the *math* on software WebGPU; "denoiser effective"
      and "seams smooth" are to be verified by a human on the Pages
      deployment (the M5 card shows the un-finished and the finished
      lightmap side by side, and paints the seam lines on request). The
      **visual parity check against a native Godot bake is still open**: it
      needs a GPU machine. The demo's M5 card
      loads PNG exports of a native bake next to ours (difference view and
      mean deviation), and the rgbah download is our side of a golden
      comparison (playbook §7).

## M6 — The demo & package polish ✅ (2026-12-15)

- [x] Cornell-box scene (procedural geometry + one area-ish light approximation
      via omni; emissive panels) with glTF loading via `@lightmapper/io` — the
      demo's Cornell box is the frozen verification fixture (6 walls, two
      boxes, an emissive ceiling panel, one omni + one faint directional); the
      same geometry ships as a GLB exported by the demo, loaded back either
      with its own `TEXCOORD_1` or unwrapped on load by the page's xatlas
      worker, and a file picker takes any `.glb`/`.gltf` (with the files it
      references)
- [x] Baking UI: quality/bounces/bias/atlas-size controls, progress bar with
      stage messages, cancel button, timing readouts — plus the denoiser
      toggle; the readouts are per stage, and the totals are on screen
- [x] Result viewer: lightmapped scene rendered with the baked atlas
      (WebGPU render pipeline in the demo; three.js adapter optional) — a
      small consumer of DESIGN §6's outputs: static meshes sample the finished
      lightmap per fragment, a moving sphere is lit per vertex by the probes'
      L2 SH, probe markers, orbit camera, exposure, unlit/albedo and
      probes-only views, PNG/rgbah/probe downloads (ADR-0024)
- [x] `tsup` builds + `exports` map for npm publish (ADR-0012 follow-through) —
      ADR-0023: one ESM bundle per entry (+ the worker beside it), `.d.ts`,
      WGSL bundled, npm dependencies external; the `development` condition
      keeps the monorepo on source; `tools/check-packages.mjs` imports the
      built entries in CI
- [x] README refresh with real screenshots, browser support matrix
- [x] Capability gates: friendly errors for missing WebGPU / low limits —
      ADR-0021: the demo's probe card reports the adapter and the limits, the
      bake refuses a device below a limit or a scene that does not fit with a
      typed error naming the limit, and a private device can request a larger
      `maxStorageBufferBindingSize`
- **Verified** on software WebGPU with `tools/verify-demo-remote.py --stage
  m6`: the M6 card itself (low quality, one bounce, denoiser on) baked the
  fixture to 1024×512 × 2 slices at 32 rays per texel, 406 probes × 64 rays,
  no warnings, in 471 s on the box — un-occlude 3.6 s, direct light 118 s,
  bounces 293 s, probes 0.9 s, denoise 55 s — and its stage messages and
  timings cover the whole pipeline. The viewer's frame — rendered offscreen
  and read back, since a WebGPU canvas photographs white on the box — shows
  the red wall left of the green (r/g 1.74 against 0.72), a lit ceiling and
  floor well above the dark corner outside the room's opening (230 / 188 /
  11 of 255 at exposure 2), and the dynamic sphere: all 835 pixels it changes
  lie within 26.5 px of where the camera projects it, lit (mean 192), so the
  probes light a surface that is not in the lightmap; the lit view differs
  from the unlit albedo view in 60,861 pixels; no uncaptured GPU error. The
  same scene through glTF, on the build's own loader and exporter: the
  fixture exported to a 13.1 KiB GLB and loaded back through `TEXCOORD_1`
  reproduces the atlas layout (1024×512 × 2) and byte-identical
  acceleration buffers (130,108 plotted indices; all seven buffer hashes
  equal), and the unwrapped variant runs xatlas in the page's worker (68 ms,
  512×512 × 2 slices, UV2 in 0–1). The 480×270 frame is
  `docs/images/m6-view.png` (`--view`). The same check passes against the
  deployed Pages site (`--stage m6 --url
  https://mode777.github.io/lightmapper-web/`, 2026-12-15) with the same
  numbers — the bake stages, the viewer metrics and the round-trip hashes —
  so the deployed build's module wiring, worker and xatlas wasm asset are
  what was checked; CI and the Pages deploy of the push are green.
- **Exit criteria (the working demo):** open the Pages URL on a desktop
  browser → load/see the scene → click Bake → watch progress → see the scene
  lit by its own baked lightmap + probes. **Met** by the deployed page: the
  bake card is the first thing after the capability probe, bakes the Cornell
  box (or a glTF of it, or your own file) and shows the result in the viewer,
  with the older cards kept below as stage diagnostics; the analytic check
  passes on the deployed build (2026-12-15), and a human verified the
  deployed page on the desktop (2026-12-15): the bake card, its progress and
  timings, the viewer lit by its own lightmap and probes. Optional, and still
  open: the visual-parity check against a native Godot bake when a GPU
  machine is available (playbook §7).

## M7 — Library packaging & release polish ✅ (2026-12-15)

- [x] Curated public entry points for all five packages, pinned by
      `public-api.test.ts` snapshot tests; driver internals unexported
      (ADR-0025)
- [x] Package `exports` maps dist-only (`types` → `dist/index.d.ts`,
      `import`/`default` → `dist/index.js`, `./package.json`); source
      resolution for the monorepo via `tsconfig` paths and Vite/Vitest
      aliases; `files` ships `dist` + README/LICENSE/NOTICE, no `src`/tests
- [x] `@webgpu/types` dependency + d.ts reference in `@lightmapper/core`
      (consumers typecheck without a manual `types` entry)
- [x] Clean package DAG: gbuffer is a leaf (material types + pinned local
      binary16 copy), core bundles shaders and drops the runtime shaders dep
- [x] Per-package READMEs, legal-file sync/check, metadata, `sideEffects:
      false`, `publishConfig.access: public`, coordinated 0.1.0 version
- [x] Tarball checks (`check:packs`: contents/exports, `publint --strict`,
      `attw --profile esm-only`) and clean-project consumer smoke test
      (`check:consumer`: tarball install, Node import, strict `tsc`, Vite
      build with workers/wasm/WGSL)
- [x] Release tooling: `tools/version.mjs`, `tools/release-check.mjs`,
      `tools/sync-legal.mjs`, `docs/RELEASING.md`, `CHANGELOG.md`, and the
      `v*` tag → provenance-publish workflow (`publish.yml`)
- [x] Consumer docs + sample: `docs/USAGE.md`, `examples/basic`, TypeDoc
      (`npm run docs:api`), root README refresh, DESIGN/ARCHITECTURE/TECH_STACK
      updated

## Showcase page & HDRI input ✅ (2026-12-15)

- [x] `demos/cornell` is a mobile-friendly showcase: scene picker with
      Cornell Box, a procedural Sponza-inspired Atrium (sun + procedural sky
      environment), Suzanne under a real studio HDRI (Khronos glTF sample
      unwrapped on load + Poly Haven CC0 HDRI) and glTF upload; roadmap card
      removed, M2–M5 stage diagnostics kept in a collapsed developer panel so
      the remote analytic checks still pass (ADR-0026)
- [x] Viewer: per-scene cameras/probe-sphere orbits, transparent canvas with
      a tone-mapped environment backdrop, two-pointer pinch zoom; offscreen
      self-check path unchanged
- [x] `@lightmapper/io`: `parseRadianceHdr` Radiance RGBE `.hdr` equirect
      decoder (flat/old-RLE/new-RLE) for `scene.setEnvironment({ panorama })`
- [x] Showcase scenes pinned by CPU tests (atlas layout ≤ 1024² × 1 slice,
      acceleration structure, probes, materials, HDR parsing/composition)
- [x] Verified on software WebGPU: `--stage m2` still passes on the rebuilt
      showcase page and the desktop page renders the showcase layout cleanly

## Post-M6 candidates (not scheduled)

- Area lights (master/4.6-only; `lm_area_lights_inc.glsl` + `Light` fields)
- `three.js` / Babylon adapters in `packages/adapters` (the demo's viewer is a
  consumer reference, not an adapter — ADR-0024)
- EXR output and a full glTF texture pipeline in `@lightmapper/io` (KTX2,
  `KHR_texture_transform`, a scene exporter with textures)
- Streaming bake (atlas slices one-at-a-time for memory-constrained devices)
- wasm accel-structure leaf (R8) and worker pool sharding
- Optional OIDN-in-wasm denoiser as an alternative to JNLM
- The visual parity check against a native Godot bake (needs a GPU machine;
  playbook §7)
