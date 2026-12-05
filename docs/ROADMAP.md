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
  vs. the lighting math, nine micro-scenes). Not a CI gate,
  but run it before asking for visual verification — WebGPU validation
  errors never throw, so a broken stage otherwise looks like an empty bake.
- **Golden (on-demand):** byte/image comparison against native Godot dumps on
  a GPU machine (methodology: PORTING_PLAYBOOK §7). Recommended at M2, M3, M5
  boundaries; not a CI gate.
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
      compiled in as pipeline override constants (ADR-0015) — naga-validated
      but not yet executed on a GPU; the driver support (4× accum layers,
      shadowmask texture) lands with M4/M5. One orchestrator, one entry point per milestone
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

- [ ] `lm_secondary.wgsl`: `trace_indirect_light` path loop (Russian
      roulette, transparency depth juggling, emission gathering, albedo
      throughput), `USE_LIGHT_TEXTURE_FOR_BOUNCES` variant,
      env-panorama miss color (rgba16f, ADR-0006)
- [ ] Ray-chunk accumulation across dispatches (accum read-modify-write)
- [ ] `lm_light_probes.wgsl`: SH L2 accumulation, `4 / ray_count` final-chunk
      scaling quirk, cross-dispatch buffer accumulation
- [ ] `lm_pack_l1.wgsl` (SH L0/L1 packing, `×8 + 1e-6` divisor quirk)
- [ ] Demo upgrade: bounces slider, probes overlay visualization (debug
      spheres not required — color pickers on a grid acceptable)
- **Exit criteria:** Pages demo shows color bleeding / bounce light; probe SH
  values sane on the fixture scene (spot-check vs hand-computed single-light
  case).

## M5 — Finishing passes — est. 2–3 weeks

- [ ] `lm_denoise.wgsl`: verbatim JNLM port (ADR-0010) incl. SH 4-slice mode
      and `region_size / 2` chunking for SH
- [ ] Seam blend raster passes (`lm_blendseams_{lines,triangles}.wgsl`), the
      9-offset `uv_offsets` schedule, z-buffer masking, alpha-blend state
- [ ] Wire dilate into the driver (kernel already ported in M0 ✅)
- [ ] Shadowmask mode (optional flag; `USE_SHADOWMASK` define)
- [ ] Tone-mapped PNG + rgbah download buttons in the demo
- **Exit criteria:** visual parity check vs native Godot bake of the same
  fixture scene (side-by-side in the demo or via golden EXRs). Seams smooth,
  denoiser effective at medium quality.

## M6 — The demo & package polish — est. 1–2 weeks

- [ ] Cornell-box scene (procedural geometry + one area-ish light approximation
      via omni; emissive panels) with glTF loading via `@lightmapper/io`
- [ ] Baking UI: quality/bounces/bias/atlas-size controls, progress bar with
      stage messages, cancel button, timing readouts
- [ ] Result viewer: lightmapped scene rendered with the baked atlas
      (WebGPU render pipeline in the demo; three.js adapter optional)
- [ ] `tsup` builds + `exports` map for npm publish (ADR-0012 follow-through)
- [ ] README refresh with real screenshots, browser support matrix
- [ ] Capability gates: friendly errors for missing WebGPU / low limits
- **Exit criteria (the working demo):** open the Pages URL on a desktop
  browser → load/see the scene → click Bake → watch progress → see the scene
  lit by its own baked lightmap + probes. This is the milestone the whole
  roadmap exists for.

## Post-M6 candidates (not scheduled)

- Area lights (master/4.6-only; `lm_area_lights_inc.glsl` + `Light` fields)
- `three.js` / Babylon adapters in `packages/adapters`
- Streaming bake (atlas slices one-at-a-time for memory-constrained devices)
- wasm accel-structure leaf (R8) and worker pool sharding
- Optional OIDN-in-wasm denoiser as an alternative to JNLM
