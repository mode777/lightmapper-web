# Risk register

*Last updated: 2026-12-15 (M6). Review at every milestone boundary.
IDs are stable; never renumber.*

## Summary

| ID | Risk | L | I | Mitigation | Status |
|----|------|---|---|------------|--------|
| R1 | Shader translation drift (esp. JNLM denoiser, seam blending) | M | H | naga validation gate; faithful-port rule with `GODOT-QUIRK` markers; analytic self-checks on software WebGPU (`verify-demo-remote.py`, one stage per milestone: the G-buffer against the fixture geometry, direct and indirect light against closed-form expectations, the finishing passes against a **model of each kernel** — the denoiser to the last f16 unit, the dilate and the seam blend's painted texels exactly); golden-image comparison vs native Godot dumps (playbook §7), with the demo's M5 card as the side-by-side | Open — every stage verified analytically; the comparison with a native bake still needs a GPU machine |
| R2 | Edge-texel artifacts from missing wireframe pass | M | M | Edge-expansion emulation (ADR-0007); validated analytically in M2 on the fixture: the ring the fill pass misses is covered (0 missed, 0 bleed). Two open deltas vs upstream's 1-px wire — shape-dependent ring width (down to ~0.17 texel on thin triangles) and ring positions off by up to ~1 texel along the surface (ADR-0007 note). Decide on native goldens | Open |
| R3 | Mobile/tile-GPU memory pressure (~70–100 B per atlas texel × slice) | H* | M | Default atlas caps (1024–2048), explicit `destroy()` of stage targets (better than Godot), quality presets, docs. *High only if mobile is targeted | Open |
| R4 | `read_write` storage-texture gaps on some drivers | **realized** | M | Dawn rejects read-write rgba32f storage ("does not support storage texture access ReadWrite"). Unocclude uses the ping-pong (sampled source + write-only destination) since M2, the bounce accumulator since M4 (ADR-0018; Dawn rejects rgba16float ReadWrite as well) — and the probe pass shows the other way: a storage *buffer* may be read_write. Related, M5: the storage *format* is part of a WGSL binding's type, so a kernel Godot runs over rgba16f and rgba8 textures needs a module per format (ADR-0019) | Mitigated |
| R5 | Browser GPU watchdog kills long traces / device lost | M | H | Keep Godot's region chunking + `await onSubmittedWorkDone()` between regions (ADR-0009); adaptive region size; cancellation support | Open |
| R6 | `float32-filterable` absent (env panorama) | C | L | Convert panorama to rgba16f at upload (ADR-0006); optional feature-detect to keep rgba32f where available | Open |
| R7 | 9 storage buffers in probe mode vs core-guaranteed 8 | L | M | Cluster buffers merged into one from day one (ADR-0005) → exactly 8 with the probe accumulator; the probe pass runs on the verification box | Mitigated (verified M4) |
| R8 | TS accel-build perf on multi-million-triangle scenes | M | M | Web Worker + typed arrays from the start; optional wasm leaf (reusing Godot's C++ verbatim) if profiling demands | Open |
| R9 | Upstream drift (area lights landed in master/4.6; 4.7 will evolve) | C | L | Port from 4.5-stable semantics; area lights are an optional add-on; provenance headers make diffs against upstream mechanical | Accepted |
| R10 | Safari/iOS WebGPU quirks (limits, storage textures, fp16 filtering) | M | M | Capability probe in demo; feature-detect `read_write` storage textures & `float32-filterable`; document per-browser matrix in demo | Open |
| R11 | Scope creep toward a full path tracer / renderer | M | M | Non-goals in ARCHITECTURE §1; roadmap gates features by milestone; ADR required for anything smelling like a renderer | Open |
| R12 | Maintainer SSH verification box has no usable GPU | C | L | Treat as build box, plus its software WebGPU (SwiftShader in headless Chrome) for the analytic check `tools/verify-demo-remote.py`; GPU-class verification via Pages (humans) or contributor machines; CI stays GPU-free by design. The box is shared with other projects: its disk filled up once (SFTP then lands empty uploads), so the check refuses below 8 MiB free and warns below 512 MiB. What SwiftShader verifies is the *math*: its rasterizer has coarser vertex snapping than hardware (playbook §9.8) and its own rule for the last texel of a line (§9.12), so values that depend on either can differ on a GPU at single texels | Accepted |
| R13 | Loss of bit-exact hash/struct parity during refactors | M | H | Reference-vector unit tests (hash), offset-pinning tests (structs); CI-enforced; rule in AGENTS.md | Mitigated by tests |
| R14 | watlas maintenance stall | L | M | watlas is a thin wrapper over unpatched upstream xatlas; building our own emscripten wrapper is a documented 1–2 day fallback (ADR-0002) | Open |
| R15 | Float64 leakage in JS math (hashing, bias, grid math) | M | H | f32 discipline rule (AGENTS.md), `Float32Array` storage, `Math.fround` in hot paths, review checklist item | Open |
| R16 | A scene made of a single flat mesh bakes to an empty acceleration grid (upstream float32 fragility; Godot silently bakes without ray hits) | L | M | Refused before any GPU allocation with an explanation (`createGpuBake`); outcome pinned by `lone-flat-mesh.test.ts`; a fix (bounds epsilon or tolerance in the plot's overlap test) needs an ADR (playbook §9.5, ADR-0016) | Mitigated (loud failure) |
| R17 | Upstream defects reproduced on purpose look like port bugs (no direct shadows on ceilings, half-traced soft shadows, NaN below 32 rays, silhouette leaks, the dilate shifting the lightmap one texel) | C | M | Catalogued with evidence in playbook §9; each pinned by the analytic self-check or a unit test so a change is deliberate (ADR-0016); the demo page states the ceiling behavior and the dilate's shift; golden comparisons must expect them | Accepted |
| R18 | Silent GPU errors outside the driver's validation scopes (out-of-memory, internal) leave wrong lightmaps behind a passing-looking check | L | M | The M3 self-check listens to the device's `uncapturederror` during the micro-scene bakes and fails on any; the verdict logic is unit-tested | Mitigated |
| R19 | A pipeline names an overridable constant that the shader module's interface does not have (WGSL drops an `override` nothing reachable uses): a silent validation error, every dispatch a no-op | **realized** | M | Hit the SH-lightmap pack pass; every unit test passed because the fake device never looked at shaders. The recording fake now derives the module's interface from its source and fails the error scope (playbook §5.21); the `shLightmaps` micro-scenes run the path on a device | Mitigated |
| R21 | `@lightmapper/io` reads a subset of glTF 2.0: no KTX2/WebP texture decode, no skinning, morph targets in their base shape, external URIs only through a caller's `loadUri`, extensions beyond `KHR_lights_punctual`, `KHR_materials_emissive_strength` and `KHR_node_visibility` ignored | M | M | The loader warns where a limitation changes a result; ADR-0022 records what is honoured, and the conventions are pinned in `packages/io/test/gltf.test.ts` (container, accessors incl. sparse/normalized/interleaved, winding, UV sets, materials, lights) and by the round-trip test in the demo; unsupported input is refused with a reason, not baked wrong | Accepted (documented subset) |
| R22 | The demo's viewer is mistaken for a renderer (or grows into one) | L | M | ADR-0024: it lives in the demo, consumes the public outputs, is not exported, and does not grow post-processing; `packages/adapters` (three.js) stays the integration path (post-M6) | Accepted |
| R23 | Published packages break for consumers: an unbuilt worker URL, TypeScript sources in the tarball, a `?raw` import left behind, an exports map that hides the sources from the monorepo | M | M | ADR-0023: tsup bundles ESM + d.ts, `?raw` inlined by a shared plugin, workers emitted beside `dist/index.js`; the `development` condition keeps the monorepo on source; `tools/check-packages.mjs` imports every built entry in CI and checks the surface, the worker files and the WGSL strings | Mitigated (checked in CI) |
| R24 | The viewer or its shader is verified on a canvas that photographs white on the box, hiding a broken pipeline | L | H | `--stage m6` reads the viewer's frames back **offscreen** (rgba8unorm + `copyTextureToBuffer`) and judges their content (wall tints, ceiling brightness, the dynamic sphere near its projection, lit vs albedo differing); uncaptured GPU errors fail the run, as in M3 | Mitigated |
| R20 | Analytic references assume ideal rasterization and ideal ray origins; the real ones differ (sub-pixel snapping, the half-pixel shift, the double ray bias) and make a correct kernel look wrong at rims and behind thin walls | **realized** | M | References are evaluated at each texel's G-buffer position; the effects are catalogued with measurements (playbook §9.6–§9.10) and pinned by micro-scenes; the fixture asks "no more than a leak" where "exactly black" is not a property of the scene | Mitigated |

## Notes on likelihood (L) / impact (I)

- **C = certain, H = high, M = medium, L = low.**
- R3 marked `H*`: only high if we promise mobile support; the demo targets
  desktop-class WebGPU initially and the probe page communicates capability.

## Memory budget reference (R3)

Per atlas texel × slice (bytes): albedo 4 + emission 8 + position 16 +
normal 8 + unocclude 16 + source/accum/dest rgbah 8×(2–3, ×4 with SH) +
shadowmask 4 ⇒ roughly:

| Atlas | Slices | Non-SH | SH (×4 accum) |
|---|---|---|---|
| 1024² | 1 | ~70 MB | ~200 MB |
| 2048² | 1 | ~280 MB | ~800 MB |
| 2048² | 4 | ~1.1 GB | n/a (use smaller) |

Driver must free raster targets before trace phases and cap defaults
accordingly (see ARCHITECTURE §5 Memory).
