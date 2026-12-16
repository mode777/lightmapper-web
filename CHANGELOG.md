# Changelog

## 0.1.0 — 2026-12-15

First library-ready release: the Godot 4 GPU lightmapper port as five
publishable ESM packages (`@lightmapper/core`, `@lightmapper/shaders`,
`@lightmapper/gbuffer`, `@lightmapper/unwrap`, `@lightmapper/io`).

### Changed

- Package entry points are curated public APIs with explicit exports
  (ADR-0025); driver internals are no longer exported from the package roots.
- `exports` maps now point consumers at built `dist` JavaScript and `.d.ts`
  declarations (the source-only `development` condition was removed; the
  monorepo resolves sources through `tsconfig`/Vite/Vitest aliases).
- `@lightmapper/core` depends on `@webgpu/types` and references it in the
  public declarations, so consumers no longer need a manual `types` entry.
- `@lightmapper/gbuffer` is a leaf package: material/UV2-image types moved
  there (re-exported by core) and its binary16 writer is pinned identical to
  core's by a parity test; the core ↔ gbuffer package cycle is gone.
- `@lightmapper/core` no longer lists `@lightmapper/shaders` as a runtime
  dependency (the kernels are bundled into core's dist).
- Every package ships `README.md`, `LICENSE` and `NOTICE.md`, package
  metadata (repository/homepage/bugs/keywords), `sideEffects: false` and
  `publishConfig.access: public`.
- Output/preview documentation corrected: PNG preview helpers live in
  `@lightmapper/core`; EXR export is still a post-M6 candidate.
- Demo page replaced by a mobile-friendly showcase: scene picker with Cornell
  Box, a Sponza-inspired Atrium (procedural sun + sky environment), Suzanne in
  an HDRI-lit studio (Khronos glTF sample, xatlas-unwrapped on load) and glTF
  upload; the roadmap card is gone and M2–M5 diagnostics moved to a collapsed
  developer panel.
- Added `parseRadianceHdr` to `@lightmapper/io` — a dependency-free Radiance
  `.hdr` (RGBE) equirect panorama decoder for `scene.setEnvironment`.

### Added

- Package checks: tarball content checks, `publint`,
  `@arethetypeswrong/cli`, and a packed-tarball consumer smoke test
  (install + `tsc` + Vite build with workers/wasm).
- Release tooling: `tools/version.mjs`, `tools/release-check.mjs`, legal
  sync/check, and a tag-triggered provenance publish workflow.
- Minimal consumer example (`examples/basic`), usage guide (`docs/USAGE.md`),
  release guide (`docs/RELEASING.md`) and TypeDoc API generation.
- Public API snapshot tests for all five packages.
