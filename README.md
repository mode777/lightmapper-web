# lightmapper-web

**Godot 4's GPU lightmapper, ported to WebGPU.** A standalone, browser-native
library that bakes lightmap atlases and light probes for arbitrary scenes —
no engine, no server, no native build step. Feed it meshes, lights and an
environment; get HDR lightmaps back.

> Status: **M6 done — the demo works end to end, verified on the deployed
> site.** Open the [Pages
> demo](https://mode777.github.io/lightmapper-web/), pick a showcase scene —
> the Cornell box, a Sponza-inspired sunlit atrium, or Suzanne lit by a real
> studio HDRI environment (or your own `.glb`/`.gltf`) — click **Bake**, and
> watch it lit by its own lightmap and light probes. Under the hood the whole port runs on
> WebGPU: the CPU data plane (scene model, glTF import, xatlas unwrap, atlas
> packer, acceleration structure) is byte-verified against C++ extractions of
> the upstream code, and every GPU stage — the G-buffer, direct light with
> soft shadows and transparency, path-traced bounces, SH light probes, the
> JNLM denoiser, dilate and seam blend — is checked analytically against its
> math on a software-WebGPU browser. Not done: the visual parity check
> against a native Godot bake (it needs a GPU machine). See the
> [roadmap](docs/ROADMAP.md).
>
> **Library status:** M7 (library packaging & release polish) is done — the
> five packages build, typecheck and pass tarball/consumer smoke checks as
> version 0.1.0, with a tag-triggered publish workflow (ADR-0025).

<p align="center">
  <img src="docs/images/m6-view.png" width="480" alt="The M6 demo: the Cornell box lit by its baked lightmap, a dynamic sphere lit by the baked light probes">
  <br><em>The M6 viewer: the Cornell box lit by its own lightmap; the sphere is a
  dynamic object lit only by the baked light probes (the verification box's
  offscreen frame, <code>--stage m6 --view</code>).</em>
</p>

## Why this exists

Godot 4 ships an excellent GPU lightmapper: software ray tracing in compute
shaders (DDA grid traversal + triangle clusters), multi-bounce path-traced GI,
soft shadows, transparency, SH directional lightmaps, light probes, a JNLM
denoiser, seam blending and atlas slicing. It is:

- **self-contained** — a module (`modules/lightmapper_rd/`, ~5k LOC incl. shaders) that runs on its *own* private rendering device,
- **already software-RT** — no hardware ray tracing, no vendor extensions; exactly what ports cleanly to WebGPU compute,
- **data-driven** — its input contract is plain arrays and images, not an engine scene graph.

And it can never run in a browser inside Godot (web exports use the GL
compatibility renderer; the RD lightmapper is Vulkan/Metal/D3D-only). This
project extracts it instead. The full feasibility analysis lives in
[`docs/research/REPORT.md`](docs/research/REPORT.md).

## Quick start

```sh
npm install @lightmapper/core @lightmapper/io
```

```ts
import { Lightmapper } from '@lightmapper/core';
import { loadGltf } from '@lightmapper/io';

const { scene, warnings } = await loadGltf(glbBytes, {
  // Godot's importer leaves glTF lights dynamic (probes and bounces only);
  // a lightmap bake normally wants them static:
  staticLights: true,
  // meshes without TEXCOORD_1 are unwrapped (xatlas) as Godot's importer does
  generateProbes: 'subdiv_8',
});

const baker = new Lightmapper();                 // or { device } to bring your own
const result = await baker.bake(scene, {
  quality: 'medium',                             // 32 / 128 / 512 / 2048 rays
  bounces: 3,
  denoise: { strength: 1, range: 8 },            // null disables the JNLM denoiser
  atlasMaxSize: 2048,
  onProgress: (fraction, message) => true,       // return false to cancel
});
if (result.ok) {
  result.lightmaps   // per-slice rgba16f arrays — sample atlas uv = uv2 × meshRects[i].scale + offset
  result.probes      // { positions, sh9 } — evaluate with probeIrradiance / probeIrradianceOverPi
  result.shadowmasks // per-slice r8, or null
  result.destroy();  // frees this bake; the baker's device stays
}
```

Without glTF, build a `BakeScene` directly (`scene.addMesh`, `addOmniLight`,
…); the [design document](docs/DESIGN.md) is the API contract, and
`packages/core/src/driver/capabilities.ts` lists the device limits the bake
relies on (all WebGPU core defaults; a device below one fails with a typed
error that names it, not an empty lightmap).

See [`docs/USAGE.md`](docs/USAGE.md) for consuming the outputs in your own
renderer and [`examples/basic`](examples/basic) for a minimal Vite app that
imports the published packages.

## Packages

| Package | Contents |
|---|---|
| [`@lightmapper/core`](packages/core) | Scene model, atlas packing, acceleration structure, the bake driver, the `Lightmapper` class |
| [`@lightmapper/shaders`](packages/shaders) | WGSL ports of Godot's lightmapper kernels (one `lm_*.wgsl` per kernel + shared includes), exported as source strings |
| [`@lightmapper/unwrap`](packages/unwrap) | xatlas unwrapping with Godot's presets — the importer's path (`unwrapForLightmap`) and the bare callback, worker-hosted |
| [`@lightmapper/gbuffer`](packages/gbuffer) | Renders albedo/emission-on-UV2 from glTF-ish materials (replaces Godot's `bake_render_uv2`) |
| [`@lightmapper/io`](packages/io) | glTF 2.0 input (GLB/`.gltf` → `BakeScene`, Godot import conventions) and Radiance `.hdr` panoramas (`parseRadianceHdr`) |
| `demos/cornell` | The mobile-friendly showcase page (deployed to GitHub Pages): scene picker (Cornell Box, Sponza Atrium, Suzanne HDRI Studio, upload glTF), bake card, result viewer, and collapsible stage diagnostics (M2–M5) |
| `examples/basic` | Minimal library consumer: Vite + TypeScript app using the built packages |
| `tools/wgsl-check`, `tools/verify-demo-remote.py`, `tools/selfcheck/`, `tools/check-*.mjs` | naga WGSL validation (CI), the analytic end-to-end check on a software-WebGPU browser, package/pack/consumer checks, release helpers |

Each package's root entry point is curated (ADR-0025): it exposes the
documented public API, not driver internals. `packages/adapters` (three.js
helpers) is a post-M6 candidate; the demo's viewer
([ADR-0024](docs/DECISIONS.md)) consumes the public outputs directly.

## Browser support & bundlers

WebGPU is required; there is no WebGL fallback (design goal). The demo's
capability probe reports the adapter and the limits the bake cares about, and
the bake's pre-flight gates turn a device below a limit into a sentence that
names it.

| Browser | Status |
|---|---|
| Chrome / Edge 113+ (Windows, macOS, Linux) | supported; the reference target |
| Chrome on Android 121+ | supported where WebGPU is enabled |
| Safari 18+ / iOS 18+ | expects to work (core WebGPU only, no optional features); not exercised here |
| Firefox 141+ (Windows / macOS) | expects to work; Linux behind flag/rollout |
| Anything without WebGPU | the demo says so; the API fails with `{ ok: false, error: 'noWebGPU' }` |

The packages are **ESM-only** and browser-first (`@lightmapper/shaders` and
`@lightmapper/gbuffer` also run in Node). Workers are referenced with
`new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`,
and `@lightmapper/unwrap` loads the `xatlas-wasm` wasm asset. Vite, webpack 5
and Rollup emit both; with aggressive dependency pre-bundling, exclude the
packages from `optimizeDeps` (`optimizeDeps.exclude: ['@lightmapper/core',
'@lightmapper/unwrap']` in Vite). The public TypeScript declarations pull in
`@webgpu/types` automatically via `@lightmapper/core`'s dependency.

The bake runs on the GPU but is CPU-orchestrated around it: expect seconds on
a desktop GPU, minutes for the software rasterizer the verification box uses.
The demo's `low` preset with 1–2 bounces and denoising is the quick path.

## Documentation

Start here, in order:

1. [`docs/USAGE.md`](docs/USAGE.md) — consumer guide: bundlers, outputs, error handling, lifecycle
2. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system design, data flow, execution model
3. [`docs/DESIGN.md`](docs/DESIGN.md) — public API, data contracts, byte layouts, WGSL binding map
4. [`docs/PORTING_PLAYBOOK.md`](docs/PORTING_PLAYBOOK.md) — the kernel-by-kernel porting manual (read before porting anything), and §10 for the glTF adapter
5. [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones M0–M7
6. [`docs/DECISIONS.md`](docs/DECISIONS.md) — architecture decision records
7. [`docs/RELEASING.md`](docs/RELEASING.md) — versioning, checks and publishing
8. [`docs/RISKS.md`](docs/RISKS.md) — risk register
9. [`docs/TECH_STACK.md`](docs/TECH_STACK.md) — technology choices and rationale

API reference: `npm run docs:api` generates TypeDoc HTML into `docs/api/`
(not committed). Package-specific docs live in each package's `README.md`.

Agents and humans contributing code should read [`AGENTS.md`](AGENTS.md) first.

## Developing

Requirements: Node 20+. Rust (stable) is optional — only needed to run the
WGSL validator locally; CI always runs it.

```sh
npm install             # workspaces: packages/*, demos/*, examples/*
npm run verify          # typecheck + unit tests + demo build
npm run build:packages  # tsup builds (ESM + d.ts) for the published packages
npm run check:packages  # imports the built entries, checks workers and shaders
npm run check:packs     # tarball contents + publint + attw (types/export hygiene)
npm run check:consumer  # installs packed tarballs in a temp project, typechecks + Vite-builds
npm run check:shaders   # optional: naga WGSL validation (needs cargo)
npm run docs:api        # TypeDoc HTML in docs/api/
npm run dev -w demos/cornell   # demo dev server (source aliases, no build needed)
npm run dev -w examples/basic  # minimal consumer (needs npm run build:packages first)

npm run build:demo      # then, with a software-WebGPU machine reachable (AGENTS.md):
python3 tools/verify-demo-remote.py --stage m6 --view view.png   # the whole demo, ≈ 15 min
python3 tools/verify-demo-remote.py --stage m5 --scenes-only     # micro-scenes only, ≈ 1 min
```

CI (GitHub Actions):

- **ci.yml** — typecheck, unit tests (including the driver against a recording
  fake GPU device, the M3–M6 verification harnesses against stubs, and the
  glTF round trip), package builds and their consumer-side checks (pack
  contents, `publint`, `arethetypeswrong`, tarball-install + TypeScript +
  Vite smoke test), example build, demo build, naga WGSL validation on every
  push/PR
- **deploy-demo.yml** — builds and deploys the demo to GitHub Pages on every push to `main`
- **publish.yml** — on `v*` tags: re-runs the full verification and publishes
  the five packages to npm in dependency order with provenance (`NPM_TOKEN`)

Verification philosophy: **no extensive e2e test suites.** Correctness is
pinned by unit tests (bit-exact ports), naga shader validation, package
consumer checks, and *visual* verification via the Pages deployment — see
`docs/ROADMAP.md §Verification`.

## License

MIT — see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md) for upstream
attribution (Godot Engine, JNLM/YoctoImageDenoiser, xatlas/xatlas-wasm).
