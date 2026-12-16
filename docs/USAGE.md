# Usage guide

Consumer-facing guide to the `@lightmapper/*` packages. The authoritative
API/data contract is [`DESIGN.md`](./DESIGN.md); the upstream porting notes
are in [`PORTING_PLAYBOOK.md`](./PORTING_PLAYBOOK.md).

## Install

```sh
npm install @lightmapper/core @lightmapper/io
```

`@lightmapper/io` (glTF input) needs `@lightmapper/core` for the bake scene
type; `@lightmapper/unwrap` and `xatlas-wasm` come in transitively.
`@lightmapper/gbuffer` is a dependency of core (used when a mesh carries a
`material` instead of pre-rendered `albedoOnUv2`/`emissionOnUv2` images).
Install `@lightmapper/shaders` only if you compile the WGSL yourself.

| Package | Import when you need… |
|---|---|
| `@lightmapper/core` | `Lightmapper`, `BakeScene`, scene/result types, probe evaluation, output helpers, capability checks |
| `@lightmapper/io` | `loadGltf` (GLB/`.gltf` → `BakeScene`, Godot import conventions) |
| `@lightmapper/unwrap` | `unwrapForLightmap`, `UnwrapWorker` (xatlas with Godot's presets) |
| `@lightmapper/gbuffer` | `renderMaterialOnUv2` standalone |
| `@lightmapper/shaders` | Raw WGSL kernel sources (`lmPrimary`, `resolveIncludes`, …) |

All packages are **ESM-only**, browser-first, and contain no native addons.

## Browser and bundler setup

- **WebGPU is required** (Chrome/Edge 113+, Chrome Android 121+, Safari 18+,
  Firefox 141+). Without it `Lightmapper.bake()` resolves with
  `{ ok: false, error: 'noWebGPU' }`; there is no WebGL fallback.
- **Workers**: `@lightmapper/core` and `@lightmapper/unwrap` address their
  workers as `new Worker(new URL('./worker.js', import.meta.url), { type:
  'module' })`. Vite, webpack 5 and Rollup emit those files next to the
  bundle automatically. If your bundler pre-bundles dependencies (Vite dev),
  exclude the packages from optimization when the worker URL is not
  rewritten: `optimizeDeps.exclude: ['@lightmapper/core',
  '@lightmapper/unwrap']`.
- **Wasm**: `@lightmapper/unwrap` loads `xatlas-wasm`'s `.wasm` asset; normal
  bundler asset handling works (Vite emits it under `assets/`). For a
  non-bundled setup serve `node_modules/xatlas-wasm/dist/xatlas.wasm` beside
  the module.
- **No SSR**: importing is harmless, but baking and workers need a browser
  `window`/`Worker`/`navigator.gpu`.
- **TypeScript**: `@webgpu/types` is a dependency of `@lightmapper/core` and
  is referenced by its published declarations; you do not need to add it to
  your `tsconfig.json` `types` yourself.

## Building a scene

Use `loadGltf` for glTF 2.0 files:

```ts
import { loadGltf } from '@lightmapper/io';
import { UnwrapWorker } from '@lightmapper/unwrap';

const unwrap = new UnwrapWorker(); // optional: keep xatlas off the main thread
const { scene, warnings } = await loadGltf(glbBytes, {
  staticLights: true,          // glTF lights default to dynamic (probes/bounces only) like Godot
  generateProbes: 'subdiv_8',  // or 'disabled' | 'subdiv_4' | 'subdiv_16' | 'subdiv_32'
  unwrapForLightmap: (input) => unwrap.unwrapForLightmap(input),
});
```

Or build a `BakeScene` by hand:

- **Geometry**: `scene.addMesh({ positions, normals?, indices?, uv2, uv?, material?, ... })`.
  Positions/normals/UVs are in world space. Winding is Godot's: triangles
  are **clockwise** seen from their front face; reverse counter-clockwise
  data (ADR-0014). `uv2` is required for a bake (generate it with
  `@lightmapper/unwrap` or let `loadGltf` do it).
- **Materials**: either supply `albedoOnUv2` (rgba8, alpha = opacity) and
  `emissionOnUv2` (rgbah) directly, or a `material` description that
  `@lightmapper/gbuffer` rasterizes into them. Texture lookups use the
  mesh's optional primary `uv` (repeat) or UV2 space (clamped).
- **Lights**: `addDirectionalLight`, `addOmniLight`, `addSpotLight` with
  `static: true` to bake into the lightmap; `static: false` (the default for
  glTF imports) lights probes/bounces only and can feed `bakeShadowmask`
  (first dynamic directional light).
- **Probes**: `scene.addProbe([x, y, z])` and/or
  `scene.generateProbes('subdiv_8')`. Probes integrate indirect light; even
  with generation `'disabled'` Godot still places 8 bounds-endpoint probes.
- **Environment / HDRI**: `scene.setEnvironment({ panorama, rotation })` where
  `panorama` is an `ImageBitmap` or `{ width, height, data: Float32Array }`
  equirectangular image (linear RGB or RGBA). For Radiance `.hdr` files use
  `parseRadianceHdr` from `@lightmapper/io`:
  `scene.setEnvironment({ panorama: parseRadianceHdr(bytes) })`. Core uploads
  it as `rgba16float` (or `rgba32float` with `float32-filterable`); the
  environment is sampled on path misses and by light probes, so
  environment-only lighting (no analytic lights) needs `bounces ≥ 1`. The
  showcase page's **Suzanne Studio** scene is a real studio HDRI lit example.

## Baking

```ts
import { Lightmapper } from '@lightmapper/core';

const baker = new Lightmapper({
  // device?: GPUDevice              bring your own (never destroyed by the baker)
  // powerPreference?: 'high-performance' | 'low-power'
  // maxStorageBufferBindingSize?: number  ask for a larger limit on the private device
});
await baker.prepare(); // optional: request the private device early

const result = await baker.bake(scene, {
  quality: 'medium',              // 'low' | 'medium' | 'high' | 'ultra' → 32/128/512/2048 rays
  probeQuality: 'medium',         // optional; defaults to quality
  bounces: 3,                     // 0..16; probes trace at least one bounce
  atlasMaxSize: 2048,
  supersampling: 1,
  denoise: { strength: 1, range: 8 }, // null disables JNLM; range still sizes padding
  bakeDirectionalSH: false,       // 4-slice SH lightmaps (L0, L1n1, L1n0, L1p1)
  bakeShadowmask: false,          // r8 shadowmask of the first dynamic directional light
  onProgress: (fraction, message) => true, // return false to cancel
});

if (result.ok) {
  // …consume result (see below)…
  result.destroy();
} else {
  // result.error is a typed BakeError; result.message names capability failures
}
baker.destroy();
```

- **Cancellation** is cooperative at region/chunk boundaries and resolves to
  `{ ok: false, error: 'aborted' }`; all GPU resources are freed.
- **Errors** never reject for bake failures (except invalid options, which
  throw synchronously before GPU work). Capability gates fail before any GPU
  allocation with `deviceLimitsTooLow` or `sceneExceedsDeviceLimits` plus a
  `message` naming the limit. `checkDeviceRequirements(device.limits)` and
  `describeLimitProblems(...)` expose the same checks.
- **Device lifetime**: a private device is created on first use and reused
  across bakes; a device lost in a bake is dropped and replaced next bake.
  `result.destroy()` frees that bake's GPU resources; `baker.destroy()` frees
  the private device (a supplied device is never touched). Using a destroyed
  baker throws.
- **Low-level entry points**: `bakeGBuffer`, `bakeDirectLight`,
  `bakeIndirectLight` and `bakeLightmap` run the graph up to a stage and
  return its readbacks (useful for diagnostics). `Lightmapper.bake()` wraps
  `bakeLightmap` with the result naming below.

## Consuming the result

- `result.lightmaps` — per atlas slice `{ width, height, data: Uint16Array }`,
  rgba16f words (rgbah). Decode with `f16ToF32` or upload directly as an
  `rgba16float` texture. `result.meshRects[i]` gives mesh `i`'s
  `{ slice, offset: [u, v], scale: [su, sv] }`: sample at
  `uv2 × scale + offset` in that slice. A texel is lit where alpha ≥ 0.5.
- `result.probes` — `{ positions: Float32Array, sh9: Float32Array }` or null.
  `probeIrradiance(sh9, probe, nx, ny, nz)` and `probeIrradianceOverPi(...)`
  evaluate Godot's renderer convention.
- `result.shadowmasks` — per slice `{ width, height, data: Uint8Array }` (r8,
  0 = fully shadowed, 255 = lit) or null.
- `result.warnings` — Godot `WARN_PRINT` equivalents (e.g. shadowmask
  requested without a dynamic directional light).
- **Preview/export**: `lightToPreview(image, exposure)` returns rgba8 bytes
  (tone map `1 − e^(−x·exposure)`); `lightToPngBlob` /
  `shadowmaskToPngBlob` return browser `Blob`s; `drawRgba8ToCanvas` paints
  them; `lightStats` reports lit/mean/max/NaN texels; `compareWithNative`
  compares against an 8-bit native bake export. HDR EXR export is not
  implemented yet (post-M6 candidate).
- The demo's viewer (`demos/cornell/src/viewer/`) is a reference consumer:
  one WebGPU pipeline samples the atlas over each mesh's rect, another lights
  a dynamic sphere from the probe SH. A three.js adapter is a post-M6
  candidate.

## Minimal examples

- [`examples/basic`](../examples/basic) — Vite + TypeScript, builds a scene
  in code, bakes with `Lightmapper`, previews the atlas.
- [`demos/cornell`](../demos/cornell) — the web showcase: Cornell Box,
  Sponza Atrium (procedural sun + sky) and Suzanne Studio (glTF + studio HDRI
  environment), plus the raw-stage diagnostics behind a collapsed panel.
- [`demos/cornell`](../demos/cornell) — full browser demo: glTF loading,
  quality/bounce controls, progress/cancel, result viewer.

## License & attribution

MIT. See `LICENSE` and `NOTICE.md` in each package (Godot Engine,
JNLM/YoctoImageDenoiser, xatlas/xatlas-wasm).
