# @lightmapper/core

Browser-native lightmap baking on WebGPU — a faithful TypeScript/WGSL port
of Godot 4's GPU lightmapper (`modules/lightmapper_rd`). Feed it a `BakeScene`
(meshes, lights, probes, environment) and get HDR lightmap atlases, shadow
masks, mesh atlas rects and spherical-harmonic light probes back.

WGSL kernels live in [`@lightmapper/shaders`](https://www.npmjs.com/package/@lightmapper/shaders)
and are bundled into this package; material rendering is delegated to
[`@lightmapper/gbuffer`](https://www.npmjs.com/package/@lightmapper/gbuffer).

## Install

```sh
npm install @lightmapper/core
```

WebGPU is required (no WebGL fallback). The package is ESM-only and
browser-first; it creates a module worker for the acceleration-structure
build, so use a bundler that supports
`new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`
(Vite, webpack 5, Rollup — see the [consumer notes](#bundlers--environment)).

## Quick start

```ts
import { Lightmapper, BakeScene } from '@lightmapper/core';

const scene = new BakeScene();
scene.addMesh({
  positions,                       // Float32Array, world space, clockwise-front (Godot winding)
  normals,
  uv2,                             // lightmap UVs (or use @lightmapper/io / @lightmapper/unwrap)
  material: { baseColor: [0.8, 0.75, 0.7] },
});
scene.addOmniLight({ position: [0, 2.6, 0], range: 9, energy: 3, size: 0.35 });
scene.generateProbes('subdiv_8');

const baker = new Lightmapper();   // or { device } / { maxStorageBufferBindingSize }
const result = await baker.bake(scene, {
  quality: 'medium',
  bounces: 3,
  denoise: { strength: 1, range: 8 },   // null disables the JNLM denoiser
  atlasMaxSize: 2048,
  onProgress: (fraction, message) => true, // return false to cancel
});

if (result.ok) {
  result.lightmaps;   // { width, height, data: Uint16Array }[] — rgba16f per atlas slice
  result.meshRects;   // per addMesh: atlas uv = uv2 × scale + offset
  result.probes;      // { positions, sh9 } | null — evaluate with probeIrradiance()
  result.shadowmasks; // r8 per slice | null
  result.warnings;    // Godot's WARN_PRINTs
  result.destroy();   // free this bake's GPU resources; the device stays
} else {
  result.error;       // typed BakeError ('noWebGPU', 'aborted', 'deviceLimitsTooLow', …)
  result.message;     // present for capability-gate failures, naming the limit
}

baker.destroy();      // free the private device (a caller-supplied device is never touched)
```

With glTF input, use [`@lightmapper/io`](https://www.npmjs.com/package/@lightmapper/io):

```ts
import { loadGltf } from '@lightmapper/io';
const { scene, warnings } = await loadGltf(glbBytes, { staticLights: true, generateProbes: 'subdiv_8' });
```

## Outputs

- **Lightmaps**: one `Uint16Array` rgba16f atlas per slice (`lightmaps`), alpha
  ≥ 0.5 where lit. Sample atlas UV as `uv2 × meshRects[i].scale + meshRects[i].offset`
  in the slice `meshRects[i].slice`.
- **Probes**: `{ positions, sh9 }` (9 SH coefficients × RGB per probe);
  evaluate with `probeIrradiance` / `probeIrradianceOverPi`.
- **Shadowmasks** (optional): r8 per slice, 0 = fully shadowed, 255 = lit.
- **Preview/export helpers**: `lightToPreview`, `lightToPngBlob`,
  `toneMapRgb`, `drawRgba8ToCanvas`, `shadowmaskToPreview`,
  `shadowmaskToPngBlob`, `lightStats`, `compareWithNative`.
- **Diagnostic entry points**: `bakeGBuffer`, `bakeDirectLight`,
  `bakeIndirectLight` and `bakeLightmap` run the graph up to a milestone's
  stage; `Lightmapper.bake()` fronts `bakeLightmap`.

## Errors and lifecycle

- `bake()` never rejects for bake failures; it resolves with
  `{ ok: false, error, message? }` (`BakeFailure`). Invalid options throw
  synchronously before any GPU work.
- Capability gates fail fast before any GPU allocation:
  `deviceLimitsTooLow` (a required device limit is below WebGPU's core
  default; `checkDeviceRequirements` exposes the same check) and
  `sceneExceedsDeviceLimits` (atlas layers or buffer sizes exceed the device).
- Cancellation via `onProgress` returning `false` resolves to
  `{ ok: false, error: 'aborted' }` and frees all of the bake's resources.
- `Lightmapper` creates its private `GPUDevice` on first use, reuses it
  across bakes, and never destroys a caller-supplied `device`. Call
  `result.destroy()` after each bake and `baker.destroy()` when done.

## Bundlers & environment

- **WebGPU required**; Chrome/Edge 113+, Chrome Android 121+, Safari 18+,
  Firefox 141+ (see the repository README for the full matrix).
- **ESM-only** (`"type": "module"`, no CJS build).
- **Worker**: the acceleration-structure build is hosted in a module worker
  (`dist/worker.js`, referenced via `new URL('./worker.js', import.meta.url)`).
  Vite, webpack 5 and Rollup emit it; with aggressive pre-bundlers, exclude
  `@lightmapper/core` from dependency optimization if the worker URL is
  rewritten (`optimizeDeps.exclude: ['@lightmapper/core']` in Vite).
- **Types**: WebGPU globals come from `@webgpu/types`, a dependency of this
  package; the public `.d.ts` references it automatically. No extra
  `tsconfig` `types` entry is required.
- **Not SSR-safe**: importing is fine, but `Lightmapper` needs browser
  WebGPU (`navigator.gpu`).

## Public API

The root entry point is curated (ADR-0025): the `Lightmapper` class, the
`bake*` entry points and their option/result types, `BakeScene` and scene
input types, probe evaluation, output/preview helpers, capability checks and
the CPU data-plane helpers `blitMeshesIntoAtlas` /
`createAccelerationStructures`. Driver internals are not exported.

Full API reference and contracts:
[`docs/DESIGN.md`](https://github.com/mode777/lightmapper-web/blob/main/docs/DESIGN.md),
[`docs/USAGE.md`](https://github.com/mode777/lightmapper-web/blob/main/docs/USAGE.md),
and the [minimal example](https://github.com/mode777/lightmapper-web/tree/main/examples/basic).

## License

MIT — see `LICENSE` and `NOTICE.md` (Godot Engine, JNLM, xatlas).
