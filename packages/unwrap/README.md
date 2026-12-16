# @lightmapper/unwrap

Lightmap UV unwrapping for the WebGPU port of Godot's lightmapper — a port
of Godot's `xatlas_unwrap` module glue with Godot's chart/pack presets,
backed by [`xatlas-wasm`](https://www.npmjs.com/package/xatlas-wasm)
(upstream xatlas compiled to WebAssembly).

## Install

```sh
npm install @lightmapper/unwrap
```

## Usage

Two entry points match the two upstream paths:

```ts
import { unwrapForLightmap, unwrapMesh, unwrapSoup, UnwrapWorker } from '@lightmapper/unwrap';

// Godot's scene importer path (ImporterMesh::lightmap_unwrap_cached):
// keeps the node's scale for chart density, drops degenerate triangles,
// rebuilds the soup from the original vertices, returns the atlas size hint.
const unwrapped = await unwrapForLightmap({
  positions, normals, indices,       // local mesh space
  texelSize: 0.02,                   // world units per lightmap texel
  basis: nodeBasisColumnMajor,       // optional: only column lengths (scale) are used
});
// unwrapped = { positions, normals, uv2, sourceVertex, triangleCount, sizeHint, droppedTriangles }

// The bare xatlas callback (meshes already in world space; no scale/filter):
const result = await unwrapMesh({ positions, normals, indices, texelSize });
// result = { uv, vertexMap, indices, vertexCount, indexCount, sizeHint }
```

Godot's presets are exported as `GODOT_CHART_OPTIONS` and `godotPackOptions(texelSize)`
(`fixWinding: true`, `padding: 1`, `maxChartSize: 4094`, `blockAlign: true`,
`texelsPerUnit = 1 / texelSize`). UVs are normalized by the atlas dimensions
in binary32, and `vertexMap` is the upstream `xref` back-mapping.

### Off the main thread

```ts
const worker = new UnwrapWorker();
const unwrapped = await worker.unwrapForLightmap(input); // or worker.unwrapMesh(input)
worker.dispose();
```

`UnwrapWorker` loads `dist/worker.js` via
`new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`,
and the worker loads the `xatlas-wasm` WebAssembly module. Vite, webpack 5
and Rollup handle both patterns; with aggressive dependency pre-bundling you
may need `optimizeDeps.exclude: ['@lightmapper/unwrap']`. The in-process
functions (`unwrapForLightmap`, `unwrapMesh`, `unwrapSoup`) work anywhere
`xatlas-wasm` can load its wasm (including Node), and are what
[`@lightmapper/io`](https://www.npmjs.com/package/@lightmapper/io) calls by
default when generating missing lightmap UVs.

## Public API

`unwrapForLightmap`, `unwrapMesh`, `unwrapSoup`, `UnwrapWorker`,
`GODOT_CHART_OPTIONS`, `godotPackOptions`, and the input/result types
(`UnwrapInput`, `UnwrapResult`, `LightmapUnwrapInput`, `LightmapUnwrapped`,
`UnwrappedSoup`).

## License

MIT — see `LICENSE` and `NOTICE.md` (Godot Engine, xatlas / xatlas-wasm).
