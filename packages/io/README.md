# @lightmapper/io

glTF 2.0 and HDRI input for [`@lightmapper/core`](https://www.npmjs.com/package/@lightmapper/core):
a GLB or `.gltf` document becomes a `BakeScene` with Godot's import
conventions, and a Radiance `.hdr` equirect panorama decodes to the linear
float data `BakeScene.setEnvironment` takes.

## Install

```sh
npm install @lightmapper/io @lightmapper/core
```

`@lightmapper/io` depends on `@lightmapper/core` and
`@lightmapper/unwrap` (`xatlas-wasm` for generated lightmap UVs).

## Quick start

```ts
import { loadGltf } from '@lightmapper/io';

const { scene, warnings, extensionsUsed } = await loadGltf(glbBytes, {
  texelSize: 0.02,          // world units per texel for generated UVs (Godot's meshes/lightmap_texel_size, 0.2)
  lightmapUv: 'auto',       // 'auto' | 'generate' | 'never'
  staticLights: true,       // Godot's importer leaves lights dynamic; bakes normally want them static
  generateProbes: 'subdiv_8',
  loadUri: async (uri) => fetch(new URL(uri, base).href).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
  decodeImage: undefined,   // defaults to createImageBitmap in the browser
  unwrapForLightmap: undefined, // e.g. new UnwrapWorker().unwrapForLightmap
});
```

For large scenes in a browser, host the unwrap in a worker:

```ts
import { UnwrapWorker } from '@lightmapper/unwrap';
const unwrap = new UnwrapWorker();
const { scene } = await loadGltf(bytes, { unwrapForLightmap: (input) => unwrap.unwrapForLightmap(input) });
// unwrap.dispose() when done
```

## HDRI environments

```ts
import { parseRadianceHdr } from '@lightmapper/io';

const bytes = new Uint8Array(await (await fetch('/studio.hdr')).arrayBuffer());
const panorama = parseRadianceHdr(bytes);      // { width, height, data: Float32Array /* linear RGB */ }
scene.setEnvironment({ panorama });
```

`parseRadianceHdr` reads Radiance RGBE `.hdr` files (flat, old-RLE and
new-RLE scanlines), returning linear RGB floats with the top row at +Y — the
mapping `BakeScene.setEnvironment` expects. Core uploads the panorama as
`rgba16float` (or `rgba32float` with `float32-filterable`, ADR-0006) and uses
it for bounces and light probes; environment-only lighting needs at least one
bounce. Browser `<img>`/`createImageBitmap` cannot decode HDR, so the parser
supplies the float form.

## What it honours

- **Geometry**: triangle primitives (mode 4, indexed or not), node
  transforms (`matrix` or TRS), `KHR_node_visibility`, one `MeshInput` per
  primitive. glTF's counter-clockwise front faces are swapped to this repo's
  clockwise convention (ADR-0014) — the same swap Godot's importer does.
- **Lightmap UVs**: `TEXCOORD_1` when the primitive has it; otherwise
  `@lightmapper/unwrap`'s xatlas path (`ImporterMesh::lightmap_unwrap_cached`:
  the node's scale for the chart density, degenerate triangles dropped, the
  soup rebuilt from the original vertices), and the unwrap atlas size becomes
  the mesh's lightmap size hint. `mesh.extras.lightmap_size_hint: [w, h]` is
  honoured where the file's UVs are kept (a PORT addition — Godot ignores
  extras).
- **Materials**: `pbrMetallicRoughness` factors and base color / metallic-
  roughness textures, `emissiveFactor` and emissive textures,
  `KHR_materials_emissive_strength`, `alphaMode` (OPAQUE ignores alpha, MASK
  sets the cutoff, BLEND keeps it), `doubleSided`. sRGB colour and emissive
  images are decoded to linear. Textures are sampled through the material's
  primary UV set, interpolated across the lightmap chart by the gbuffer.
- **Lights**: `KHR_lights_punctual` directional/point/spot, converted like
  `GLTFLight::to_node` (range clamped to 0…4096, attenuation 2, spot cones →
  `spot_attenuation`, direction = the node's −Z).
- **Validation**: GLB chunk lengths, buffer and bufferView ranges, accessor
  component types (including normalized, interleaved and sparse), index
  ranges — with messages instead of silent zeros.

## What it does not

Compressed textures (KTX2, WebP), skinning (meshes bake in their bind pose),
morph targets (the base shape bakes), `KHR_texture_transform`, and
extensions beyond the three above are not interpreted; the loader warns
where that changes a result. Non-triangle primitives are skipped with a
warning. External files need a `loadUri` that can fetch them.
`createImageBitmap` (or a custom `decodeImage`) is needed for embedded or
external textures.

## Public API

`loadGltf`, `GltfImportOptions`, `GltfImport`, `GltfError`,
`browserImageDecoder`, `ImageDecoder`, `DecodedImage`, `parseRadianceHdr`,
`RadianceHdrImage` (ADR-0025).
The low-level document decoder and material/transform helpers are internal.

Upstream references and decisions:
[`docs/PORTING_PLAYBOOK.md` §10](https://github.com/mode777/lightmapper-web/blob/main/docs/PORTING_PLAYBOOK.md)
and ADR-0022 in
[`docs/DECISIONS.md`](https://github.com/mode777/lightmapper-web/blob/main/docs/DECISIONS.md).

## License

MIT — see `LICENSE` and `NOTICE.md` (Godot Engine, xatlas).
