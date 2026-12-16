# @lightmapper/gbuffer

Minimal `bake_render_uv2` replacement for the WebGPU port of Godot's
lightmapper: CPU-rasterizes a glTF-like material into the two UV2-space
images the bake consumes — rgba8 **albedo** (alpha = opacity) and rgbah
**emission** (linear half-float).

[`@lightmapper/core`](https://www.npmjs.com/package/@lightmapper/core) uses
it automatically when a `MeshInput` has a `material` but no pre-rendered
`albedoOnUv2` / `emissionOnUv2`. It is also usable standalone.

## Install

```sh
npm install @lightmapper/gbuffer
```

This is a leaf package with no runtime dependencies (ESM-only, browser- and
Node-compatible pure TypeScript; no GPU needed).

## Usage

```ts
import { renderMaterialOnUv2 } from '@lightmapper/gbuffer';

const images = renderMaterialOnUv2(
  { positions, uv2, uv, triangleCount }, // triangle soup in UV2 chart space, optional primary UVs for textures
  {
    baseColor: [0.8, 0.75, 0.7],
    baseColorTexture,          // optional rgba8, sampled through uv (repeat) or uv2 (clamped)
    metallic: 0.0,
    metallicRoughnessTexture,  // optional; blue channel scales metallic
    opacity: 1,
    alphaCutoff: 0.5,          // optional glTF MASK scissor
    emission: [0, 0, 0],
    emissionEnergy: 1,
    emissiveTexture,           // optional
  },
  { width: 128, height: 128 },
);
// images.albedo   = { width, height, data: Uint8Array }   — rgba8, alpha = opacity
// images.emission = { width, height, data: Uint16Array }  — rgbah (binary16 words)
```

The products follow Godot's `MODE_RENDER_MATERIAL` pass:

- `albedo = baseColor × baseColorTexture × (1 − metallic)`, alpha = opacity ×
  baseColorTexture alpha (with `alphaCutoff`, the 0/1 scissor).
- `metallic = metallic × metallicRoughnessTexture.b`.
- `emission = emission × emissionEnergy × emissiveTexture`.

Textures are sampled with nearest texel lookup through the mesh's own UV
(`uv`, repeat wrapping) when present, otherwise in UV2 space (clamped), the
way Godot rasterizes UV-beside-UV2. Coverage is pixel-center rasterization;
later triangles win overlaps.

## Public API

`renderMaterialOnUv2`, `Uv2Mesh`, `MaterialImages`, `MaterialTexture`, plus
the material types `GltfLikeMaterial`, `AlbedoOnUv2Image`,
`EmissionOnUv2Image`, `ColorRgb` (also re-exported by `@lightmapper/core`).
The types live here so `core → gbuffer` is a clean dependency direction
(ADR-0025).

## License

MIT — see `LICENSE` and `NOTICE.md` (Godot Engine).
