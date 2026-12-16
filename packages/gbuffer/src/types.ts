/**
 * Material and UV2-image types shared by `@lightmapper/gbuffer` and
 * `@lightmapper/core` (core re-exports them as part of its scene types).
 *
 * Keeping these definitions in the leaf gbuffer package breaks the
 * core ↔ gbuffer package dependency cycle: gbuffer renders materials and
 * core consumes `renderMaterialOnUv2`.
 */

/** Linear-space RGB color tuple. */
export type ColorRgb = [number, number, number];

/** An rgba8 texture of a material. */
export interface MaterialTexture {
  width: number;
  height: number;
  data: Uint8Array<ArrayBuffer>;
}

/** Albedo-on-UV2 image, rgba8 (`data` = width*height*4 bytes, alpha = opacity). */
export interface AlbedoOnUv2Image {
  width: number;
  height: number;
  data: Uint8Array<ArrayBuffer>;
}

/** Emission-on-UV2 image, rgbah (`data` = width*height*4 f16 words). */
export interface EmissionOnUv2Image {
  width: number;
  height: number;
  data: Uint16Array<ArrayBuffer>;
}

/**
 * Minimal glTF-like material consumed by `@lightmapper/gbuffer` to render
 * `albedoOnUv2` / `emissionOnUv2` when those are not supplied directly.
 * Godot's equivalent input is the mesh's material RID.
 *
 * The texture products are those of Godot's bake pass
 * (`bake_render_uv2`, `MODE_RENDER_MATERIAL`): albedo = baseColor ×
 * baseColorTexture, alpha = opacity × its alpha, metallic ×=
 * metallicRoughnessTexture.b, emission = emission × emissionEnergy ×
 * emissiveTexture. Textures are looked up through the mesh's own UV
 * (`MeshInput.uv`), or in UV2 space where the mesh has none.
 */
export interface GltfLikeMaterial {
  /** Linear base color; defaults to white. */
  baseColor?: ColorRgb;
  /** Base color texture (rgba8, sRGB-decoded by the supplier); optional. Its alpha is the surface's opacity. */
  baseColorTexture?: MaterialTexture;
  /** 0–1; metallic surfaces contribute no diffuse albedo. Default 0. */
  metallic?: number;
  /** 0–1, unused by the bake (kept for glTF fidelity). Default 1. */
  roughness?: number;
  /** 0–1 opacity; < 1 marks the surface transparent to light rays. Default 1. */
  opacity?: number;
  /**
   * Alpha scissor (glTF `alphaMode: MASK` with its `alphaCutoff`): a texel
   * whose opacity × base color alpha is below it is cut out (albedo alpha
   * 0), every other texel is fully opaque (alpha 1) — what Godot's bake
   * pass writes for `TRANSPARENCY_ALPHA_SCISSOR`. Undefined: the alpha is
   * kept as it is.
   */
  alphaCutoff?: number;
  /** Linear emission color; multiplied by `emissionEnergy`. Default black. */
  emission?: ColorRgb;
  /** Emission multiplier. Default 1. */
  emissionEnergy?: number;
  /** Metallic-roughness texture (rgba8, linear; glTF `metallicRoughnessTexture`): its blue channel scales `metallic`. Optional. */
  metallicRoughnessTexture?: MaterialTexture;
  /** Emissive texture (rgba8, sRGB-decoded by the supplier; glTF `emissiveTexture`); multiplied into the emission. Optional. */
  emissiveTexture?: MaterialTexture;
}
