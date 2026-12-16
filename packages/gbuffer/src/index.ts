/**
 * @lightmapper/gbuffer — the minimal `bake_render_uv2` replacement.
 *
 * Provenance (semantics): godot/scene/3d/lightmap_gi.cpp
 * (`RS::bake_render_uv2` consumption + the albedo × (1−metallic) multiply)
 * and the BAKE_CHANNEL_ALBEDO_ALPHA / BAKE_CHANNEL_EMISSION outputs @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * PORT: Godot rasterizes the mesh's *primary* UVs onto its UV2 layout on
 * the GPU with the scene's material shaders. This minimal M2 replacement
 * CPU-rasterizes the material description directly into UV2 space:
 *   albedo   = baseColor × baseColorTexture(uv2) × (1 − metallic), alpha = opacity
 *   emission = emission × emissionEnergy (rgbah)
 * Godot's albedo_on_uv2 alpha carries opacity; emission is RGBAH linear.
 * Coverage rule: a texel is written when its center falls inside a
 * triangle (GPU pixel-center rasterization); later triangles win overlaps.
 *
 * Textures (M6): Godot rasterizes each surface with its material shader,
 * so the material's textures are looked up through the mesh's own UV
 * (`base_uv` in scene_forward_clustered.glsl), interpolated across the
 * lightmap chart:  albedo ×= baseColorTexture, alpha ×= its alpha,
 * metallic ×= metallicRoughnessTexture.b, emission ×= emissiveTexture —
 * the same products `MODE_RENDER_MATERIAL` writes to its albedo / ORM /
 * emission buffers — including its alpha scissor: under
 * `ALPHA_SCISSOR_USED` the pass writes alpha 0 below the threshold and
 * 1 above it, never anything in between (`alphaCutoff`). Pass the mesh's UV as `Uv2Mesh.uv`; without it a
 * texture is looked up in UV2 space, as before (textures authored in the
 * chart's own space).
 */

import { f32ToF16 } from './float16.js';
import type {
  AlbedoOnUv2Image,
  ColorRgb,
  EmissionOnUv2Image,
  GltfLikeMaterial,
  MaterialTexture,
} from './types.js';

export type {
  AlbedoOnUv2Image,
  ColorRgb,
  EmissionOnUv2Image,
  GltfLikeMaterial,
  MaterialTexture,
} from './types.js';

/** Triangle-soup mesh in UV2 chart space (0–1). */
export interface Uv2Mesh {
  /** xyz per corner (length = triangleCount * 9). */
  positions: Float32Array;
  /** xy per corner in 0–1 chart space (length = triangleCount * 6). */
  uv2: Float32Array;
  /**
   * xy per corner: the material's texture coordinates (glTF TEXCOORD_0…),
   * any range — `material` textures are sampled through them, repeat
   * wrapping (Godot's default sampler state). Omitted: textures are looked
   * up in UV2 space, clamped.
   */
  uv?: Float32Array;
  triangleCount: number;
}

/** Default material (Godot surfaces without a material bake as white). */
const DEFAULT_MATERIAL: Readonly<Required<Pick<GltfLikeMaterial, 'baseColor' | 'metallic' | 'roughness' | 'opacity' | 'emission' | 'emissionEnergy'>>> = {
  baseColor: [1, 1, 1],
  metallic: 0,
  roughness: 1,
  opacity: 1,
  emission: [0, 0, 0],
  emissionEnergy: 1,
};

export interface MaterialImages {
  albedo: AlbedoOnUv2Image;
  emission: EmissionOnUv2Image;
}

/** Linear color quantized to rgba8 (Godot writes RGBA8 albedo). */
function toRgba8(r: number, g: number, b: number, a: number): [number, number, number, number] {
  return [
    Math.max(0, Math.min(255, Math.round(r * 255))),
    Math.max(0, Math.min(255, Math.round(g * 255))),
    Math.max(0, Math.min(255, Math.round(b * 255))),
    Math.max(0, Math.min(255, Math.round(a * 255))),
  ];
}

/**
 * The texture coordinate of a covered texel, interpolated across the
 * chart: the mesh's own UV when the mesh has one, else the chart UV (the
 * position the texel-center barycentrics were computed from).
 */
function textureCoordinate(
  mesh: Uv2Mesh,
  triangle: number,
  u0: number, v0: number, u1: number, v1: number, u2: number, v2: number,
  b0: number, b1: number, b2: number,
): [number, number] {
  const uv = mesh.uv;
  if (uv === undefined) {
    // Clamp into the chart: a texture authored in chart space ends at its edge.
    return [
      Math.min(0.999999, Math.max(0, b0 * u0 + b1 * u1 + b2 * u2)),
      Math.min(0.999999, Math.max(0, b0 * v0 + b1 * v1 + b2 * v2)),
    ];
  }
  const t = triangle * 6;
  // Repeat wrapping (glTF's and Godot's default): u − floor(u). A
  // non-finite coordinate reads texel 0 rather than nothing.
  const tu = b0 * uv[t]! + b1 * uv[t + 2]! + b2 * uv[t + 4]!;
  const tv = b0 * uv[t + 1]! + b1 * uv[t + 3]! + b2 * uv[t + 5]!;
  return [
    Number.isFinite(tu) ? tu - Math.floor(tu) : 0,
    Number.isFinite(tv) ? tv - Math.floor(tv) : 0,
  ];
}

/** The nearest texel of an rgba8 texture at a texture coordinate in 0–1 (no allocation; returns an index into `data`). */
function nearestTexel(tex: MaterialTexture, u: number, v: number): number {
  const x = Math.min(tex.width - 1, Math.floor(u * tex.width));
  const y = Math.min(tex.height - 1, Math.floor(v * tex.height));
  return (y * tex.width + x) * 4;
}

/**
 * Render one mesh's albedo/emission-on-UV2 images at the given lightmap
 * size (the `bake_render_uv2` replacement — see header).
 */
export function renderMaterialOnUv2(
  mesh: Uv2Mesh,
  material: GltfLikeMaterial | undefined,
  size: { width: number; height: number },
): MaterialImages {
  const m = { ...DEFAULT_MATERIAL, ...material };
  const { width, height } = size;
  const albedo = new Uint8Array(width * height * 4);
  const emission = new Uint16Array(width * height * 4);

  const color: [number, number, number] = m.baseColor;
  const emissive: [number, number, number] = m.emission;
  const energy = m.emissionEnergy;
  const tex = m.baseColorTexture;
  const texData = tex?.data;
  const mr = m.metallicRoughnessTexture;
  const mrData = mr?.data;
  const em = m.emissiveTexture;
  const emData = em?.data;

  for (let t = 0; t < mesh.triangleCount; t++) {
    const u0 = mesh.uv2[t * 6 + 0]!;
    const v0 = mesh.uv2[t * 6 + 1]!;
    const u1 = mesh.uv2[t * 6 + 2]!;
    const v1 = mesh.uv2[t * 6 + 3]!;
    const u2 = mesh.uv2[t * 6 + 4]!;
    const v2 = mesh.uv2[t * 6 + 5]!;

    // Triangle bbox in texel space (UV maps linearly onto the image).
    const minX = Math.max(0, Math.floor(Math.min(u0, Math.min(u1, u2)) * width));
    const maxX = Math.min(width - 1, Math.ceil(Math.max(u0, Math.max(u1, u2)) * width));
    const minY = Math.max(0, Math.floor(Math.min(v0, Math.min(v1, v2)) * height));
    const maxY = Math.min(height - 1, Math.ceil(Math.max(v0, Math.max(v1, v2)) * height));

    const e01 = u1 - u0;
    const e12 = u2 - u1;
    const e20 = u0 - u2;
    const f01 = v1 - v0;
    const f12 = v2 - v1;
    const f20 = v0 - v2;
    const area = e01 * f12 - e12 * f01; // 2×signed area (winding-dependent)

    for (let y = minY; y <= maxY; y++) {
      // Texel-center sampling: Godot rasterizes with pixel centers at
      // (n + 0.5); UV space maps [0,1] onto [0,width], so center = (n+0.5)/w.
      const py = (y + 0.5) / height;
      for (let x = minX; x <= maxX; x++) {
        const px = (x + 0.5) / width;
        // Barycentric coverage via edge functions.
        const w0 = e12 * (py - v1) - f12 * (px - u1);
        const w1 = e20 * (py - v2) - f20 * (px - u2);
        const w2 = e01 * (py - v0) - f01 * (px - u0);
        const inside =
          area > 0
            ? w0 >= 0 && w1 >= 0 && w2 >= 0
            : w0 <= 0 && w1 <= 0 && w2 <= 0;
        if (!inside) {
          continue;
        }
        // Barycentric weights of the texel center in the chart triangle.
        const b0 = area !== 0 ? w0 / area : 0;
        const b1 = area !== 0 ? w1 / area : 0;
        const b2 = area !== 0 ? w2 / area : 0;

        const idx = (y * width + x) * 4;
        // albedo × (1 − metallic); metallic × its texture's blue channel.
        let metallic = m.metallic;
        if (mrData !== undefined) {
          const [tu, tv] = textureCoordinate(mesh, t, u0, v0, u1, v1, u2, v2, b0, b1, b2);
          metallic *= mrData[nearestTexel(mr!, tu, tv) + 2]! / 255;
        }
        const diffuse = 1 - metallic;
        const kr = color[0] * diffuse;
        const kg = color[1] * diffuse;
        const kb = color[2] * diffuse;
        // The material's albedo: base color × base color texture, with its alpha.
        let ar = kr;
        let ag = kg;
        let ab = kb;
        let a = m.opacity;
        if (m.alphaCutoff !== undefined) {
          // "if (alpha < alpha_scissor_threshold) alpha = 0.0; else alpha = 1.0" (MODE_RENDER_MATERIAL).
          a = m.opacity < m.alphaCutoff ? 0 : 1;
        }
        if (texData !== undefined) {
          const [tu, tv] = textureCoordinate(mesh, t, u0, v0, u1, v1, u2, v2, b0, b1, b2);
          const ti = nearestTexel(tex!, tu, tv);
          ar = (texData[ti]! / 255) * kr;
          ag = (texData[ti + 1]! / 255) * kg;
          ab = (texData[ti + 2]! / 255) * kb;
          a = (texData[ti + 3]! / 255) * m.opacity;
          if (m.alphaCutoff !== undefined) {
            a = a < m.alphaCutoff ? 0 : 1;
          }
        }
        const rgba = toRgba8(ar, ag, ab, a);
        albedo[idx] = rgba[0];
        albedo[idx + 1] = rgba[1];
        albedo[idx + 2] = rgba[2];
        albedo[idx + 3] = rgba[3];
        // emission × energy × emissive texture.
        let er = emissive[0];
        let eg = emissive[1];
        let eb = emissive[2];
        if (emData !== undefined) {
          const [tu, tv] = textureCoordinate(mesh, t, u0, v0, u1, v1, u2, v2, b0, b1, b2);
          const ei = nearestTexel(em!, tu, tv);
          er *= emData[ei]! / 255;
          eg *= emData[ei + 1]! / 255;
          eb *= emData[ei + 2]! / 255;
        }
        emission[idx] = f32ToF16(er * energy);
        emission[idx + 1] = f32ToF16(eg * energy);
        emission[idx + 2] = f32ToF16(eb * energy);
        emission[idx + 3] = 0;
      }
    }
  }

  return {
    albedo: { width, height, data: albedo },
    emission: { width, height, data: emission },
  };
}
