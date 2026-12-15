/**
 * glTF materials and images as `GltfLikeMaterial`s — the part of Godot's
 * glTF import that decides what a surface looks like to the lightmapper.
 *
 * Provenance (semantics): godot/modules/gltf/gltf_document.cpp
 * `GLTFDocument::_parse_materials`, `_parse_image` /
 * `_parse_image_save_scene` (textures), and
 * modules/gltf/extensions/gltf_light.cpp `GLTFLight::to_node`'s material
 * siblings @ 67421f36e5069e62573c44beb8dd2f8f91e065b0. License: MIT (Godot
 * Engine contributors; see NOTICE.md).
 *
 * Not a line-by-line port: Godot builds a StandardMaterial3D and lets its
 * renderer evaluate it in `bake_render_uv2`; this builds the material
 * description `@lightmapper/gbuffer` rasterizes, with the same products:
 *   albedo   = baseColorFactor × baseColorTexture (alpha: opacity),
 *   metallic = metallicFactor × metallicRoughnessTexture.b (albedo × (1 − m)),
 *   emission = emissiveFactor × emissiveStrength × emissiveTexture.
 * The defaults follow the glTF specification where Godot follows it:
 * metallicFactor defaults to 1 inside `pbrMetallicRoughness` (a material
 * without the object keeps Godot's own 0), OPAQUE ignores alpha, and the
 * importer's "Use WHITE if no factor specified" for an emissive texture.
 *
 * Color space: base color and emissive textures are sRGB (§3.9.2) and are
 * decoded to linear here with Godot's `Math::srgb_to_linear`; the
 * metallic-roughness texture is linear data and is not.
 */

import type { GltfLikeMaterial } from '@lightmapper/core';
import { decodeDataUri, type GltfDocument, type GltfMaterial, type GltfTextureInfo } from './decode.js';

/** An image as its file stores it: rgba8, still in the file's color space, no premultiplication. */
export interface DecodedImage {
  width: number;
  height: number;
  data: Uint8Array<ArrayBuffer>;
}

/** Turns image bytes (PNG, JPEG, WebP…) into a `DecodedImage`. */
export type ImageDecoder = (bytes: Uint8Array, mimeType: string | undefined) => Promise<DecodedImage>;

/**
 * The browser's decoder: `createImageBitmap` without color conversion or
 * premultiplication, read back through a 2D canvas.
 */
export function browserImageDecoder(): ImageDecoder {
  return async (bytes, mimeType) => {
    if (typeof createImageBitmap !== 'function') {
      throw new Error('glTF: this environment cannot decode images (no createImageBitmap) — pass `decodeImage`');
    }
    const bitmap = await createImageBitmap(new Blob([bytes as BlobPart], { type: mimeType }), {
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    });
    try {
      const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(bitmap.width, bitmap.height) : Object.assign(document.createElement('canvas'), { width: bitmap.width, height: bitmap.height });
      const context = canvas.getContext('2d', { willReadFrequently: true });
      if (context === null) {
        throw new Error('glTF: no 2D canvas context to read an image back');
      }
      context.drawImage(bitmap, 0, 0);
      const imageData = context.getImageData(0, 0, bitmap.width, bitmap.height);
      return { width: bitmap.width, height: bitmap.height, data: new Uint8Array(imageData.data.buffer as ArrayBuffer) };
    } finally {
      bitmap.close();
    }
  };
}

/** Godot `Math::srgb_to_linear` (core/math/math_funcs.h), on an 8-bit component, back to 8-bit. */
function srgb8ToLinear8(value: number): number {
  const c = value / 255;
  const linear = c < 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  return Math.max(0, Math.min(255, Math.round(linear * 255)));
}

/** An sRGB-encoded image as linear rgba8 — the decode an sRGB texture format performs before filtering. */
export function decodeSrgbImage(image: DecodedImage): DecodedImage {
  const data = new Uint8Array(image.data.length);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = srgb8ToLinear8(image.data[i]!);
    data[i + 1] = srgb8ToLinear8(image.data[i + 1]!);
    data[i + 2] = srgb8ToLinear8(image.data[i + 2]!);
    data[i + 3] = image.data[i + 3]!;
  }
  return { width: image.width, height: image.height, data };
}

/**
 * The document's textures, decoded once per image and color space.
 * `get` returns undefined for a texture the file does not define or this
 * loader cannot decode, and says so in `warnings`.
 */
export class TextureLookup {
  private readonly images = new Map<number, Promise<DecodedImage | undefined>>();
  private readonly decoded = new Map<string, DecodedImage | undefined>();

  constructor(
    private readonly json: GltfDocument,
    private readonly buffers: Uint8Array[],
    private readonly decodeImage: ImageDecoder,
    /** Fetches an external file the document references by URI (images beside a `.gltf`). */
    private readonly loadUri: (uri: string) => Promise<Uint8Array>,
    private readonly warnings: string[],
  ) {}

  /** A texture by index, in the given color space. */
  get(info: GltfTextureInfo | undefined, colorSpace: 'srgb' | 'linear'): Promise<DecodedImage | undefined> {
    if (info === undefined) return Promise.resolve(undefined);
    const texture = this.json.textures?.[info.index];
    if (texture === undefined) {
      this.warnings.push(`Texture ${info.index} does not exist.`);
      return Promise.resolve(undefined);
    }
    if (texture.extensions !== undefined && ('KHR_texture_basisu' in texture.extensions || 'EXT_texture_webp' in texture.extensions)) {
      this.warnings.push(`Texture ${texture.name ?? info.index} is a compressed-texture extension this loader does not decode; treated as absent.`);
      return Promise.resolve(undefined);
    }
    const wrap = this.json.samplers?.[texture.sampler ?? -1];
    if (wrap !== undefined && ((wrap.wrapS !== undefined && wrap.wrapS !== 10497) || (wrap.wrapT !== undefined && wrap.wrapT !== 10497))) {
      this.warnings.push(`Texture ${texture.name ?? info.index} uses a clamp or mirror wrap mode; it repeats here (Godot's default sampler).`);
    }
    const imageIndex = texture.source;
    if (imageIndex === undefined) return Promise.resolve(undefined);
    const key = `${imageIndex}:${colorSpace}`;
    const cached = this.decoded.get(key);
    if (cached !== undefined) return Promise.resolve(cached);
    let image = this.images.get(imageIndex);
    if (image === undefined) {
      image = this.loadImage(imageIndex).catch((error: unknown) => {
        this.warnings.push(`Image ${imageIndex} could not be decoded (${error instanceof Error ? error.message : String(error)}); treated as absent.`);
        return undefined;
      });
      this.images.set(imageIndex, image);
    }
    const result = image.then((decoded) => {
      if (decoded === undefined) return undefined;
      const out = colorSpace === 'srgb' ? decodeSrgbImage(decoded) : decoded;
      this.decoded.set(key, out);
      return out;
    });
    return result;
  }

  private async loadImage(index: number): Promise<DecodedImage | undefined> {
    const image = this.json.images?.[index];
    if (image === undefined) {
      this.warnings.push(`Image ${index} does not exist.`);
      return undefined;
    }
    let bytes: Uint8Array;
    if (image.bufferView !== undefined) {
      const view = this.json.bufferViews[image.bufferView];
      if (view === undefined) {
        this.warnings.push(`Image ${index} names bufferView ${image.bufferView}, which does not exist.`);
        return undefined;
      }
      const start = view.byteOffset ?? 0;
      bytes = this.buffers[view.buffer]!.subarray(start, start + view.byteLength);
    } else if (image.uri !== undefined) {
      bytes = decodeDataUri(image.uri) ?? (await this.loadUri(image.uri));
    } else {
      this.warnings.push(`Image ${index} has neither a bufferView nor a uri.`);
      return undefined;
    }
    if (bytes.byteLength === 0) {
      this.warnings.push(`Image ${index} is empty.`);
      return undefined;
    }
    return this.decodeImage(bytes, image.mimeType ?? mimeTypeOf(image.uri));
  }
}

/** An image's type from its URI's extension, where the file does not say (`image.mimeType` is only required for bufferViews). */
function mimeTypeOf(uri: string | undefined): string | undefined {
  const extension = /\.([a-z0-9]+)(?:[?#]|$)/i.exec(uri ?? '')?.[1]?.toLowerCase();
  switch (extension) {
    case 'png':
      return 'image/png';
    case 'jpg':
    case 'jpeg':
      return 'image/jpeg';
    case 'webp':
      return 'image/webp';
    case 'ktx2':
      return 'image/ktx2';
    case 'avif':
      return 'image/avif';
    default:
      return undefined;
  }
}

/** What a primitive needs to know about its material beyond the material itself. */
export interface ConvertedMaterial {
  /** For `@lightmapper/gbuffer`; undefined where Godot would use a default (white) material. */
  material: GltfLikeMaterial | undefined;
  /** The TEXCOORD set the base color texture is looked up through (the mesh's UV). Default 0. */
  texCoord: number;
  alphaMode: Required<GltfMaterial>['alphaMode'];
  doubleSided: boolean;
}

/**
 * Convert one glTF material (undefined: a primitive without one — Godot's
 * default white material). `textures` must have been resolved ahead: pass
 * the base color, metallic-roughness and emissive images already decoded
 * (`await` them through `TextureLookup.get`).
 */
export function convertMaterial(
  definition: GltfMaterial | undefined,
  images: { baseColor?: DecodedImage; metallicRoughness?: DecodedImage; emissive?: DecodedImage },
): ConvertedMaterial {
  const empty: ConvertedMaterial = { material: undefined, texCoord: 0, alphaMode: 'OPAQUE', doubleSided: false };
  if (definition === undefined) return empty;
  const pbr = definition.pbrMetallicRoughness;
  const material: GltfLikeMaterial = {};

  const base = pbr?.baseColorFactor;
  if (pbr !== undefined && base !== undefined) {
    material.baseColor = [base[0] ?? 1, base[1] ?? 1, base[2] ?? 1];
    material.opacity = base[3] ?? 1;
  }
  const alphaMode = definition.alphaMode ?? 'OPAQUE';
  if (alphaMode === 'OPAQUE') {
    // "OPAQUE: The alpha value is ignored" — whatever the factor says, the surface is solid.
    if (material.opacity !== undefined) material.opacity = 1;
  } else if (alphaMode === 'MASK') {
    material.alphaCutoff = definition.alphaCutoff ?? 0.5;
  }
  if (images.baseColor !== undefined) {
    material.baseColorTexture = images.baseColor;
  }
  // `set_metallic(metallicFactor)`, else 1.0 — but only inside a pbrMetallicRoughness object; without it Godot's default 0 stays.
  material.metallic = pbr === undefined ? 0 : (pbr.metallicFactor ?? 1);
  material.roughness = pbr?.roughnessFactor ?? 1;
  if (images.metallicRoughness !== undefined) {
    material.metallicRoughnessTexture = images.metallicRoughness;
  }

  const emissive = definition.emissiveFactor;
  if (images.emissive !== undefined) {
    // "glTF spec: emissiveFactor × emissiveTexture. Use WHITE if no factor specified."
    material.emission = emissive !== undefined ? [emissive[0] ?? 0, emissive[1] ?? 0, emissive[2] ?? 0] : [1, 1, 1];
    material.emissiveTexture = images.emissive;
  } else if (emissive !== undefined) {
    material.emission = [emissive[0] ?? 0, emissive[1] ?? 0, emissive[2] ?? 0];
  }
  if (material.emission !== undefined) {
    const strength = (definition.extensions?.KHR_materials_emissive_strength as { emissiveStrength?: number } | undefined)?.emissiveStrength;
    if (strength !== undefined && Number.isFinite(strength) && strength > 0) {
      material.emissionEnergy = strength;
    }
  }

  const texCoord = pbr?.baseColorTexture?.texCoord ?? 0;
  return { material, texCoord, alphaMode, doubleSided: definition.doubleSided === true };
}
