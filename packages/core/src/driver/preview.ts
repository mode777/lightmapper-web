/**
 * Preview helpers — visualize G-buffer and light-atlas readbacks as rgba8
 * images / PNG data URLs for the demo and for eyeballing against native
 * `DEBUG_TEXTURES` dumps (PORTING_PLAYBOOK §7).
 *
 * Not a port: presentation-only.
 */

import { f16ToF32 } from '../math/float16.js';
import type { Aabb } from '../math/aabb.js';
import type { ReadbackImage16F, ReadbackImage32F, ReadbackImage8, ReadbackImageR8 } from './readback.js';

export type Rgba8Image = ReadbackImage8;

/** Encode an rgba8 image as a PNG data URL (browser only). */
export function rgba8ToPngDataUrl(image: Rgba8Image): string {
  if (typeof document === 'undefined') {
    throw new Error('rgba8ToPngDataUrl requires a browser DOM (canvas)');
  }
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('rgba8ToPngDataUrl: 2D canvas context unavailable');
  }
  const imageData = ctx.createImageData(image.width, image.height);
  imageData.data.set(image.data);
  ctx.putImageData(imageData, 0, 0);
  return canvas.toDataURL('image/png');
}

/** Position atlas → normalized-by-bounds rgb (alpha = coverage). */
export function positionToPreview(image: ReadbackImage32F, bounds: Aabb): Rgba8Image {
  const out = new Uint8Array(image.width * image.height * 4);
  const sx = 255 / Math.max(bounds.size[0], 1e-12);
  const sy = 255 / Math.max(bounds.size[1], 1e-12);
  const sz = 255 / Math.max(bounds.size[2], 1e-12);
  for (let i = 0; i < image.width * image.height; i++) {
    const a = image.data[i * 4 + 3];
    out[i * 4 + 0] = a < 0.5 ? 0 : Math.max(0, Math.min(255, (image.data[i * 4 + 0] - bounds.position[0]) * sx));
    out[i * 4 + 1] = a < 0.5 ? 0 : Math.max(0, Math.min(255, (image.data[i * 4 + 1] - bounds.position[1]) * sy));
    out[i * 4 + 2] = a < 0.5 ? 0 : Math.max(0, Math.min(255, (image.data[i * 4 + 2] - bounds.position[2]) * sz));
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/** Normal atlas (rgbah words) → 0.5·n+0.5 octahedral-ish rgb view. */
export function normalToPreview(image: ReadbackImage16F): Rgba8Image {
  const out = new Uint8Array(image.width * image.height * 4);
  for (let i = 0; i < image.width * image.height; i++) {
    const nx = f16ToF32(image.data[i * 4 + 0]);
    const ny = f16ToF32(image.data[i * 4 + 1]);
    const nz = f16ToF32(image.data[i * 4 + 2]);
    out[i * 4 + 0] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
    out[i * 4 + 1] = Math.max(0, Math.min(255, Math.round((ny * 0.5 + 0.5) * 255)));
    out[i * 4 + 2] = Math.max(0, Math.min(255, Math.round((nz * 0.5 + 0.5) * 255)));
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/** Unocclude mask (r = 0/1 after the kernel) → red-tinted view. */
export function unoccludeToPreview(image: ReadbackImage32F): Rgba8Image {
  const out = new Uint8Array(image.width * image.height * 4);
  for (let i = 0; i < image.width * image.height; i++) {
    out[i * 4 + 0] = image.data[i * 4 + 0] > 0.5 ? 255 : 32;
    out[i * 4 + 1] = image.data[i * 4 + 0] > 0.5 ? 64 : 32;
    out[i * 4 + 2] = image.data[i * 4 + 0] > 0.5 ? 64 : 32;
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/**
 * The preview tone map: `1 − e^(−exposure·x)` per channel, 0–255 (an exposure
 * control, not a color pipeline — the real tonemapper is the consuming
 * renderer's job). NaN shows up magenta so a broken value is impossible to
 * overlook; negatives clamp to black.
 */
export function toneMapRgb(rgb: readonly [number, number, number], exposure = 1): [number, number, number] {
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const x = rgb[c] * exposure;
    // NaN → magenta (Inf is white, like an over-exposed highlight).
    const bad = Number.isNaN(x);
    const y = bad ? 0 : 1 - Math.exp(-x);
    out[c] = bad ? (c === 1 ? 0 : 255) : Math.max(0, Math.min(255, Math.round(y * 255)));
  }
  return out;
}

/**
 * HDR light atlas (rgbah words) → tone-mapped rgba8:
 * `1 − e^(−exposure·x)` per channel (`toneMapRgb`). Empty texels (alpha
 * < 0.5) stay dark; NaN/Inf values show up magenta / white so a broken
 * kernel is impossible to overlook.
 */
export function lightToPreview(image: ReadbackImage16F, exposure = 1): Rgba8Image {
  const out = new Uint8Array(image.width * image.height * 4);
  for (let i = 0; i < image.width * image.height; i++) {
    const lit = f16ToF32(image.data[i * 4 + 3]) >= 0.5;
    if (lit) {
      const rgb = toneMapRgb(
        [f16ToF32(image.data[i * 4 + 0]), f16ToF32(image.data[i * 4 + 1]), f16ToF32(image.data[i * 4 + 2])],
        exposure,
      );
      out[i * 4 + 0] = rgb[0];
      out[i * 4 + 1] = rgb[1];
      out[i * 4 + 2] = rgb[2];
    } else {
      out[i * 4] = 24;
      out[i * 4 + 1] = 24;
      out[i * 4 + 2] = 24;
    }
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/**
 * A linear 0–1 rgba8 image — an 8-bit lightmap export — through the same
 * tone map as the HDR views, so a native export and our clipped lightmap
 * are shown alike.
 */
export function lightExportToPreview(image: Rgba8Image, exposure = 1): Rgba8Image {
  const texels = image.width * image.height;
  const out = new Uint8Array(texels * 4);
  for (let i = 0; i < texels; i++) {
    if (image.data[i * 4 + 3]! === 0) {
      out[i * 4] = 24;
      out[i * 4 + 1] = 24;
      out[i * 4 + 2] = 24;
    } else {
      const rgb = toneMapRgb(
        [image.data[i * 4]! / 255, image.data[i * 4 + 1]! / 255, image.data[i * 4 + 2]! / 255],
        exposure,
      );
      out[i * 4] = rgb[0];
      out[i * 4 + 1] = rgb[1];
      out[i * 4 + 2] = rgb[2];
    }
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/**
 * The indirect contribution of a bake, `total − direct`, as a tone-mapped
 * rgba8 view — the two lightmaps `bakeIndirectLight` returns. A texel is
 * "lit" where the total is (the direct atlas has the same coverage).
 * Values below zero cannot occur beyond f16 rounding of the sum and clamp
 * to black.
 */
export function indirectLightToPreview(total: ReadbackImage16F, direct: ReadbackImage16F, exposure = 1): Rgba8Image {
  if (total.width !== direct.width || total.height !== direct.height || total.data.length !== direct.data.length) {
    throw new RangeError('indirectLightToPreview: the two lightmaps differ in size');
  }
  const out = new Uint8Array(total.width * total.height * 4);
  for (let i = 0; i < total.width * total.height; i++) {
    if (f16ToF32(total.data[i * 4 + 3]) >= 0.5) {
      const rgb = toneMapRgb(
        [
          f16ToF32(total.data[i * 4 + 0]) - f16ToF32(direct.data[i * 4 + 0]),
          f16ToF32(total.data[i * 4 + 1]) - f16ToF32(direct.data[i * 4 + 1]),
          f16ToF32(total.data[i * 4 + 2]) - f16ToF32(direct.data[i * 4 + 2]),
        ],
        exposure,
      );
      out[i * 4 + 0] = rgb[0];
      out[i * 4 + 1] = rgb[1];
      out[i * 4 + 2] = rgb[2];
    } else {
      out[i * 4] = 24;
      out[i * 4 + 1] = 24;
      out[i * 4 + 2] = 24;
    }
    out[i * 4 + 3] = 255;
  }
  return { width: total.width, height: total.height, data: out };
}

/** Summary of an HDR light atlas for captions: lit fraction, mean / max luminance-ish, NaN texels. */
export function lightStats(image: ReadbackImage16F): { lit: number; mean: number; max: number; nan: number } {
  const texels = image.width * image.height;
  let lit = 0;
  let sum = 0;
  let max = 0;
  let nan = 0;
  for (let i = 0; i < texels; i++) {
    if (f16ToF32(image.data[i * 4 + 3]) < 0.5) continue;
    lit++;
    let texelMax = 0;
    for (let c = 0; c < 3; c++) {
      const x = f16ToF32(image.data[i * 4 + c]);
      if (Number.isNaN(x)) {
        nan++;
        break;
      }
      texelMax = Math.max(texelMax, x);
    }
    sum += texelMax;
    max = Math.max(max, texelMax);
  }
  return { lit: texels > 0 ? lit / texels : 0, mean: lit > 0 ? sum / lit : 0, max, nan };
}

/**
 * A shadowmask atlas (r8) → grayscale rgba8: 0 (the dynamic light fully
 * shadowed there) is black, 255 (fully lit) white.
 */
export function shadowmaskToPreview(image: ReadbackImageR8): Rgba8Image {
  const texels = image.width * image.height;
  const out = new Uint8Array(texels * 4);
  for (let i = 0; i < texels; i++) {
    out[i * 4] = image.data[i]!;
    out[i * 4 + 1] = image.data[i]!;
    out[i * 4 + 2] = image.data[i]!;
    out[i * 4 + 3] = 255;
  }
  return { width: image.width, height: image.height, data: out };
}

/** Paint an rgba8 image onto a fresh canvas (browser only). */
function toCanvas(image: Rgba8Image): HTMLCanvasElement {
  if (typeof document === 'undefined') {
    throw new Error('toCanvas requires a browser DOM (canvas)');
  }
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('toCanvas: 2D canvas context unavailable');
  }
  ctx.putImageData(new ImageData(new Uint8ClampedArray(image.data), image.width, image.height), 0, 0);
  return canvas;
}

/**
 * An HDR light atlas as a downloadable PNG blob, tone-mapped at `exposure`
 * (`lightToPreview`'s map). (Exported for the demo's download buttons.)
 */
export async function lightToPngBlob(image: ReadbackImage16F, exposure = 1): Promise<Blob> {
  const blob = await new Promise<Blob | null>((resolve) => {
    toCanvas(lightToPreview(image, exposure)).toBlob(resolve, 'image/png');
  });
  if (blob === null) {
    throw new Error('lightToPngBlob: the browser could not encode the PNG');
  }
  return blob;
}

/** A shadowmask atlas (r8) as a downloadable PNG blob. */
export async function shadowmaskToPngBlob(image: ReadbackImageR8): Promise<Blob> {
  const blob = await new Promise<Blob | null>((resolve) => {
    toCanvas(shadowmaskToPreview(image)).toBlob(resolve, 'image/png');
  });
  if (blob === null) {
    throw new Error('shadowmaskToPngBlob: the browser could not encode the PNG');
  }
  return blob;
}

/** Draw an rgba8 image into a canvas 2D context, scaled to the canvas size. */
export function drawRgba8ToCanvas(ctx: CanvasRenderingContext2D, image: Rgba8Image): void {
  const canvas = ctx.canvas;
  const offscreen = new Uint8ClampedArray(image.data);
  const imageData = new ImageData(offscreen, image.width, image.height);
  if (typeof createImageBitmap === 'function') {
    // Scale smoothly through an ImageBitmap.
    void createImageBitmap(imageData).then((bitmap) => {
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      bitmap.close();
    });
  } else {
    const tmp = document.createElement('canvas');
    tmp.width = image.width;
    tmp.height = image.height;
    tmp.getContext('2d')?.putImageData(imageData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
  }
}
