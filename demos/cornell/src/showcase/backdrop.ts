/**
 * A small CSS backdrop for the showcase viewer: tone-map a float equirect
 * environment panorama into a data URL so the transparent WebGPU canvas can
 * sit over a preview of the HDRI/sky that lights the scene (the bake's own
 * environment handling remains `scene.setEnvironment`).
 */

import type { BakeScene } from '@lightmapper/core';
import type { FloatPanorama } from './scenes.js';

function srgbEncode(value: number): number {
  const v = Math.max(0, Math.min(1, value));
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

/** Extract the float equirect panorama from a scene's environment, if present. */
export function sceneEnvironmentPanorama(scene: BakeScene): FloatPanorama | null {
  const panorama = scene.environment?.panorama;
  if (panorama === undefined || typeof panorama !== 'object' || panorama === null || !('data' in panorama)) return null;
  if (!(panorama.data instanceof Float32Array)) return null;
  return { width: panorama.width, height: panorama.height, data: panorama.data };
}

/**
 * Tone-map an RGB/RGBA float equirect panorama to a PNG data URL (≤ 512 px
 * wide). Returns null outside the browser (SSR/unit tests without canvas).
 */
export function panoramaPreviewDataUrl(panorama: FloatPanorama, exposure = 1): string | null {
  if (typeof document === 'undefined') return null;
  const components = panorama.data.length === panorama.width * panorama.height * 4 ? 4 : 3;
  const outWidth = Math.min(512, panorama.width);
  const outHeight = Math.max(1, Math.round((outWidth * panorama.height) / panorama.width));
  const canvas = document.createElement('canvas');
  canvas.width = outWidth;
  canvas.height = outHeight;
  const context = canvas.getContext('2d');
  if (context === null) return null;
  const image = context.createImageData(outWidth, outHeight);
  for (let y = 0; y < outHeight; y++) {
    const sy = Math.min(panorama.height - 1, Math.floor((y / outHeight) * panorama.height));
    for (let x = 0; x < outWidth; x++) {
      const sx = Math.min(panorama.width - 1, Math.floor((x / outWidth) * panorama.width));
      const si = (sy * panorama.width + sx) * components;
      const r = panorama.data[si] ?? 0;
      const g = panorama.data[si + 1] ?? 0;
      const b = panorama.data[si + 2] ?? 0;
      const o = (y * outWidth + x) * 4;
      image.data[o] = Math.round(srgbEncode(1 - Math.exp(-Math.max(0, r) * exposure)) * 255);
      image.data[o + 1] = Math.round(srgbEncode(1 - Math.exp(-Math.max(0, g) * exposure)) * 255);
      image.data[o + 2] = Math.round(srgbEncode(1 - Math.exp(-Math.max(0, b) * exposure)) * 255);
      image.data[o + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas.toDataURL('image/png');
}
