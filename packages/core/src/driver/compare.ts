/**
 * Side-by-side comparison of a finished lightmap with a native Godot bake
 * that was exported as an 8-bit image — the "side-by-side in the demo" of
 * the M5 exit criteria (docs/ROADMAP.md; the recipe for the native export is
 * in docs/PORTING_PLAYBOOK.md §7).
 *
 * Not a port: presentation-only. It puts both sides on one footing: a PNG
 * cannot hold more than 0–1 per channel, and Godot's 8-bit export of its
 * HDR lightmap clips linear values at 1 — so ours is clipped the same way.
 * What remains different is everything above 1 and the last bit of the
 * conversion (±1): the comparison says how close two *clipped* lightmaps
 * are, per texel, and how far apart they are at worst.
 */

import { f16ToF32 } from '../math/float16.js';
import type { ReadbackImage16F } from './readback.js';
import type { Rgba8Image } from './preview.js';

/** What a native export is compared against. */
export interface NativeComparison {
  /** Ours as an 8-bit export stores it: linear light clipped to 0–1, one byte per channel. */
  clipped: Rgba8Image;
  /** |ours − native| per channel, ×4 and clipped — a mid-gray where the two agree. */
  difference: Rgba8Image;
  /** Mean absolute difference in bytes over the texels that are lit in ours. */
  meanAbs: number;
  /** The largest absolute difference in bytes anywhere. */
  maxAbs: number;
  /** How many texels `meanAbs` averages over. */
  litTexels: number;
}

/** The byte an 8-bit export stores for a linear-light value: clamp(x, 0, 1) · 255, rounded. */
export function clipToByte(x: number): number {
  if (Number.isNaN(x)) return 0;
  return Math.max(0, Math.min(255, Math.round(x * 255)));
}

/**
 * An HDR light atlas as an 8-bit export stores it: every channel clipped to
 * 0–1. Alpha is kept (1 where the texel is lit).
 */
export function clipToRgba8(image: ReadbackImage16F): Rgba8Image {
  const out = new Uint8Array(image.width * image.height * 4);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = clipToByte(f16ToF32(image.data[i]!));
    out[i + 1] = clipToByte(f16ToF32(image.data[i + 1]!));
    out[i + 2] = clipToByte(f16ToF32(image.data[i + 2]!));
    out[i + 3] = f16ToF32(image.data[i + 3]!) >= 0.5 ? 255 : 0;
  }
  return { width: image.width, height: image.height, data: out };
}

/** How much the difference view is amplified. */
export const NATIVE_DIFFERENCE_GAIN = 4;

/**
 * Compare a finished lightmap of ours with a native export of the same
 * slice (`native`: its bytes, as stored). Both must have the atlas' size;
 * the caller sees to that.
 */
export function compareWithNative(ours: ReadbackImage16F, native: Rgba8Image): NativeComparison {
  if (ours.width !== native.width || ours.height !== native.height) {
    throw new RangeError(
      `compareWithNative: ours is ${ours.width}×${ours.height}, the native export ${native.width}×${native.height}`,
    );
  }
  const clipped = clipToRgba8(ours);
  const texels = ours.width * ours.height;
  const difference = new Uint8Array(texels * 4);
  let sum = 0;
  let max = 0;
  let lit = 0;
  for (let t = 0; t < texels; t++) {
    const o = t * 4;
    if (clipped.data[o + 3] === 0) {
      // Not lit in ours: nothing of ours to compare there.
      difference[o] = difference[o + 1] = difference[o + 2] = 0;
      difference[o + 3] = 255;
      continue;
    }
    lit++;
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(clipped.data[o + c]! - native.data[o + c]!);
      sum += d;
      if (d > max) max = d;
      difference[o + c] = Math.min(255, d * NATIVE_DIFFERENCE_GAIN);
    }
    difference[o + 3] = 255;
  }
  return {
    clipped,
    difference: { width: ours.width, height: ours.height, data: difference },
    meanAbs: lit > 0 ? sum / (lit * 3) : 0,
    maxAbs: max,
    litTexels: lit,
  };
}
