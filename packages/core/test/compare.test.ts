import { describe, expect, it } from 'vitest';
import { NATIVE_DIFFERENCE_GAIN, clipToByte, clipToRgba8, compareWithNative, lightExportToPreview } from '../src/index.js';
import { f32ToF16 } from '../src/index.js';
import type { ReadbackImage16F } from '../src/index.js';

/** An rgbah image: rgb from `value`, alpha from `alpha`. */
function image16(width: number, height: number, value: (x: number, y: number) => number[], alpha: (x: number, y: number) => number): ReadbackImage16F {
  const data = new Uint16Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      data.set([...value(x, y).map(f32ToF16), f32ToF16(alpha(x, y))], (y * width + x) * 4);
    }
  }
  return { width, height, data };
}

describe('compare — a finished lightmap beside a native 8-bit export', () => {
  it('clipToByte: clamp(x, 0, 1) · 255, rounded; NaN is black', () => {
    expect(clipToByte(0)).toBe(0);
    expect(clipToByte(1)).toBe(255);
    expect(clipToByte(0.5)).toBe(128);
    expect(clipToByte(2.5)).toBe(255); // above 1 clips, as an 8-bit export of an HDR lightmap does
    expect(clipToByte(-0.25)).toBe(0);
    expect(clipToByte(Number.NaN)).toBe(0);
  });

  it('clipToRgba8 keeps alpha as lit / empty', () => {
    const clipped = clipToRgba8(
      image16(2, 1, (x) => [0.25 * (x + 1), 1.5, -1], (x) => x),
    );
    expect(Array.from(clipped.data)).toEqual([64, 255, 0, 0, 128, 255, 0, 255]);
  });

  it('compareWithNative: the difference view is |ours − native| × 4 over lit texels only, with the statistics', () => {
    const ours = image16(3, 1, (x) => [x / 3, 0.5, 1], (x) => (x === 2 ? 0 : 1)); // lit: x = 0, 1
    const native = { width: 3, height: 1, data: new Uint8Array([85, 128, 255, 255, 43, 200, 255, 255, 9, 9, 9, 255]) };
    const comparison = compareWithNative(ours, native);
    // ours clipped: [0, 128, 255], [85, 128, 255], [–]
    // differences: [85, 0, 0],     [42, 72, 0]
    expect(Array.from(comparison.difference.data)).toEqual([
      Math.min(255, 85 * NATIVE_DIFFERENCE_GAIN), 0, 0, 255,
      42 * NATIVE_DIFFERENCE_GAIN, Math.min(255, 72 * NATIVE_DIFFERENCE_GAIN), 0, 255,
      0, 0, 0, 255, // not lit in ours: never compared
    ]);
    expect(comparison.litTexels).toBe(2);
    expect(comparison.meanAbs).toBe((85 + 42 + 72) / 6);
    expect(comparison.maxAbs).toBe(85);
    expect(Array.from(comparison.clipped.data)).toEqual([0, 128, 255, 255, 85, 128, 255, 255, 170, 128, 255, 0]);
  });

  it('identical atlases compare to zero, and a size mismatch is refused', () => {
    const ours = image16(2, 2, (x, y) => [0.1 * x + 0.3 * y, 0.9, 0.2], () => 1);
    const comparison = compareWithNative(ours, clipToRgba8(ours));
    expect(comparison.meanAbs).toBe(0);
    expect(comparison.maxAbs).toBe(0);
    expect(comparison.litTexels).toBe(4);
    expect(Array.from(comparison.difference.data).every((v, i) => i % 4 === 3 || v === 0)).toBe(true);
    expect(() => compareWithNative(ours, { width: 3, height: 2, data: new Uint8Array(24) })).toThrow(RangeError);
  });

  it('lightExportToPreview shows an export through the HDR views’ tone map, empty texels dark', () => {
    const preview = lightExportToPreview({ width: 2, height: 1, data: new Uint8Array([255, 0, 128, 255, 255, 255, 255, 0]) }, 0);
    // exposure 0: 1 − e⁰ = 0 → black wherever lit
    expect(Array.from(preview.data)).toEqual([0, 0, 0, 255, 24, 24, 24, 255]);
    const lit = lightExportToPreview({ width: 1, height: 1, data: new Uint8Array([255, 255, 255, 255]) }, 1);
    expect(Array.from(lit.data)).toEqual([161, 161, 161, 255]); // 1 − e⁻¹ = 0.632
  });
});
