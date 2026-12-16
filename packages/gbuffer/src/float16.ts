/**
 * binary32 → binary16 conversion for emission-on-UV2 images (rgbah).
 *
 * This is a leaf copy of the standard round-to-nearest-even algorithm in
 * `@lightmapper/core`'s `math/float16.ts`: `@lightmapper/gbuffer` has no
 * dependency on core (ADR-0025), and the two implementations are pinned
 * identical by `test/float16-parity.test.ts`.
 */
const scratch = new ArrayBuffer(4);
const scratchF32 = new Float32Array(scratch);
const scratchU32 = new Uint32Array(scratch);

/** binary32 → binary16 bits (round-to-nearest-even; narrows via f32 store). */
export function f32ToF16(value: number): number {
  scratchF32[0] = value;
  const f = scratchU32[0];

  const sign = (f >>> 16) & 0x8000;
  let exponent = (f >>> 23) & 0xff;
  let mantissa = f & 0x7fffff;

  if (exponent === 0xff) {
    return sign | 0x7c00 | (mantissa !== 0 ? 0x3e0 : 0);
  }

  exponent = exponent - 127 + 15;
  if (exponent >= 0x1f) {
    return sign | 0x7c00;
  }
  if (exponent <= 0) {
    if (exponent < -10) {
      return sign;
    }
    mantissa |= 0x800000;
    const shift = 14 - exponent;
    const half = mantissa >>> shift;
    const rest = mantissa & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    let out = half;
    if (rest > halfway || (rest === halfway && (half & 1) !== 0)) {
      out = half + 1;
    }
    return sign | out;
  }

  const half = mantissa >>> 13;
  const rest = mantissa & 0x1fff;
  if (rest > 0x1000 || (rest === 0x1000 && (half & 1) !== 0)) {
    const rounded = half + 1;
    if (rounded === 0x400) {
      return sign | ((exponent + 1) << 10);
    }
    return sign | (exponent << 10) | rounded;
  }
  return sign | (exponent << 10) | half;
}
