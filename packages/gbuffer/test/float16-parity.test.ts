import { describe, expect, it } from 'vitest';
import { f32ToF16 as coreF32ToF16, f16ToF32 } from '@lightmapper/core';
import { f32ToF16 as gbufferF32ToF16 } from '../src/float16.js';

/**
 * `@lightmapper/gbuffer` is a leaf package (no core dependency, ADR-0025), so
 * its binary16 writer is a local copy of core's. Pin the two bit-for-bit:
 * any drift would change emission-on-UV2 values only when materials are
 * rendered vs. when they are supplied as images.
 */
describe('gbuffer f32ToF16 parity with core', () => {
  it('matches on edge cases and special values', () => {
    const values = [
      0, -0, 1, -1, 0.5, 2, 65504, 65519.99, 65520, 1e10, -1e10, Infinity, -Infinity,
      Number.NaN, 2.9802322e-8, -2.9802322e-8, 5.9604645e-8, 1.0 + 2 ** -11, 1.0 + 2 ** -11 + 2 ** -22,
    ];
    const mismatches = values.filter((v) => gbufferF32ToF16(v) !== coreF32ToF16(v));
    expect(mismatches).toEqual([]);
  });

  it('matches on every finite binary16 value round-tripped through f16→f32, and on random float32 inputs', () => {
    for (let h = 0; h < 0x10000; h++) {
      if (((h >>> 10) & 0x1f) === 0x1f) continue; // Inf/NaN: NaN sign payload not compared bit-for-bit
      const f = f16ToF32(h);
      const got = gbufferF32ToF16(f);
      const want = coreF32ToF16(f);
      if (got !== want) throw new Error(`half ${h} (${f}): gbuffer ${got} != core ${want}`);
    }
    // Deterministic LCG over float32 bit patterns.
    let state = 0x12345678;
    const scratch = new Float32Array(1);
    const bits = new Uint32Array(scratch.buffer);
    for (let i = 0; i < 50000; i++) {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      bits[0] = state;
      const v = scratch[0]!;
      const got = gbufferF32ToF16(v);
      const want = coreF32ToF16(v);
      if (got !== want) throw new Error(`sample ${i} (${v}, bits 0x${state.toString(16)}): gbuffer ${got} != core ${want}`);
    }
  });
});
