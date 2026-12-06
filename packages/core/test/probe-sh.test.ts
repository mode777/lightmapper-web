import { describe, expect, it } from 'vitest';
import { SH_COEFFICIENT_NAMES, probeIrradiance, probeIrradianceOverPi } from '../src/index.js';

/**
 * The consumer-side SH evaluation of baked light probes, against textbook
 * spherical harmonics:
 *   L(ω) = Σ L_lm Y_lm(ω)  ⇒  E(n) = Σ A_l L_lm Y_lm(n),  A = (π, 2π/3, π/4).
 */

const Y = [
  (x: number, y: number, z: number) => 0.282095,
  (x: number, y: number, z: number) => 0.488603 * y,
  (x: number, y: number, z: number) => 0.488603 * z,
  (x: number, y: number, z: number) => 0.488603 * x,
  (x: number, y: number, z: number) => 1.092548 * x * y,
  (x: number, y: number, z: number) => 1.092548 * y * z,
  (x: number, y: number, z: number) => 0.315392 * (3 * z * z - 1),
  (x: number, y: number, z: number) => 1.092548 * x * z,
  (x: number, y: number, z: number) => 0.546274 * (x * x - y * y),
];
const A = [Math.PI, (2 * Math.PI) / 3, (2 * Math.PI) / 3, (2 * Math.PI) / 3, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4, Math.PI / 4];

/** SH coefficients (rgb) of a radiance function, by dense quadrature over the sphere. */
function project(L: (x: number, y: number, z: number) => number[]): Float32Array {
  const sh9 = new Float32Array(27);
  const N = 400;
  for (let i = 0; i < N; i++) {
    const theta = (2 * Math.PI * (i + 0.5)) / N;
    for (let j = 0; j < N / 2; j++) {
      const phi = Math.acos(1 - (2 * (j + 0.5)) / (N / 2));
      const x = Math.sin(phi) * Math.cos(theta);
      const y = Math.cos(phi);
      const z = Math.sin(phi) * Math.sin(theta);
      const w = (4 * Math.PI) / (N * (N / 2));
      const radiance = L(x, y, z);
      for (let l = 0; l < 9; l++) {
        const ylm = Y[l]!(x, y, z) * w;
        for (let c = 0; c < 3; c++) sh9[l * 3 + c]! += radiance[c]! * ylm;
      }
    }
  }
  return sh9;
}

describe('probe SH evaluation (Godot scene_forward_clustered.glsl convention)', () => {
  it('keeps lm_compute.glsl’s coefficient order', () => {
    expect(SH_COEFFICIENT_NAMES).toEqual(['l0', 'l1n1', 'l1n0', 'l1p1', 'l2n2', 'l2n1', 'l20', 'l2p1', 'l2p2']);
  });

  it('constant radiance L gives irradiance π·L in every direction', () => {
    const sh9 = project(() => [2, 0.5, 1]);
    // (To 1e-3, not exactly: both sides use the six-digit constants.)
    for (const n of [
      [0, 1, 0],
      [0, -1, 0],
      [1, 0, 0],
      [0.577, 0.577, 0.577],
    ]) {
      const e = probeIrradiance(sh9, 0, n[0]!, n[1]!, n[2]!);
      expect(e[0]).toBeCloseTo(2 * Math.PI, 2);
      expect(e[1]).toBeCloseTo(0.5 * Math.PI, 2);
      expect(e[2]).toBeCloseTo(Math.PI, 2);
    }
  });

  it('a radiance lobe around +y lights an up-facing surface and not a down-facing one', () => {
    // Upper hemisphere only: E(+y) = π·L (the lobe covers the whole cosine
    // lobe), E(−y) = 0 — the classic "half sky" result.
    const sh9 = project((x, y) => (y > 0 ? [1, 1, 1] : [0, 0, 0]));
    const up = probeIrradianceOverPi(sh9, 0, 0, 1, 0);
    const down = probeIrradianceOverPi(sh9, 0, 0, -1, 0);
    expect(up[0]).toBeCloseTo(1, 2); // L2 truncation rings by a few percent
    expect(down[0]).toBeCloseTo(0, 2);
    expect(up[0]).toBeGreaterThan(0.85);
    expect(Math.abs(down[0]!)).toBeLessThan(0.15);
    // And the same for the rgb channels independently.
    const red = project((x, y) => (y > 0 ? [1, 0, 0] : [0, 0, 0]));
    const r = probeIrradiance(red, 0, 0, 1, 0);
    expect(r[0]).toBeCloseTo(Math.PI, 1);
    expect(r[1]).toBeCloseTo(0, 2);
    expect(r[2]).toBeCloseTo(0, 2);
  });

  it('a +x-facing surface reads the l1p1 (x) coefficient with the L1 weight', () => {
    const sh9 = new Float32Array(27);
    sh9[3 * 3] = 1; // l1p1, red
    const plusX = probeIrradiance(sh9, 0, 1, 0, 0);
    const minusX = probeIrradiance(sh9, 0, -1, 0, 0);
    expect(plusX[0]).toBeCloseTo(0.488603 * (2 * Math.PI) / 3, 5);
    expect(minusX[0]).toBeCloseTo(-plusX[0]!, 12);
    // The other channels and the other coefficients stay 0.
    expect([plusX[1], plusX[2]]).toEqual([0, 0]);
    expect(probeIrradiance(sh9, 0, 0, 1, 0)).toEqual([0, 0, 0]);
  });
});
