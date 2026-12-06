/**
 * Evaluating baked light-probe spherical harmonics — the convention of
 * Godot's renderer, for consumers of `BakeIndirectLightResult.probes`.
 *
 * Provenance (semantics): the coefficient order is the basis of
 * `MODE_LIGHT_PROBES` in godot/modules/lightmapper_rd/lm_compute.glsl
 * (0.282095, 0.488603·y, 0.488603·z, …) and the evaluation below is the
 * `lightmap_captures` block of
 * servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl
 * — its `c[5]` table (0.886227, 1.023327, 0.858086, 0.247708, 0.429043) is
 * each basis function's normalization times its cosine-lobe convolution
 * factor (π, 2π/3, π/4) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Not a port of lightmapper code: the lightmapper only produces the
 * coefficients; this is the consumer-side math (docs/DESIGN.md §6).
 */

/** Coefficient order of `BakedLightProbes.sh9` — lm_compute.glsl's `c[9]` comments. */
export const SH_COEFFICIENT_NAMES = [
  'l0',
  'l1n1', // y
  'l1n0', // z
  'l1p1', // x
  'l2n2', // x·y
  'l2n1', // y·z
  'l20', // 3z² − 1
  'l2p1', // x·z
  'l2p2', // x² − y²
] as const;

// scene_forward_clustered.glsl's `const float c[5]`, kept as written there.
const C_L0 = 0.886227; // sqrt(1.0/(4.0*PI)) * PI
const C_L1 = 1.023327; // sqrt(3.0/(4.0*PI)) * PI*2.0/3.0
const C_L2_N2_N1_P1 = 0.858086; // sqrt(15.0/(4.0*PI)) * PI*1.0/4.0
const C_L20 = 0.247708; // sqrt(5.0/(16.0*PI)) * PI*1.0/4.0
const C_L2P2 = 0.429043; // sqrt(15.0/(16.0*PI)) * PI*1.0/4.0

/**
 * Irradiance at probe `probe` on a surface facing the unit vector `n` —
 * Godot's `ambient_light` term for light probes (E(n) = Σ A_l L_lm Y_lm(n)).
 * A white Lambertian surface there reflects E / π; the constant-radiance
 * check: L(ω) = L everywhere gives E = π·L.
 */
export function probeIrradiance(sh9: ArrayLike<number>, probe: number, nx: number, ny: number, nz: number): [number, number, number] {
  const o = probe * 27;
  const out: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const sh = (i: number) => sh9[o + i * 3 + c];
    out[c] =
      C_L0 * sh(0) +
      C_L1 * (sh(1) * ny + sh(2) * nz + sh(3) * nx) +
      C_L2_N2_N1_P1 * (sh(4) * nx * ny + sh(5) * ny * nz + sh(7) * nx * nz) +
      C_L20 * sh(6) * (3.0 * nz * nz - 1.0) +
      C_L2P2 * sh(8) * (nx * nx - ny * ny);
  }
  return out;
}

/** Outgoing radiance of a white diffuse surface facing `n` at the probe: E / π (the lightmap's own unit). */
export function probeIrradianceOverPi(sh9: ArrayLike<number>, probe: number, nx: number, ny: number, nz: number): [number, number, number] {
  const e = probeIrradiance(sh9, probe, nx, ny, nz);
  const k = 1 / Math.PI;
  return [e[0] * k, e[1] * k, e[2] * k];
}
