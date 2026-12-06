import { describe, expect, it } from 'vitest';
import selfCheckSource from '../../../tools/selfcheck/m4-indirect-light.js?raw';
import { BakeScene, blitMeshesIntoAtlas, createAccelerationStructures, f16ToF32, f32ToF16, probePositionsXyz } from '../src/index.js';
// The fixture part of the self-check mirrors the demo's fixture scene; one test
// runs it against a stub bake of the real thing.
import { fixtureScene } from '../../../demos/cornell/src/fixture.js';

/**
 * `tools/selfcheck/m4-indirect-light.js` is the analytic self-check that
 * `tools/verify-demo-remote.py --stage m4` evaluates inside the demo page on
 * the software-WebGPU verification box — a minute per `--scenes-only` round
 * trip, ten times that with the fixture. It cannot run in CI (it needs a
 * GPU), but it CAN be executed against a stub bake here, so a typo in the
 * harness fails in seconds instead of after a remote run. This pins that it
 * runs end to end, reports the structure the Python verdict reads, and that
 * its reference math — the closed forms every micro-scene is compared with —
 * agrees with brute force. And it keeps the micro-scenes clear of the
 * upstream fragility that cost one such round trip: a triangle exactly on a
 * split plane of the acceleration bounds vanishes from the grid (§9.5), so
 * every scene is plotted here and must keep all its triangles.
 */

const LIGHTMAP_SCENES = [
  'litWall:singleChunk',
  'litWall:defaults',
  'litWall:energyExposure',
  'litWall:tracedLights',
  'emissivePanel',
  'backPane',
  'frontPane',
  'envBands:identity',
  'envBands:halfTurned',
  'envChunked:low',
  'envChunked:high',
  'envChunked:odd',
  'envSplit',
  'shLightmaps:up',
  'shLightmaps:halfTurned',
  'zeroBounces',
];
const PROBE_SCENES = [
  'probeUniformEnv',
  'probeEmissiveCube',
  'probeSingleFace',
  'probePlatesChain',
  'probeTransparentCube',
  'probeBiasThroughWall',
  'probeCoplanarFloor',
];
const BAKES_PER_SCENE: Record<string, number> = {
  'litWall:defaults': 1,
  'litWall:energyExposure': 1,
  'litWall:singleChunk': 1,
  'litWall:tracedLights': 1,
  emissivePanel: 1,
  backPane: 1,
  frontPane: 1,
  'envBands:halfTurned': 1,
  'envBands:identity': 1,
  'envChunked:high': 1,
  'envChunked:low': 1,
  'envChunked:odd': 1,
  envSplit: 1,
  'shLightmaps:halfTurned': 1,
  'shLightmaps:up': 1,
  zeroBounces: 1,
  probeBiasThroughWall: 2,
  probeCoplanarFloor: 1,
  probeEmissiveCube: 1,
  probePlatesChain: 4,
  probeSingleFace: 1,
  probeTransparentCube: 1,
  probeUniformEnv: 1,
};
const TEXELS = 169; // 13 × 13 interior texels of a 16-texel start surface
/** The SH-lightmap scenes score four packed layers per texel. */
const texelsOf = (name: string): number => (name.startsWith('shLightmaps:') ? 4 * TEXELS : TEXELS);

interface StubResult {
  ok: true;
  atlasSize: [number, number];
  atlasSlices: number;
  meshRects: Array<{ slice: number; offset: [number, number]; scale: [number, number] }>;
  lightmap: Array<{ width: number; height: number; data: Uint16Array<ArrayBuffer> }>;
  directLight: Array<{ width: number; height: number; data: Uint16Array<ArrayBuffer> }>;
  lightSource: Array<{ width: number; height: number; data: Uint16Array<ArrayBuffer> }>;
  /** The G-buffer positions, rgba32f — what the self-check takes each texel's ray origin from. */
  position: Array<{ width: number; height: number; data: Float32Array }>;
  rayCount: number;
  probeRayCount: number;
  probes: { positions: Float32Array; sh9: Float32Array };
  destroy: () => void;
}

type Stub = (
  scene: BakeScene,
  options: { quality?: string; probeQuality?: string; bounces?: number; bakeDirectionalSH?: boolean },
) => Promise<StubResult | { ok: false; error: string }>;

/** One rgbah image: alpha 1 (covered) everywhere, rgb from `value`. */
function image(width: number, height: number, value: (x: number, y: number) => [number, number, number]) {
  const data = new Uint16Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const [r, g, b] = value(i % width, Math.floor(i / width));
    data[i * 4] = f32ToF16(r);
    data[i * 4 + 1] = f32ToF16(g);
    data[i * 4 + 2] = f32ToF16(b);
    data[i * 4 + 3] = f32ToF16(1);
  }
  return { width, height, data };
}

/** One rgba32f image: alpha 1 everywhere, rgb from `value`. */
function image32(width: number, height: number, value: (x: number, y: number) => [number, number, number]) {
  const data = new Float32Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data.set([...value(i % width, Math.floor(i / width)), 1], i * 4);
  }
  return { width, height, data };
}

/**
 * A bake that packs the real atlas layout and probe list but computes
 * nothing (all zeros). It stands in for `bakeIndirectLight` and for
 * `bakeGBuffer` alike; its G-buffer puts every texel at `origin`, so the
 * self-check's expectations are evaluated exactly there.
 */
function stubBake(origin: [number, number, number] = [0, 0, 0]): Stub {
  return async (scene, options) => {
    const meshes = scene.resolveMeshes();
    const layout = blitMeshesIntoAtlas(
      meshes.map((m) => ({ width: m.lightmapSizeHint![0], height: m.lightmapSizeHint![1] })),
      { maxTextureSize: 1024, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 },
    );
    if (!layout.ok) throw new Error('stub bake: atlas layout failed');
    const [W, H] = layout.atlasSize;
    const zeros = () => image(W, H, () => [0, 0, 0]);
    const positions = () => image32(W, H, () => origin);
    const probeGeneration = scene.resolveProbes();
    const probeCount = probeGeneration.positions.length / 4;
    return {
      ok: true,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      meshRects: layout.slots.map((slot, i) => ({
        slice: slot.slice,
        offset: [slot.offset[0] / W, slot.offset[1] / H],
        scale: [meshes[i].lightmapSizeHint![0] / W, meshes[i].lightmapSizeHint![1] / H],
      })),
      // With SH lightmaps a slice has four layers (L0, L1n1, L1n0, L1p1).
      lightmap: Array.from({ length: layout.atlasSlices * (options.bakeDirectionalSH ? 4 : 1) }, zeros),
      directLight: Array.from({ length: layout.atlasSlices * (options.bakeDirectionalSH ? 4 : 1) }, zeros),
      lightSource: Array.from({ length: layout.atlasSlices }, zeros),
      position: Array.from({ length: layout.atlasSlices }, positions),
      rayCount: options.quality === 'low' ? 32 : options.quality === 'ultra' ? 2048 : 512,
      probeRayCount: options.probeQuality === 'ultra' ? 2048 : 64,
      // xyz per probe, like the real result (the generated lattice is xyzw).
      probes: { positions: probePositionsXyz(probeGeneration.positions), sh9: new Float32Array(probeCount * 27) },
      destroy: () => undefined,
    };
  };
}

/**
 * Evaluate the self-check exactly the way CDP's `Runtime.evaluate` does —
 * as a script whose completion value is the promise it returns — but in
 * this realm, so the Float32Arrays it builds pass BakeScene's instanceof
 * check (a separate realm, as `vm.runInNewContext` would give, fails it).
 */
function evaluateSelfCheck(): Promise<string> {
  const indirectEval = eval as (source: string) => Promise<string>;
  return indirectEval(selfCheckSource);
}

async function runSelfCheck(
  bake: Stub,
  device: unknown = undefined,
  gbuffer: Stub = bake,
  /** What the autorun leaves on the page (window.__lightmapperLastIndirectLight). */
  fixture: unknown = undefined,
): Promise<Record<string, unknown>> {
  const g = globalThis as unknown as { window?: unknown };
  const previous = g.window;
  const hook: Record<string, unknown> = { BakeScene, bakeIndirectLight: bake, bakeGBuffer: gbuffer, f16ToF32 };
  if (device !== undefined) hook.getDevice = () => device;
  g.window = { __lightmapperDebug: hook };
  if (fixture !== undefined) {
    (g.window as Record<string, unknown>).__lightmapperLastIndirectLight = fixture;
  }
  try {
    return JSON.parse(await evaluateSelfCheck()) as Record<string, unknown>;
  } finally {
    if (previous === undefined) delete g.window;
    else g.window = previous;
  }
}

interface Helpers {
  ffParallel: (x0: number, x1: number, y0: number, y1: number, h: number) => number;
  ffPerp: (L: number, H: number, d: number) => number;
  shBasis: (x: number, y: number, z: number) => number[];
  cosineHemisphere: (n: number, fn: (d: number[]) => number) => number;
  escapeTable: (size?: number) => { table: Float64Array; lookup: (mu: number) => number };
  cubeFaceMoments: (s?: number, n?: number) => { solidAngle: number; mean: number[]; second: number[] };
  q8: (x: number) => number;
  f16Word: (x: number) => number;
  wordToF32: (word: number) => number;
  f16Accumulated: (value: number, rays: number, raysPerPass: number) => number;
  f16: (x: number) => number;
  ulp16: (x: number) => number;
  safeChart: (n: number) => { u0: number; v0: number; u1: number; v1: number };
  faceChart: (i: number, n: number) => { u0: number; v0: number; u1: number; v1: number };
  multiOutcome: (probabilities: number[], values: number[][], n: number) => number[];
  twoOutcome: (p: number, a: number[], b: number[], n: number) => number[];
  sphereIndicatorMoments: (indicator: (d: number[]) => boolean, n?: number) => { mean: number[]; second: number[] };
  shLightmapMoments: (color: (d: number[]) => number[], n?: number) => {
    mean: number[][];
    second: number[][];
    cross: number[][];
  };
}

/** What a light-map micro-scene exposes besides its builder. */
interface LightmapSceneDef {
  build: (rotation?: number[]) => BakeScene;
  /** (bounce_indirect_energy) → (ray origin) → the scene's reference. */
  expected: (bie: number) => (P: readonly number[]) => Record<string, unknown>;
  /** Per-channel sd of a texel given the pass's ray count and its reference. */
  sd?: (rays: number, reference: Record<string, unknown>) => number[];
}

interface SceneDefs {
  LIGHTMAP_SCENES: Record<string, LightmapSceneDef>;
  PROBE_SCENES: Record<string, { build: () => BakeScene }>;
}

/** The backPane reference: three outcomes per ray (§ see the scene's `expected`). */
interface BackPaneReference extends Record<string, unknown> {
  want: number[];
  hit: number[];
  ceiling: number[];
  black: number[];
  F: number;
  C: number;
}

/**
 * The pure reference math the self-check exposes for these tests. Evaluating
 * the script sets them synchronously (before its first await), whatever the
 * page provides — so no bake or hook is needed to get at them.
 */
function helpers(): Helpers {
  const g = globalThis as unknown as { __lightmapperM4Selfcheck?: Partial<Helpers>; window?: unknown };
  if (g.__lightmapperM4Selfcheck === undefined) {
    // The script has no hook to bake with here: give it an empty window and
    // swallow the error report it resolves with.
    const previous = g.window;
    g.window = {};
    try {
      void eval(selfCheckSource).catch(() => undefined);
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }
  const h = g.__lightmapperM4Selfcheck;
  if (h === undefined) throw new Error('the self-check did not expose its reference math');
  return h as Helpers;
}

/**
 * One run of the self-check against the zero bake, shared by every test that
 * only reads its report: a run costs seconds (the reference quadratures), and
 * a dozen tests each re-running it made this file take minutes.
 */
let sharedRun: Promise<Record<string, unknown>> | null = null;
function sharedReport(): Promise<Record<string, unknown>> {
  sharedRun ??= runSelfCheck(stubBake());
  return sharedRun;
}

/**
 * The baked scene builders (populated by one self-check run against the
 * zero bake), for tests that read a scene's reference math.
 */
async function sceneDefs(): Promise<SceneDefs> {
  await sharedReport();
  return (globalThis as unknown as { __lightmapperM4Selfcheck: { scenes: SceneDefs } }).__lightmapperM4Selfcheck.scenes;
}

/** Uniformly sample `count` sphere directions (deterministic 3D Halton) and integrate `fn` over the sphere. */
function sphereMean(fn: (x: number, y: number, z: number) => number, count = 400_000): number {
  const halton = (index: number, base: number): number => {
    let f = 1;
    let r = 0;
    let i = index;
    while (i > 0) {
      f /= base;
      r += f * (i % base);
      i = Math.floor(i / base);
    }
    return r;
  };
  let sum = 0;
  for (let i = 1; i <= count; i++) {
    const z = 1 - 2 * halton(i, 2); // uniform in cos
    const phi = 2 * Math.PI * halton(i, 3);
    const s = Math.sqrt(Math.max(0, 1 - z * z));
    sum += fn(s * Math.cos(phi), z, s * Math.sin(phi));
  }
  return (sum / count) * 4 * Math.PI; // the mean per direction × 4π = the integral
}

describe('tools/selfcheck/m4-indirect-light.js — reference math against brute force', () => {
  it('ffParallel: Lambert’s parallel-rectangle view factor equals the irradiance integral', () => {
    const h = helpers();
    // F = (1/π) ∫∫ cosθ·cosθ/r² dA = (1/π)∫∫ h²/r⁴ dA over a rectangle above the element.
    const brute = (x0: number, x1: number, y0: number, y1: number, hgt: number) => {
      let sum = 0;
      const n = 900;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const x = x0 + ((i + 0.5) / n) * (x1 - x0);
          const y = y0 + ((j + 0.5) / n) * (y1 - y0);
          const r2 = x * x + y * y + hgt * hgt;
          sum += ((hgt * hgt) / (Math.PI * r2 * r2)) * ((x1 - x0) * (y1 - y0)) / (n * n); // (1/π)·h²/r⁴ dA
        }
      }
      return sum;
    };
    // The point inside the rectangle: four quadrants.
    expect(h.ffParallel(-5, 5, -5, 5, 2)).toBeCloseTo(brute(-5, 5, -5, 5, 2), 3);
    // A point outside it (the panel seen from afar, the rectangle off to one side).
    expect(h.ffParallel(3, 9, -2, 4, 1.5)).toBeCloseTo(brute(3, 9, -2, 4, 1.5), 3);
    expect(h.ffParallel(-9, -3, -4, 2, 1.5)).toBeCloseTo(brute(-9, -3, -4, 2, 1.5), 3);
    // An infinite plane is 1; a huge rectangle nearly so.
    expect(h.ffParallel(-1e4, 1e4, -1e4, 1e4, 0.25)).toBeGreaterThan(0.9999);
    expect(h.ffParallel(-1e4, 1e4, -1e4, 1e4, 0.25)).toBeLessThan(1);
  });

  it('ffPerp: the perpendicular-rectangle view factor equals the irradiance integral, and tends to 1/4', () => {
    const h = helpers();
    const brute = (L: number, H: number, d: number) => {
      let sum = 0;
      const n = 900;
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const y = ((i + 0.5) / n) * H;
          const z = ((j + 0.5) / n) * L;
          sum += ((d / Math.PI) * y / (d * d + y * y + z * z) ** 2) * (H * L) / (n * n); // cosθ_elem cosθ_rect / π r² dA
        }
      }
      return sum;
    };
    for (const [L, H, d] of [
      [30, 30, 2.66],
      [30, 30, 6.56],
      [12.5, 30, 14.2],
      [30, 30, 58.6],
    ]) {
      expect(h.ffPerp(L, H, d)).toBeCloseTo(brute(L, H, d), 3);
    }
    // A wall that is very wide and very tall seen from its base: a quarter per side.
    expect(h.ffPerp(1e5, 1e5, 1)).toBeCloseTo(0.25, 4);
    expect(h.ffPerp(1e-5, 1e-5, 1)).toBeCloseTo(0, 6);
    // An infinitely long strip of height H seen edge-on from the floor: ¼·(1 − d/√(d²+H²))
    // (the integral closes over z: ∫₀^∞ dz/(A+z²)² = π/(4A^1.5)).
    expect(h.ffPerp(1e6, 3, 4)).toBeCloseTo(0.25 * (1 - 4 / 5), 5);
  });

  it('cosineHemisphere integrates the right distribution', () => {
    const h = helpers();
    // E[d·n] = 2/3 for the cosine-weighted hemisphere.
    expect(h.cosineHemisphere(512, (d) => d[1])).toBeCloseTo(2 / 3, 4);
    // Symmetric splits are one half.
    expect(h.cosineHemisphere(512, (d) => (d[0] > 0 ? 1 : 0))).toBeCloseTo(0.5, 4);
    expect(h.cosineHemisphere(512, (d) => (d[2] > 0 ? 1 : 0))).toBeCloseTo(0.5, 4);
    // cos²θ uniform: P(d·n > c) = 1 − c² (a stratified estimate of a hard
    // indicator is good to ~1e-3).
    expect(h.cosineHemisphere(1024, (d) => (d[1] > 0.6 ? 1 : 0))).toBeCloseTo(1 - 0.36, 2);
  });

  it('escapeTable: a head-on ray always escapes, a grazing one half the time, and the tabulated tilt in between', () => {
    const h = helpers();
    const t = h.escapeTable(64);
    expect(t.lookup(1)).toBeCloseTo(1, 6);
    expect(t.lookup(0)).toBeCloseTo(0.5, 3);
    // Monotone in the tilt, and the brute-force value at 45°.
    for (let k = 1; k <= 64; k++) expect(t.table[k]).toBeGreaterThanOrEqual(t.table[k - 1]! - 1e-12);
    // At μ = √½ the ray is s = √½ away from the normal as well.
    let away = 0;
    const m = 900;
    for (let i = 0; i < m; i++) {
      const u = (i + 0.5) / m;
      const ct = Math.sqrt(1 - u);
      const st = Math.sqrt(u);
      for (let j = 0; j < m; j++) {
        const phi = (2 * Math.PI * (j + 0.5)) / m;
        if (ct * Math.SQRT1_2 - st * Math.SQRT1_2 * Math.cos(phi) >= 0) away++;
      }
    }
    expect(t.lookup(Math.SQRT1_2)).toBeCloseTo(away / (m * m), 3);
  });

  it('cubeFaceMoments: a cube face subtends 2π/3 and its SH moments match sphere sampling', () => {
    const h = helpers();
    const m = h.cubeFaceMoments(1, 200);
    expect(m.solidAngle).toBeCloseTo((2 * Math.PI) / 3, 4);
    // E[Y_lm · 1(top face)] over the sphere (the reported mean is the integral / 4π).
    for (const l of [0, 1, 3, 6]) {
      const sampled = sphereMean((x, y, z) => (y > Math.abs(x) && y > Math.abs(z) ? h.shBasis(x, y, z)[l]! : 0)) / (4 * Math.PI);
      expect(m.mean[l]!).toBeCloseTo(sampled, 3);
    }
    // Second moments: E[Y²·1] ≥ E[Y·1]².
    m.second.forEach((s, l) => expect(s).toBeGreaterThanOrEqual(m.mean[l]! ** 2 - 1e-12));
    expect(h.q8(0.5)).toBe(128 / 255);
    expect(h.q8(0.8)).toBe(204 / 255);
  });

  it('f16Word is binary16 round-to-nearest-even, the same as @lightmapper/core’s writer', () => {
    const h = helpers();
    expect(h.f16Word(0)).toBe(0);
    expect(h.f16Word(1)).toBe(0x3c00);
    expect(h.f16Word(0.4)).toBe(0x3666); // 0.39990234375
    expect(h.f16Word(-2)).toBe(0xc000);
    expect(h.f16Word(65504)).toBe(0x7bff);
    expect(h.f16Word(65520)).toBe(0x7c00); // rounds up to infinity
    expect(h.f16Word(1e-8)).toBe(0); // less than half the smallest subnormal
    expect(h.f16Word(2 ** -24)).toBe(1);
    // Over every exponent range, against the package's own conversion.
    let checked = 0;
    for (let e = -14; e <= 15; e++) {
      for (let i = 0; i < 4000; i++) {
        const x = Math.fround((1 + i / 4000) * 2 ** e);
        expect(h.f16Word(x), `f16(${x})`).toBe(f32ToF16(x));
        expect(h.wordToF32(h.f16Word(x))).toBe(f16ToF32(f32ToF16(x)));
        checked++;
      }
    }
    expect(checked).toBe(4000 * 30);
    expect(h.wordToF32(0x3c00)).toBe(1);
    expect(Number.isNaN(h.wordToF32(0x7e00))).toBe(true);
  });

  it('multiOutcome / twoOutcome: the Monte-Carlo sd of a texel whose rays have discrete outcomes', () => {
    const h = helpers();
    // Two outcomes a, b w.p. p, 1−p: sd = |a − b|·sqrt(p(1 − p)/N).
    const two = h.twoOutcome(0.3, [1, 0, 0.5], [0, 1, 0.5], 512);
    expect(two[0]).toBeCloseTo(Math.sqrt(0.3 * 0.7) / Math.sqrt(512), 12);
    expect(two[1]).toBeCloseTo(Math.sqrt(0.21 / 512), 12);
    expect(two[2]).toBe(0);
    // Three outcomes: Var(X) = Σ pᵢvᵢ² − μ², over N rays.
    const p = [0.2, 0.5, 0.3];
    const v = [
      [0.5, 0.1, 1],
      [1, 1, 1],
      [0, 0, 0],
    ];
    const three = h.multiOutcome(p, v, 100);
    for (const c of [0, 1, 2]) {
      const mean = p.reduce((sum, q, i) => sum + q * v[i]![c]!, 0);
      const second = p.reduce((sum, q, i) => sum + q * v[i]![c]! ** 2, 0);
      expect(three[c]).toBeCloseTo(Math.sqrt(second - mean * mean) / 10, 12);
    }
    // twoOutcome is the two-outcome case of multiOutcome, and a sure outcome has no variance.
    expect(h.twoOutcome(0.3, [1, 0, 0.5], [0, 1, 0.5], 512)).toEqual(h.multiOutcome([0.3, 0.7], [[1, 0, 0.5], [0, 1, 0.5]], 512));
    expect(h.multiOutcome([0, 0.5, 0.5], v, 64)).toEqual(h.twoOutcome(0.5, v[1]!, v[2]!, 64));
    expect(h.multiOutcome([1, 0, 0], v, 64)).toEqual([0, 0, 0]);
  });

  it('shLightmapMoments: what a ray adds to the SH lightmap layers, against closed forms', () => {
    const h = helpers();
    // A constant panorama (the "up" variant: every ray takes one colour).
    const E = [1, 0.5, 0.25];
    const up = h.shLightmapMoments(() => E, 512);
    // X_0 = ¼·E exactly; X_1 = E·dir.y with E[y] = 2/3 and E[y²] = 1/2 …
    for (const c of [0, 1, 2]) {
      expect(up.mean[0]![c]).toBeCloseTo(0.25 * E[c]!, 12);
      expect(up.mean[1]![c]).toBeCloseTo((2 / 3) * E[c]!, 3);
      expect(up.second[1]![c]).toBeCloseTo(0.5 * E[c]! * E[c]!, 3);
      // E[X_0·X_1] = ¼·E²·E[y] = E²/6.
      expect(up.cross[1]![c]).toBeCloseTo((E[c]! * E[c]!) / 6, 3);
      // … and the z and x coefficients average out to zero, with second
      // moment E[z²] = E[x²] = ¼.
      expect(up.mean[2]![c]).toBeCloseTo(0, 3);
      expect(up.mean[3]![c]).toBeCloseTo(0, 3);
      expect(up.second[2]![c]).toBeCloseTo(0.25 * E[c]! * E[c]!, 3);
    }
    // The half-turned bands: the colour flips with the sign of dir.z. The
    // lightmap's rays are cosine-weighted (cos²θ uniform: E[sinθ] = 2/3), so
    // E[dir.z·1(dir.z > 0)] = E[sinθ]·E[|sinφ|]/2 = (2/3)(2/π)/2 = 2/(3π).
    const UP = [1, 0.5, 0.25];
    const DOWN = [0.25, 0.5, 1];
    const half = h.shLightmapMoments((d) => (d[2]! > 0 ? UP : DOWN), 512);
    for (const c of [0, 1, 2]) {
      expect(half.mean[0]![c]).toBeCloseTo(0.25 * ((UP[c]! + DOWN[c]!) / 2), 12);
      expect(half.mean[2]![c]).toBeCloseTo((2 / (3 * Math.PI)) * (UP[c]! - DOWN[c]!), 3);
      // dir.y is independent of the sign of dir.z.
      expect(half.mean[1]![c]).toBeCloseTo((2 / 3) * ((UP[c]! + DOWN[c]!) / 2), 3);
      expect(half.mean[3]![c]).toBeCloseTo(0, 3);
    }
  });

  it('sphereIndicatorMoments: a spherical cap and a rectangular pyramid, against their closed forms', () => {
    const h = helpers();
    const Y00 = 0.282095;
    // The ray-bias cone: directions with y < −cosθ0 are a cap of half-angle
    // θ0 — a fraction (1 − cosθ0)/2 of the sphere — about −y.
    const cosEdge = 0.5;
    const cap = h.sphereIndicatorMoments((d) => d[1]! < -cosEdge);
    const fraction = (1 - cosEdge) / 2;
    expect(cap.mean[0]!).toBeCloseTo(fraction * Y00, 4);
    // The means are over the WHOLE sphere: ⟨Y_j·1(cap)⟩ = fraction × ⟨Y_j⟩_cap.
    // ⟨y⟩ over a cap about −y is −(1 + cosθ0)/2, and the odd terms in x and z vanish.
    expect(cap.mean[1]! / 0.488603).toBeCloseTo((-(1 + cosEdge) / 2) * fraction, 3);
    for (const l of [2, 3, 4, 5, 7]) expect(cap.mean[l]!).toBeCloseTo(0, 2);
    // ⟨y²⟩ = (1 + c + c²)/3 over a cap, so ⟨x²⟩ = ⟨z²⟩ = (1 − ⟨y²⟩)/2 …
    const meanYY = (1 + cosEdge + cosEdge * cosEdge) / 3;
    expect(cap.mean[8]! / 0.546274).toBeCloseTo(((1 - meanYY) / 2 - meanYY) * fraction, 3);
    expect(cap.mean[6]! / 0.315392).toBeCloseTo(((3 * (1 - meanYY)) / 2 - 1) * fraction, 3);
    // … and the second moment of the constant is its square.
    expect(cap.second[0]!).toBeCloseTo(fraction * Y00 * Y00, 6);
    // The floor seen through a box's bottom: a square a × a at depth h below
    // the probe subtends Ω = 4·atan(a² / (h·√(h² + 2a²))).
    const a = 0.7;
    const depth = 0.25;
    const solidAngle = 4 * Math.atan((a * a) / (depth * Math.hypot(depth, a, a)));
    const pyramid = h.sphereIndicatorMoments((d) => d[1]! < 0 && Math.abs(d[0]!) <= (a / depth) * -d[1]! && Math.abs(d[2]!) <= (a / depth) * -d[1]!);
    expect(pyramid.mean[0]!).toBeCloseTo((solidAngle / (4 * Math.PI)) * Y00, 4);
    // The pyramid's axis is −y, so its L1(y) is the cap's fraction times the
    // mean of y over it — negative, and not zero.
    expect(pyramid.mean[1]!).toBeLessThan(0);
    // Symmetric about −y in both x and z: every odd term is zero.
    for (const l of [2, 3, 4, 5, 7]) expect(pyramid.mean[l]!).toBeCloseTo(0, 2);
  });

  it('f16Accumulated reproduces the ray-chunk drift of an rgba16f accumulator (§9.7)', () => {
    const h = helpers();
    // One chunk: a single store, no drift.
    expect(h.f16Accumulated(0.39990234375, 512, 512)).toBe(0.39990234375);
    // Godot's 4 rays per pass: the constant 0.4 drifts by +1, −4, +16 and
    // −65 f16 units at 32, 128, 512 and 2048 rays — measured on the GPU to
    // the bit (tools/selfcheck/m4-indirect-light.js, envChunked).
    const v = h.f16(0.4);
    expect((h.f16Accumulated(v, 32, 4) - v) / h.ulp16(v)).toBeCloseTo(1, 6);
    expect((h.f16Accumulated(v, 128, 4) - v) / h.ulp16(v)).toBeCloseTo(-4, 6);
    expect((h.f16Accumulated(v, 512, 4) - v) / h.ulp16(v)).toBeCloseTo(16, 6);
    expect((h.f16Accumulated(v, 2048, 4) - v) / h.ulp16(v)).toBeCloseTo(-65, 6);
    // A short last chunk (32 rays, 3 per pass → ten of 3 and one of 2) has
    // its own walk: increments of 3v/32, then 2v/32.
    const odd = h.f16Accumulated(v, 32, 3);
    expect(Math.abs(odd - v) / h.ulp16(v)).toBeLessThanOrEqual(4);
    expect(odd).toBe(h.f16Accumulated(v, 32, 3)); // deterministic
    expect(h.ulp16(0.4)).toBe(2 ** -12);
    expect(h.ulp16(0.6)).toBe(2 ** -11);
  });

  it('safeChart keeps the lookups of a bounce on valid texels (albedo at centers, light_source half a texel further)', () => {
    const h = helpers();
    for (const n of [16, 32]) {
      const c = h.safeChart(n);
      const lo = c.u0 * n, hi = c.u1 * n; // the chart in texel units
      expect(lo).toBeCloseTo(1.4, 9);
      expect(n - hi).toBeCloseTo(1.4, 9);
      // Albedo / emission live at texel centers: texel 1 and N−2 have theirs
      // just inside the chart (valid), texel 0 and N−1 just outside (empty).
      expect(1.5).toBeGreaterThan(lo);
      expect(0.5).toBeLessThan(lo);
      expect(n - 1.5).toBeLessThan(hi);
      expect(n - 0.5).toBeGreaterThan(hi);
      // A lookup right at the chart's low edge sits at s = 1.4: 0.9 texel 1,
      // 0.1 the empty texel 0.
      const weightOfTexel = (s: number, texel: number) => Math.max(0, 1 - Math.abs(s - (texel + 0.5)));
      expect(weightOfTexel(lo, 1)).toBeCloseTo(0.9, 9);
      expect(weightOfTexel(lo, 0)).toBeCloseTo(0.1, 9);
      expect(weightOfTexel(hi, n - 2)).toBeCloseTo(0.9, 9);
      expect(weightOfTexel(hi, n - 1)).toBeCloseTo(0.1, 9);
      // The G-buffer samples at n + 1: the interior texels 1 … N−3 sample at
      // 2 … N−2, inside the chart; texel 0 and N−2 sample 0.4 texels outside
      // it (covered by the edge expansion, 0.45–0.71 texels on square quads).
      expect(2).toBeGreaterThan(lo);
      expect(n - 2).toBeLessThan(hi);
      expect(lo - 1).toBeCloseTo(0.4, 9);
      expect(n - 1 - hi).toBeCloseTo(0.4, 9);
      // … and a light_source lookup at the chart's edges — half a texel
      // ahead of the hit: 0.9 the interior sample 2 at the low edge, with
      // 0.1 on the ring sample 1; 0.9 the ring sample N−1 at the high edge,
      // with 0.1 on the uncovered sample beyond (never more).
      const weightOfSample = (s: number, sample: number) => Math.max(0, 1 - Math.abs(s + 0.5 - sample));
      expect(weightOfSample(lo, 2)).toBeCloseTo(0.9, 9);
      expect(weightOfSample(lo, 1)).toBeCloseTo(0.1, 9);
      expect(weightOfSample(lo, 0)).toBe(0);
      expect(weightOfSample(hi, n - 1)).toBeCloseTo(0.9, 9);
      expect(weightOfSample(hi, n)).toBeCloseTo(0.1, 9);
      expect(weightOfSample(hi, n + 1)).toBe(0);
      // Half a texel further in, the low edge is done with its ring sample
      // (0 on sample 1, interior samples only) …
      expect(weightOfSample(lo + 0.5, 1)).toBe(0);
      expect(weightOfSample(lo + 0.5, 2)).toBeCloseTo(0.6, 9);
      expect(weightOfSample(lo + 0.5, 3)).toBeCloseTo(0.4, 9);
      // … the high edge still shares its lookup between the interior sample
      // N−2 and the ring sample N−1 (covered), never the uncovered one.
      expect(weightOfSample(hi - 0.5, n - 2)).toBeCloseTo(0.4, 9);
      expect(weightOfSample(hi - 0.5, n - 1)).toBeCloseTo(0.6, 9);
      expect(weightOfSample(hi - 0.5, n)).toBe(0);
    }
  });
});

describe('tools/selfcheck/m4-indirect-light.js — box faces share a lightmap: every cell keeps its lookups on valid texels', () => {
  it('faceChart insets each 3×2 cell on the texel grid: starts k + 1.4, ends m − 1.4 (k, m integers inside the cell)', () => {
    const h = helpers();
    for (const n of [16, 32]) {
      for (let i = 0; i < 6; i++) {
        const c = h.faceChart(i, n);
        const col = i % 3, row = Math.floor(i / 3);
        const cell = [col * n / 3, (col + 1) * n / 3];
        const lo = c.u0 * n, hi = c.u1 * n;
        // Inside the cell, and with the inset measured from integer texels.
        expect(lo).toBeCloseTo(Math.floor(cell[0]!) + 1.4, 9);
        expect(hi).toBeCloseTo(Math.ceil(cell[1]!) - 1.4, 9);
        expect(lo).toBeGreaterThan(cell[0]!);
        expect(hi).toBeLessThan(cell[1]!);
        expect(hi - lo).toBeGreaterThan(2); // a usable chart
        // Albedo / emission at texel centers: the first texel's center is
        // just inside the chart, the last texel's center too; a lookup at
        // the edges gives the empty neighbours at most 0.1.
        const centerInside = (texel: number) => texel + 0.5 >= lo && texel + 0.5 <= hi;
        expect(centerInside(Math.floor(lo))).toBe(true);
        expect(centerInside(Math.floor(lo) - 1)).toBe(false);
        expect(centerInside(Math.floor(hi))).toBe(true);
        expect(centerInside(Math.floor(hi) + 1)).toBe(false);
        const weightOfTexel = (s: number, texel: number) => Math.max(0, 1 - Math.abs(s - (texel + 0.5)));
        expect(weightOfTexel(lo, Math.floor(lo) - 1)).toBeCloseTo(0.1, 9);
        expect(weightOfTexel(hi, Math.floor(hi) + 1)).toBeCloseTo(0.1, 9);
        // … and the v range is the row's.
        expect(c.v0 * n).toBeCloseTo(Math.floor((row * n) / 2) + 1.4, 9);
        expect(c.v1 * n).toBeCloseTo(Math.ceil(((row + 1) * n) / 2) - 1.4, 9);
      }
    }
  });
});

describe('tools/selfcheck/m4-indirect-light.js — the micro-scenes stay clear of the acceleration grid’s fragility', () => {
  /** Every triangle of the scene, plotted into a 128³ grid exactly as the bake does. */
  function plot(scene: BakeScene): { plotted: number; triangles: number; bounds: number[] } {
    const meshes = scene.resolveMeshes();
    const accel = createAccelerationStructures(
      meshes.map((mesh) => ({
        positions: mesh.positions,
        normals: mesh.normals,
        uv2: mesh.uv2!,
        lightmapSize: [mesh.lightmapSizeHint![0], mesh.lightmapSizeHint![1]],
        slice: 0,
        offset: [0, 0],
        cullMode: 2,
      })),
      [4096, 4096],
      1,
      scene.resolveProbes().positions,
      128,
    );
    return {
      plotted: new Set(accel.triangleIndices).size,
      triangles: accel.triangles.byteLength / 48,
      bounds: [...accel.bounds.position, ...accel.bounds.size],
    };
  }

  it('every micro-scene keeps all its triangles in the acceleration grid (§9.5)', async () => {
    const defs = await sceneDefs();
    for (const [name, def] of Object.entries({ ...defs!.LIGHTMAP_SCENES, ...defs!.PROBE_SCENES })) {
      for (const rotation of [undefined, [1, 0, 0, 0, 0, -1, 0, 1, 0]]) {
        const { plotted, triangles } = plot(def.build(rotation));
        expect(plotted, `${name}: triangles in the acceleration grid`).toBe(triangles);
      }
    }
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('GODOT-QUIRK: the pane exactly on the root split plane of the bounds vanishes from the grid', () => {
    // The first backPane scene had its pane at y = 1 under a ceiling at
    // y = 2: bounds [−0.1, 2.1] → root split plane 1.0. The bake ran without
    // the pane — Godot does the same — and the closed-form check caught it
    // (the floor saw the ceiling unattenuated). Pin the fragility itself.
    const chart = helpers().safeChart(16);
    const quad = (y: number, half: number) => {
      const positions: number[] = [];
      const uv2: number[] = [];
      const corners = [
        [-half, y, half],
        [half, y, half],
        [half, y, -half],
        [-half, y, -half],
      ];
      const uvs = [[chart.u0, chart.v0], [chart.u1, chart.v0], [chart.u1, chart.v1], [chart.u0, chart.v1]];
      for (const tri of [[0, 2, 1], [0, 3, 2]]) {
        for (const k of tri) {
          positions.push(...corners[k]!);
          uv2.push(...uvs[k]!);
        }
      }
      return { positions: new Float32Array(positions), uv2: new Float32Array(uv2), normals: new Float32Array(18).fill(0) };
    };
    const build = (paneY: number, ceilingY: number) => {
      const s = new BakeScene();
      for (const [y, half] of [
        [0, 10],
        [paneY, 6],
        [ceilingY, 25],
      ] as const) {
        s.addMesh({ ...quad(y, half), lightmapSizeHint: [16, 16] });
      }
      return s;
    };
    const before = plot(build(1.0, 2.0));
    expect(before.triangles).toBe(6);
    expect(before.plotted).toBe(4); // the pane's two triangles are gone
    // A pane off the split plane is kept — why the harness' heights are irregular.
    const after = plot(build(0.817, 1.913));
    expect(after.plotted).toBe(6);
  });
});

describe('tools/selfcheck/m4-indirect-light.js — the backPane reference is the geometry it claims', () => {
  /** Height, and the half-extents about the y axis, of a horizontal plate. */
  function plateOf(mesh: { positions: Float32Array }): { y: number; hx: number; hz: number } {
    let y = 0;
    let hx = 0;
    let hz = 0;
    const count = mesh.positions.length / 3;
    for (let i = 0; i < count; i++) {
      y += mesh.positions[i * 3 + 1]! / count;
      hx = Math.max(hx, Math.abs(mesh.positions[i * 3]!));
      hz = Math.max(hz, Math.abs(mesh.positions[i * 3 + 2]!));
    }
    return { y, hx, hz };
  }

  it('a ray through the pane always lands inside the ceiling, so "hits the pane" implies "reaches the ceiling"', async () => {
    const backPane = (await sceneDefs()).LIGHTMAP_SCENES.backPane!;
    const [floor, pane, ceiling] = backPane.build().resolveMeshes().map(plateOf);
    // The floor below, the pane low and small, the ceiling high and large.
    expect(floor.y).toBeLessThan(pane.y);
    expect(pane.y).toBeLessThan(ceiling.y);
    expect(pane.hx * 2).toBeLessThan(ceiling.hx * 2);
    // A back-face pass keeps the direction: from the floor point P through
    // the pane hit H it reaches the ceiling plane at P + k·(H − P).
    const k = (ceiling.y - floor.y) / (pane.y - floor.y);
    /** A 9 × 9 lattice over a plate centred on the y axis. */
    const lattice = (hx: number, hz: number): Array<[number, number]> => {
      const points: Array<[number, number]> = [];
      for (let i = 0; i <= 8; i++) {
        for (let j = 0; j <= 8; j++) points.push([-hx + (2 * hx * i) / 8, -hz + (2 * hz * j) / 8]);
      }
      return points;
    };
    let clearance = Infinity;
    for (const [px, pz] of lattice(floor.hx, floor.hz)) {
      for (const [hx, hz] of lattice(pane.hx, pane.hz)) {
        clearance = Math.min(clearance, ceiling.hx - Math.abs(px + k * (hx - px)), ceiling.hz - Math.abs(pz + k * (hz - pz)));
      }
    }
    // … and not just barely: the farthest landing point is several units
    // clear of the ceiling's rim (its chart is inset there, §9.6).
    expect(clearance).toBeGreaterThan(5);
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('three outcomes — through the pane (its view factor), ceiling only, past a finite ceiling — with the sd to match', async () => {
    const backPane = (await sceneDefs()).LIGHTMAP_SCENES.backPane!;
    const [floor] = backPane.build().resolveMeshes().map(plateOf);
    const h = helpers();
    const model = backPane.expected(1);
    let minCeiling = 1;
    for (let i = 0; i <= 8; i++) {
      for (let j = 0; j <= 8; j++) {
        const P = [-floor.hx + (2 * floor.hx * i) / 8, floor.y, -floor.hz + (2 * floor.hz * j) / 8];
        const e = model(P) as unknown as BackPaneReference;
        // Probabilities of the three outcomes: F, C − F, 1 − C.
        expect(e.F).toBeGreaterThan(0);
        expect(e.F).toBeLessThan(e.C); // the pane's view lies inside the ceiling's
        expect(e.C).toBeLessThanOrEqual(1);
        minCeiling = Math.min(minCeiling, e.C);
        // want = F·hit + (C − F)·ceiling (+ 0 for the panorama).
        expect(e.want).toEqual(e.hit.map((value, c) => e.F * value + (e.C - e.F) * e.ceiling[c]!));
        // The sd is the three-outcome one, widened by the f16 store and the slack.
        const sd = backPane.sd!(512, e);
        expect(sd).toEqual(
          h.multiOutcome([e.F, e.C - e.F, 1 - e.C], [e.hit, e.ceiling, e.black], 512).map((value, c) =>
            Math.hypot(value, h.ulp16(e.want[c]!) / Math.sqrt(12), 0.002 * Math.abs(e.want[c]!)),
          ),
        );
      }
    }
    // The ceiling is finite on purpose: from the floor's corners a ray can
    // clear it (and the first model, "every path ends at the ceiling", was
    // 0.2 % wrong for that reason).
    expect(minCeiling).toBeLessThan(0.999);
    expect(minCeiling).toBeGreaterThan(0.99);
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub
});

describe('tools/selfcheck/m4-indirect-light.js — harness runs end to end (stub bake)', () => {
  it('is a single awaitable expression that resolves to the expected report', async () => {
    const report = await sharedReport();
    expect(Object.keys(report).sort()).toEqual(['fixture', 'gbar', 'gpuErrors', 'pRight', 'scenes']);
    // No autorun result in the page → the fixture part reports why it skipped.
    expect(report.fixture).toEqual({ skipped: expect.stringMatching(/no autorun result/) });
    expect(report.gpuErrors).toEqual([]);
    const scenes = report.scenes as Record<string, Record<string, unknown>>;
    expect(Object.keys(scenes).sort()).toEqual([...LIGHTMAP_SCENES, ...PROBE_SCENES].sort());
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('reports exactly the scenes the Python verdict expects (M4_SCENES in tools/verify-demo-remote.py)', async () => {
    // Two languages list the same 23 names (27 bakes): the verdict fails a scene that
    // is missing from the report, so a rename on one side must not go unnoticed.
    const report = await sharedReport();
    const python = (await import('../../../tools/verify-demo-remote.py?raw')).default as string;
    const tuple = /M4_SCENES = \(([\s\S]*?)\)/.exec(python)?.[1];
    expect(tuple).toBeDefined();
    const expected = [...tuple!.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
    // The light-map scenes (zeroBounces among them) followed by the probe scenes.
    expect(expected).toEqual([...LIGHTMAP_SCENES, ...PROBE_SCENES]);
    expect([...expected].sort()).toEqual(Object.keys(report.scenes as Record<string, unknown>).sort());
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('walks every micro-scene to its texels — a zero bake shows up as mismatches, not errors', async () => {
    const report = await sharedReport();
    const scenes = report.scenes as Record<string, Record<string, unknown>>;
    for (const name of LIGHTMAP_SCENES.filter((n) => n !== 'zeroBounces')) {
      const scene = scenes[name]!;
      expect(scene.error, `${name}: harness error`).toBeUndefined();
      expect(scene.note, `${name}: note`).toEqual(expect.any(String));
      expect(scene.atlas, `${name}: atlas`).toEqual([expect.any(Number), expect.any(Number)]);
      expect(scene.rayCount, `${name}: rayCount`).toBeGreaterThan(0);
      const lightmap = scene.lightmap as Record<string, number>;
      // 13 × 13 interior texels of a 16-texel chart (the outermost sample
      // and the expansion ring fall outside the chart); the SH-lightmap
      // scenes four layers per texel.
      expect(lightmap.checked, `${name}: texels checked`).toBe(texelsOf(name));
      expect(lightmap.mismatches, `${name}: mismatches against a zero bake`).toBe(texelsOf(name));
      expect(scene.ok, `${name}: a zero bake is not the expectation`).toBe(false);
      expect(lightmap.zMean).toEqual([expect.any(Number), expect.any(Number), expect.any(Number)]);
      expect(lightmap.meanGot).toEqual([0, 0, 0]);
      expect(lightmap.meanWant).not.toEqual([0, 0, 0]);
      expect(lightmap.worst).toHaveProperty('got');
    }
    // … except where a zero bake IS the answer: with bounces = 0 the
    // lightmap equals the direct light (identical readbacks).
    expect(scenes.zeroBounces).toEqual({ ok: true, unequalLit: 0, lit: expect.any(Number) });
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  for (const name of PROBE_SCENES) {
    it(`${name}: reports nine coefficients per bake and the fields the verdict reads`, async () => {
      const report = await sharedReport();
      const scene = (report.scenes as Record<string, Record<string, unknown>>)[name]!;
      expect(scene.error, `${name}: harness error`).toBeUndefined();
      const bakes = scene.bakes as Record<string, Record<string, unknown>>;
      expect(Object.keys(bakes)).toHaveLength(BAKES_PER_SCENE[name]);
      for (const [bake, c] of Object.entries(bakes)) {
        expect(c.error, `${name}/${bake}`).toBeUndefined();
        expect(c.checked, `${name}/${bake}: coefficients`).toBe(9);
        expect(c.zMean, `${name}/${bake}: finite z-scores`).toEqual([expect.any(Number), expect.any(Number), expect.any(Number)]);
        if (name === 'probeBiasThroughWall' && bake === 'clear') {
          // Exactly black is what a zero bake is: the stub passes this one,
          // and the harness reports the largest stored value.
          expect(c).toMatchObject({ ok: true, mismatches: 0, largest: 0 });
          continue;
        }
        if (name === 'probeBiasThroughWall' || name === 'probeCoplanarFloor') {
          // Purely statistical (no zero-variance coefficient): against a zero
          // bake the bright coefficients sit far below their expectation and
          // the scene fails. The lit directions' share of the sphere is the
          // closed form: a cap of half-angle acos(0.25) for the ray-bias
          // cone — the origin moves by the bias AND the wall must be another
          // bias away — and the solid angle of a 1.4 × 1.4 square 0.25 below
          // the probe for the floor seen through the box's bottom.
          const share =
            name === 'probeBiasThroughWall'
              ? (((1 - 0.005 / 0.02) / 2) * 0.282095)
              : ((4 * Math.atan((0.7 * 0.7) / (0.25 * Math.hypot(0.25, 0.7, 0.7)))) / (4 * Math.PI)) * 0.282095;
          expect(c.sphereFraction, `${name}/${bake}: ⟨Y_0⟩ over the lit directions`).toBeCloseTo(share, 3);
          expect(c.ok, `${name}/${bake}: a zero bake is not the expectation`).toBe(false);
          continue;
        }
        // Against a zero bake exactly the deterministic expectations mismatch: L0
        // alone for a constant panorama / cube / shell; L0 and L1(y) for the
        // plate chain (the plates differ in emission above and below); four
        // coefficients of the single emissive face (L0, L1n1, L20, L2p1 —
        // the others vanish by symmetry).
        const expectedMismatches = name === 'probeSingleFace' ? 4 : name === 'probePlatesChain' ? 2 : 1;
        expect(c.mismatches, `${name}/${bake}: a zero bake is not the expectation`).toBe(expectedMismatches);
        expect(c.ok, `${name}/${bake}`).toBe(false);
      }
      if (name === 'probeSingleFace') {
        expect(bakes.topFace!.solidAngle).toBeCloseTo((2 * Math.PI) / 3, 4);
        expect(bakes.topFace!.meanWant).toHaveLength(9);
      }
    }, 60_000); // executes the self-check: its quadratures take seconds against the stub
  }

  it('the fixture part walks the demo fixture: the floor regions, and the probes by where they sit', async () => {
    // The autorun leaves its result on the page; a stub result of the real
    // fixture scene stands in for it. It lights nothing, so every texel counts
    // as dark — but the regions must be found (a read of the image object
    // instead of its data once made every region come back with 0 texels).
    const bake = stubBake();
    const fixture = await bake(fixtureScene(), { quality: 'low' });
    if (!fixture.ok) throw new Error('stub fixture bake failed');
    const report = await runSelfCheck(bake, undefined, undefined, fixture);
    {
      const fixtureReport = report.fixture as Record<string, unknown>;
      expect(Object.keys(fixtureReport).sort()).toEqual(
        [
          'atlas', 'centre', 'ceiling', 'indirect', 'nearGreen', 'nearRed', 'probes', 'rayCount', 'slices',
          'sweepDirect0', 'sweepDirect1', 'sweepTotal0', 'sweepTotal1',
        ].sort(),
      );
      expect(fixtureReport.atlas).toEqual([1024, 512]);
      expect(fixtureReport.slices).toBe(2);
      expect(fixtureReport.rayCount).toBe(32);
      for (const name of ['nearRed', 'centre', 'nearGreen', 'ceiling'] as const) {
        const region = fixtureReport[name] as { texels: number; dark: number; meanIndirect: number[] };
        expect(region.texels, `${name}: texels in the region`).toBeGreaterThan(1000);
        expect(region.dark, `${name}: nothing lit by the stub`).toBe(region.texels);
        expect(region.meanIndirect).toEqual([0, 0, 0]);
      }
      // The subdiv-8 lattice of 406 probes, by where they sit (its huggers
      // are 0.01/√2 ≈ 0.007071 behind every surface, and it is asymmetric:
      // x runs from −2.007 to +2.38, so that far column is 0.38 clear of the
      // wall). Within twice the ray bias (0.02) of the room's air — a path
      // skips a wall that close: the 84 beside the walls on its four levels
      // and 63 below the floor. Clear of it: the 72 above the ceiling, the 36
      // of the far column on its levels and its 9 below the floor — 117.
      // 126 in the room's air, 16 in the boxes. (Nothing outside is asked to
      // be black: see the harness.)
      const probes = fixtureReport.probes as Record<string, number>;
      expect(probes).toMatchObject({
        count: 406,
        inside: 126,
        insideDark: 126,
        solid: 16,
        solidLargest: 0,
        outsideClear: 117,
        clearLargest: 0,
        outsideNear: 147,
        nearLargest: 0,
        nonFinite: 0,
        roomMedian: 0,
        redSideR: 0,
        redSideG: 0,
        greenSideG: 0,
        greenSideR: 0,
        rayCount: 64,
        bias: 0.01,
      });
      expect(probes.reach).toBeCloseTo(0.02002, 10);
    }
    // Without a result on the page the fixture part says so instead.
    const skipped = await runSelfCheck(bake);
    expect(skipped.fixture).toEqual({ skipped: expect.stringMatching(/no autorun result/) });
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('ray origins are read from the G-buffer (§9.8), not derived from the uv mapping', async () => {
    // Every texel of the stub's G-buffer sits at one point: each scene's
    // expectations must be evaluated exactly there. litWall's depends on the
    // distance to the wall, so the mean wanted value moves with the origin.
    const litWall = (await sceneDefs()).LIGHTMAP_SCENES.litWall!;
    const means: string[] = [];
    for (const origin of [
      [0, 0, 0],
      [5, 0, 3],
      [-20, 0, 12],
    ] as const) {
      const report = await runSelfCheck(stubBake([...origin]));
      const lightmap = (report.scenes as Record<string, { lightmap: Record<string, unknown> }>)['litWall:singleChunk']!.lightmap;
      // checked stays the 13 × 13 texels whose uv sample lies inside the chart.
      expect(lightmap.checked).toBe(TEXELS);
      const want = (litWall.expected(1)(origin) as { want: number[] }).want;
      expect(lightmap.meanWant).toEqual(want.map((x) => +x.toFixed(5)));
      means.push(JSON.stringify(lightmap.meanWant));
    }
    // Three origins, three different references.
    expect(new Set(means).size).toBe(3);
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('a G-buffer laid out differently from the lightmap is reported, never compared texel by texel', async () => {
    const inner = stubBake();
    const moved: Stub = async (scene, options) => {
      const result = await inner(scene, options);
      // The same meshes, in shifted slots — the texels would not correspond.
      return result.ok ? { ...result, meshRects: result.meshRects.map((r) => ({ ...r, offset: [r.offset[0] + 1 / result.atlasSize[0], r.offset[1]] })) } : result;
    };
    const report = await runSelfCheck(inner, undefined, moved);
    const scenes = report.scenes as Record<string, Record<string, unknown>>;
    for (const name of LIGHTMAP_SCENES.filter((n) => n !== 'zeroBounces')) {
      expect(scenes[name]!.ok, name).toBe(false);
      expect(scenes[name]!.error, name).toContain('laid the atlas out differently');
      expect(scenes[name]!.lightmap, name).toBeUndefined();
    }
    // zeroBounces and the probe scenes never need the G-buffer.
    expect(scenes.zeroBounces).toEqual({ ok: true, unequalLit: 0, lit: expect.any(Number) });
    for (const name of PROBE_SCENES) expect(scenes[name]!.error, name).toBeUndefined();

    // A G-buffer bake that fails outright is reported as such.
    const failing = await runSelfCheck(inner, undefined, async () => ({ ok: false, error: 'noMeshes' }));
    for (const name of ['emissivePanel', 'litWall:singleChunk']) {
      expect((failing.scenes as Record<string, Record<string, unknown>>)[name]).toMatchObject({ ok: false, error: 'noMeshes' });
    }
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('listens for uncaptured GPU errors while the micro-scenes bake and reports every one', async () => {
    const g = globalThis as unknown as { window?: unknown };
    let listener: ((event: { error: Error }) => void) | null = null;
    const listeners = { count: 0 };
    const device = {
      addEventListener: (type: string, fn: (event: { error: Error }) => void) => {
        if (type === 'uncapturederror') listener = fn;
        listeners.count++;
      },
      removeEventListener: () => {
        listener = null;
        listeners.count--;
      },
    };
    const inner = stubBake();
    let fired = 0;
    const firing: Stub = async (scene, options) => {
      // One error per bake, raised outside any driver error scope.
      fired++;
      listener?.({ error: new Error(`out of memory #${fired}\n    while allocating [Buffer "x"]`) });
      return inner(scene, options);
    };
    const previous = g.window;
    const hook: Record<string, unknown> = { BakeScene, bakeIndirectLight: firing, bakeGBuffer: inner, f16ToF32, getDevice: () => device };
    g.window = { __lightmapperDebug: hook };
    try {
      const report = JSON.parse(await evaluateSelfCheck()) as Record<string, unknown>;
      // 16 lightmap bakes (litWall × 4, envBands × 2, envChunked × 3,
      // shLightmaps × 2, the rest once), zeroBounces included, and 11 probe
      // bakes (the plates chain bakes four times, the wall quirk twice). The
      // G-buffer bakes go through the plain stub and never fire.
      expect(fired).toBe(27);
      expect(report.gpuErrors).toEqual(Array.from({ length: fired }, (_, i) => `out of memory #${i + 1}`));
      expect(listeners.count).toBe(0);
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('reports a scene whose bake throws instead of failing the whole run', async () => {
    const report = await runSelfCheck(async () => {
      throw new Error('device lost');
    });
    const scenes = report.scenes as Record<string, { error?: string }>;
    for (const name of [...LIGHTMAP_SCENES, ...PROBE_SCENES]) {
      expect(scenes[name]!.error, name).toContain('device lost');
    }
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub

  it('fails loudly when the page has no debug hook', async () => {
    const g = globalThis as unknown as { window?: unknown };
    const previous = g.window;
    g.window = {};
    try {
      expect(JSON.parse(await evaluateSelfCheck())).toEqual({ error: expect.stringContaining('no debug hook') });
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }, 60_000); // executes the self-check: its quadratures take seconds against the stub
});
