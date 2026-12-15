import { describe, expect, it } from 'vitest';
import selfCheckSource from '../../../tools/selfcheck/m6-demo.js?raw';
import { blitMeshesIntoAtlas, createAccelerationStructures } from '@lightmapper/core';
import { loadGltf } from '@lightmapper/io';
import { fixtureScene } from '../src/fixture.js';
import { copyLights, sceneToGlb } from '../src/gltf-export.js';
import { DEFAULT_ORBIT, orbitView, projectToPixel } from '../src/viewer/math.js';

/**
 * `tools/selfcheck/m6-demo.js` is the analytic self-check that
 * `tools/verify-demo-remote.py --stage m6` evaluates inside the demo page on
 * the software-WebGPU verification box — a fifteen-minute round trip. It
 * cannot run in CI (it needs the page's bake and viewer), but its *verdict
 * logic* can: the reference functions are exposed on
 * `globalThis.__lightmapperM6Selfcheck` the moment the script is evaluated,
 * and the whole script can be executed here against a stub page whose
 * viewer frames are synthetic images that satisfy (or violate) the checks.
 *
 * What this pins: the pixel semantics (the wall tints and the ceiling/floor
 * sample the projected world points, the dynamic sphere's changed pixels
 * land near its projection and are lit), the timings verdict, and — against
 * the real loader, exporter and data plane — that the round trip the check
 * compares really is byte-identical, so a failing check on the box means the
 * page's own copy of them (or the worker, or the GPU) is what differs.
 */

interface Sample {
  x: number;
  y: number;
  w: number;
  reach?: number;
}

interface Samples {
  leftWall: Sample | null;
  rightWall: Sample | null;
  ceiling: Sample | null;
  floor: Sample | null;
  sphere: Sample | null;
}

interface Helpers {
  regionStats: (pixels: Uint8Array, width: number, x0: number, y0: number, x1: number, y1: number) => { r: number; g: number; b: number; lum: number; count: number };
  viewerVerdict: (
    frames: { lit: { width: number; height: number; pixels: Uint8Array }; noDynamic: { width: number; height: number; pixels: Uint8Array } },
    samples: Samples,
  ) => { ok: boolean; fail: string[]; changed: number; changedNearSphere: number; [key: string]: unknown };
  fnv1a: (bytes: Uint8Array) => string;
  timingsVerdict: (timings: Array<{ stage: string; seconds: number }>, total: number) => { ok: boolean; fail: string[] };
}

function helpers(): Helpers {
  const g = globalThis as unknown as { __lightmapperM6Selfcheck?: Helpers; window?: unknown };
  if (g.__lightmapperM6Selfcheck === undefined) {
    const previous = g.window;
    g.window = {};
    try {
      void eval(selfCheckSource).catch(() => undefined);
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }
  const h = g.__lightmapperM6Selfcheck;
  if (h === undefined) throw new Error('the self-check did not expose its reference math');
  return h;
}

/** A synthetic 200×120 frame with the colors a correct viewer shows at the sample points. */
function syntheticFrame(sphere: { x: number; y: number; radius: number } | null, litSphere: boolean): { width: number; height: number; pixels: Uint8Array } {
  const width = 200;
  const height = 120;
  const pixels = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const fx = x / width;
      const fy = y / height;
      let rgb = [120, 110, 100];
      if (fx < 0.035 && fy < 0.07) rgb = [27, 28, 32]; // background outside the room's opening
      else if (fx < 0.2) rgb = [190, 70, 60]; // red wall, left
      else if (fx > 0.8) rgb = [60, 150, 60]; // green wall, right
      else if (fy < 0.15) rgb = [210, 200, 180]; // ceiling, close to the lamp
      else if (fy > 0.85) rgb = [110, 100, 90]; // floor
      pixels.set([...rgb, 255], i);
    }
  }
  if (sphere !== null) {
    const value = litSphere ? 150 : 4;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (Math.hypot(x - sphere.x, y - sphere.y) <= sphere.radius) {
          pixels.set([value, value, value, 255], (y * width + x) * 4);
        }
      }
    }
  }
  return { width, height, pixels };
}

/** Samples inside the synthetic frame's bands; the sphere at its centre. */
function syntheticSamples(sphere: { x: number; y: number; reach: number } | null): Samples {
  return {
    leftWall: { x: 20, y: 60, w: 1 },
    rightWall: { x: 180, y: 60, w: 1 },
    ceiling: { x: 100, y: 8, w: 1 },
    floor: { x: 100, y: 112, w: 1 },
    sphere: sphere === null ? null : { ...sphere, w: 1 },
  };
}

describe('the M6 self-check’s reference math', () => {
  it('regionStats averages a rectangle in the frame’s own coordinates', () => {
    const pixels = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
    const left = helpers().regionStats(pixels, 2, 0, 0, 1, 1);
    expect(left).toEqual({ r: 255, g: 0, b: 0, lum: expect.closeTo(54.213, 3), count: 1 });
    const all = helpers().regionStats(pixels, 2, 0, 0, 2, 2);
    expect(all.count).toBe(4);
    expect(all.r).toBeCloseTo(127.5, 6);
  });

  it('passes a frame where the walls, the ceiling and a lit sphere are where they should be', () => {
    const center = { x: 100, y: 70, reach: 24 };
    const verdict = helpers().viewerVerdict(
      { lit: syntheticFrame({ x: 100, y: 70, radius: 10 }, true), noDynamic: syntheticFrame(null, true) },
      syntheticSamples(center),
    );
    expect(verdict.fail).toEqual([]);
    expect(verdict.ok).toBe(true);
    expect(verdict.changed).toBeGreaterThan(120);
    expect(verdict.changedNearSphere).toBe(verdict.changed);
  });

  it('fails the ways it should: dark camera, swapped walls, a black sphere, a sphere elsewhere, a point behind the camera', () => {
    const samples = syntheticSamples({ x: 100, y: 70, reach: 24 });
    const dark = { width: 200, height: 120, pixels: new Uint8Array(200 * 120 * 4) };
    expect(helpers().viewerVerdict({ lit: dark, noDynamic: dark }, samples).fail.join(' ')).toMatch(/nearly black/);

    // Swapped walls: the left is green, the right red.
    const swapped = syntheticFrame(null, true);
    for (let y = 0; y < 120; y++) {
      for (let x = 0; x < 200; x++) {
        const i = (y * 200 + x) * 4;
        if (x / 200 < 0.2) swapped.pixels.set([60, 150, 60, 255], i);
        if (x / 200 > 0.8) swapped.pixels.set([190, 70, 60, 255], i);
      }
    }
    const swappedVerdict = helpers().viewerVerdict({ lit: swapped, noDynamic: swapped }, samples);
    expect(swappedVerdict.ok).toBe(false);
    expect(swappedVerdict.fail.join(' ')).toMatch(/not red/);

    // A black sphere: the pixels change, but they are unlit.
    const blackVerdict = helpers().viewerVerdict(
      { lit: syntheticFrame({ x: 100, y: 70, radius: 10 }, false), noDynamic: syntheticFrame(null, true) },
      samples,
    );
    expect(blackVerdict.fail.join(' ')).toMatch(/black/);

    // The sphere drawn far from where it was projected.
    const elsewhere = helpers().viewerVerdict(
      { lit: syntheticFrame({ x: 20, y: 100, radius: 10 }, true), noDynamic: syntheticFrame(null, true) },
      samples,
    );
    expect(elsewhere.ok).toBe(false);
    expect(elsewhere.changedNearSphere).toBeLessThan(elsewhere.changed);

    // A sample behind the camera (w ≤ 0) has no pixels and fails.
    const behind = helpers().viewerVerdict(
      { lit: syntheticFrame(null, true), noDynamic: syntheticFrame(null, true) },
      { ...samples, leftWall: { x: 0, y: 0, w: -1 } },
    );
    expect(behind.fail.join(' ')).toMatch(/did not project in front of the camera/);
  });

  it('the timings must cover the pipeline and add up', () => {
    const rows = [
      { stage: 'Plot direct lighting', seconds: 4 },
      { stage: 'Integrate indirect lighting', seconds: 8 },
      { stage: 'Baking light probes', seconds: 2 },
      { stage: 'Denoising', seconds: 3 },
      { stage: 'Retrieving textures', seconds: 1 },
    ];
    expect(helpers().timingsVerdict(rows, 18).ok).toBe(true);
    expect(helpers().timingsVerdict(rows.slice(0, 2), 18).fail.join(' ')).toMatch(/only 2 stage rows/);
    expect(helpers().timingsVerdict(rows.filter((r) => r.stage !== 'Baking light probes'), 18).fail.join(' ')).toMatch(/Baking light probes/);
    expect(helpers().timingsVerdict(rows.map((r) => ({ ...r, seconds: 300 })), 18).fail.join(' ')).toMatch(/more than the total/);
  });

  it('fnv1a is stable and distinguishes single-byte changes', () => {
    const a = new Uint8Array([1, 2, 3]);
    expect(helpers().fnv1a(a)).toBe(helpers().fnv1a(new Uint8Array([1, 2, 3])));
    expect(helpers().fnv1a(a)).not.toBe(helpers().fnv1a(new Uint8Array([1, 2, 4])));
    expect(helpers().fnv1a(a)).toMatch(/^[0-9a-f]{8}$/);
  });
});

describe('the M6 self-check against a stub page', () => {
  it('passes a stub page whose frames and scenes come from the real exporter and loader', async () => {
    // The frames the check asks for are 480 × 270; paint the room's colours
    // where the check will project the world points, and the sphere where it
    // will project the dynamic object.
    const width = 480;
    const height = 270;
    const orbit = orbitView(DEFAULT_ORBIT, width / height);
    const at = (point: [number, number, number]): { x: number; y: number } => projectToPixel(orbit.viewProj, point, width, height);
    const project = (x: number, y: number, rgb: number[], pixels: Uint8Array): void => {
      for (let dy = -6; dy <= 6; dy++) {
        for (let dx = -6; dx <= 6; dx++) {
          const px = Math.round(x) + dx;
          const py = Math.round(y) + dy;
          if (px >= 0 && px < width && py >= 0 && py < height) pixels.set([...rgb, 255], (py * width + px) * 4);
        }
      }
    };
    const makeFrame = (sphere: boolean): { width: number; height: number; pixels: Uint8Array } => {
      const pixels = new Uint8Array(width * height * 4);
      for (let i = 0; i < pixels.length; i += 4) pixels.set([120, 110, 100, 255], i);
      const left = at([-1.99, 2.2, 1.0]);
      const right = at([1.99, 2.2, 0.0]);
      const ceiling = at([0, 2.99, 1.5]);
      const floor = at([0, 0.01, -1.0]);
      project(left.x, left.y, [254, 179, 139], pixels);
      project(right.x, right.y, [206, 251, 180], pixels);
      project(ceiling.x, ceiling.y, [250, 249, 246], pixels);
      project(floor.x, floor.y, [229, 225, 219], pixels);
      if (sphere) {
        const center = at([0, 0.55, 0.65]);
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            if (Math.hypot(x - center.x, y - center.y) <= 14) pixels.set([232, 227, 222, 255], (y * width + x) * 4);
          }
        }
      }
      return { width, height, pixels };
    };
    const lit = makeFrame(true);
    const noDynamic = makeFrame(false);
    const albedo = { width, height, pixels: new Uint8Array(lit.pixels) };
    for (let i = 0; i < albedo.pixels.length; i += 4) albedo.pixels[i] = Math.round(albedo.pixels[i]! * 0.5);

    const unwrapped = await loadGltf(sceneToGlb(fixtureScene(), { includeLights: false, includeUv2: false }), { lightmapUv: 'auto', texelSize: 0.2 });
    const m6 = {
      summary: () => ({
        kind: 'procedural',
        label: 'Cornell box — procedural',
        atlasSize: [1024, 512] as [number, number],
        atlasSlices: 2,
        rayCount: 32,
        probeRayCount: 64,
        probeCount: 406,
        warnings: [],
        totalSeconds: 18,
        timings: [
          { stage: 'Determining optimal atlas size', at: 0, seconds: 0.1 },
          { stage: 'Plot direct lighting', at: 0.1, seconds: 4 },
          { stage: 'Integrate indirect lighting', at: 4.1, seconds: 8 },
          { stage: 'Baking light probes', at: 12.1, seconds: 2 },
          { stage: 'Denoising', at: 14.1, seconds: 3 },
          { stage: 'Retrieving textures', at: 17.1, seconds: 0.9 },
        ],
      }),
      cameraState: () => ({ ...DEFAULT_ORBIT }),
      renderPixels: async (options: { frame?: { dynamic?: boolean; unlit?: boolean } }) => {
        const frameOptions = options.frame ?? {};
        if (frameOptions.unlit === true) return albedo;
        if (frameOptions.dynamic === false) return noDynamic;
        return lit;
      },
      buildScene: async (kind: string) => {
        // "gltf-uv2" stands in with the fixture itself (as the page's GLB round trip must make it);
        // "gltf-unwrap" is the real unwrapped scene.
        if (kind === 'gltf-uv2') return { scene: fixtureScene(), notes: [] };
        return { scene: unwrapped.scene, notes: ['unwrapped'] };
      },
    };
    const g = globalThis as unknown as { window?: unknown };
    const previous = g.window;
    g.window = {
      __lightmapperDebug: {
        m6,
        getDevice: () => null,
        fixtureScene,
        sceneToGlb,
        loadGltf,
        copyLights,
        blitMeshesIntoAtlas,
        createAccelerationStructures,
        orbitView,
        projectToPixel,
        DEFAULT_ORBIT,
      },
    };
    try {
      const indirectEval = eval as (source: string) => Promise<string>;
      const report = JSON.parse(await indirectEval(selfCheckSource)) as Record<string, unknown>;
      expect(report.error).toBeUndefined();
      expect((report.page as { slices: number }).slices).toBe(2);
      expect((report.viewer as { ok: boolean; fail: string[] }).fail).toEqual([]);
      expect((report.viewer as { ok: boolean }).ok).toBe(true);
      const trip = report.roundTrip as { ok: boolean; uv2Identical: boolean; unwrapped: { triangles: number; uv2: boolean } };
      expect(trip.uv2Identical).toBe(true);
      expect(trip.unwrapped.uv2).toBe(true);
      expect(trip.unwrapped.triangles).toBeGreaterThan(0);
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }, 60_000);
});
