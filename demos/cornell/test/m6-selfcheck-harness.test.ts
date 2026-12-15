import { describe, expect, it } from 'vitest';
import selfCheckSource from '../../../tools/selfcheck/m6-demo.js?raw';
import { blitMeshesIntoAtlas, createAccelerationStructures, type BakeScene, type MeshRect } from '@lightmapper/core';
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
 * What this pins: the pixel semantics (left/right wall tint, ceiling
 * brightness, the dynamic sphere's changing pixels landing near its
 * projected position), the timings verdict, and — against the real loader,
 * exporter and data plane — that the round trip the check compares really
 * is byte-identical, so a failing check on the box means the page's own
 * copy of them (or the worker, or the GPU) is what differs.
 */

interface Helpers {
  regionStats: (pixels: Uint8Array, width: number, x0: number, y0: number, x1: number, y1: number) => { r: number; g: number; b: number; lum: number; count: number };
  region: (pixels: Uint8Array, width: number, height: number, fx0: number, fy0: number, fx1: number, fy1: number) => { r: number; g: number; b: number; lum: number; count: number };
  viewerVerdict: (
    frames: { lit: { width: number; height: number; pixels: Uint8Array }; noDynamic: { width: number; height: number; pixels: Uint8Array } },
    center: { x: number; y: number; reach: number } | null,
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

/** A synthetic viewer frame: red wall left, green wall right, lit ceiling, lit floor. */
function frame(width: number, height: number, sphere: { x: number; y: number; radius: number } | null, litSphere: boolean): Uint8Array {
  const pixels = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const fx = x / width;
      const fy = y / height;
      let r = 40;
      let g = 40;
      let b = 40;
      if (fx < 0.2) {
        r = 180; g = 70; b = 60; // red wall
      } else if (fx > 0.8) {
        r = 60; g = 150; b = 60; // green wall
      } else if (fy < 0.15) {
        r = 200; g = 190; b = 170; // ceiling, close to the lamp
      } else if (fy > 0.85) {
        r = 110; g = 100; b = 90; // floor
      } else {
        r = 120; g = 110; b = 100; // back wall
      }
      if (sphere !== null && Math.hypot(x - sphere.x, y - sphere.y) <= sphere.radius) {
        r = g = b = litSphere ? 150 : 4;
      }
      pixels[i] = r;
      pixels[i + 1] = g;
      pixels[i + 2] = b;
      pixels[i + 3] = 255;
    }
  }
  return pixels;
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
    const width = 200;
    const height = 120;
    const center = { x: 100, y: 70, reach: 30 };
    const lit = { width, height, pixels: frame(width, height, { x: center.x, y: center.y, radius: 20 }, true) };
    const noDynamic = { width, height, pixels: frame(width, height, null, true) };
    const verdict = helpers().viewerVerdict({ lit, noDynamic }, center);
    expect(verdict.fail).toEqual([]);
    expect(verdict.ok).toBe(true);
    expect(verdict.changed).toBeGreaterThan(400);
    expect(verdict.changedNearSphere).toBe(verdict.changed);
  });

  it('fails the ways it should: dark camera, swapped walls, a black sphere, a sphere elsewhere', () => {
    const width = 200;
    const height = 120;
    const center = { x: 100, y: 70, reach: 30 };
    const dark = new Uint8Array(width * height * 4);
    expect(helpers().viewerVerdict({ lit: { width, height, pixels: dark }, noDynamic: { width, height, pixels: dark } }, center).fail.join(' ')).toMatch(
      /nearly black/,
    );

    // Swapped walls: the left is green, the right red.
    const swapped = frame(width, height, null, true);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        if (x / width < 0.2) swapped.set([60, 150, 60, 255], i);
        if (x / width > 0.8) swapped.set([180, 70, 60, 255], i);
      }
    }
    const swappedVerdict = helpers().viewerVerdict({ lit: { width, height, pixels: swapped }, noDynamic: { width, height, pixels: swapped } }, center);
    expect(swappedVerdict.ok).toBe(false);
    expect(swappedVerdict.fail.join(' ')).toMatch(/not the red wall/);

    // A black sphere: the pixels change, but they are unlit.
    const blackLit = { width, height, pixels: frame(width, height, { x: center.x, y: center.y, radius: 20 }, false) };
    const blackVerdict = helpers().viewerVerdict({ lit: blackLit, noDynamic: { width, height, pixels: frame(width, height, null, true) } }, center);
    expect(blackVerdict.fail.join(' ')).toMatch(/black|sphere/);

    // The sphere drawn far from where it was projected.
    const elsewhere = { width, height, pixels: frame(width, height, { x: 20, y: 100, radius: 12 }, true) };
    const elsewhereVerdict = helpers().viewerVerdict(
      { lit: elsewhere, noDynamic: { width, height, pixels: frame(width, height, null, true) } },
      center,
    );
    expect(elsewhereVerdict.ok).toBe(false);
    expect(elsewhereVerdict.changedNearSphere).toBeLessThan(elsewhereVerdict.changed);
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
    const b = new Uint8Array([1, 2, 4]);
    expect(helpers().fnv1a(a)).toBe(helpers().fnv1a(new Uint8Array([1, 2, 3])));
    expect(helpers().fnv1a(a)).not.toBe(helpers().fnv1a(b));
    expect(helpers().fnv1a(a)).toMatch(/^[0-9a-f]{8}$/);
  });
});

describe('the M6 self-check against a stub page', () => {
  /** The exported GLB's unwrapped variant must be usable by the stub's buildScene. */
  it('passes a stub page whose frames and scenes come from the real exporter and loader', async () => {
    // The frames the check asks for are 480 × 270 (its `renderPixels` requests); the
    // sphere is drawn where the check will project it, at that size.
    const width = 480;
    const height = 270;
    const orbit = orbitView(DEFAULT_ORBIT, width / height);
    const center = projectToPixel(orbit.viewProj, [0.0, 0.55, 0.65], width, height);
    const sphere = { x: center.x, y: center.y, radius: 20 };
    const lit = { width, height, pixels: frame(width, height, sphere, true) };
    const noDynamic = { width, height, pixels: frame(width, height, null, true) };
    const albedo = { width, height, pixels: frame(width, height, null, true) };
    // The albedo view must differ from the lit view: darken the walls.
    for (let i = 0; i < albedo.pixels.length; i += 4) {
      albedo.pixels[i] = Math.round(albedo.pixels[i]! * 0.5);
    }
    const unwrapped = await loadGltf(sceneToGlb(fixtureScene(), { includeLights: false, includeUv2: false }), { lightmapUv: 'auto', texelSize: 0.2 });


    const m6 = {
      summary: () => ({
        kind: 'procedural',
        label: 'Cornell box — procedural',
        atlasSize: [512, 512] as [number, number],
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
      expect((report.viewer as { ok: boolean }).ok).toBe(true);
      const trip = report.roundTrip as { ok: boolean; uv2Identical: boolean; unwrapped: { triangles: number; uv2: boolean } };
      // The stub's "gltf-uv2" scene is the plain fixture — identical, as on the page.
      expect(trip.uv2Identical).toBe(true);
      expect(trip.unwrapped.uv2).toBe(true);
      expect(trip.unwrapped.triangles).toBeGreaterThan(0);
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  }, 60_000);
});
