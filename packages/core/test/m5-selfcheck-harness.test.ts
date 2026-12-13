import { describe, expect, it } from 'vitest';
import selfCheckSource from '../../../tools/selfcheck/m5-finishing-passes.js?raw';
import { BakeScene, blitMeshesIntoAtlas, createAccelerationStructures, f16ToF32, f32ToF16 } from '../src/index.js';

/**
 * `tools/selfcheck/m5-finishing-passes.js` is the analytic self-check that
 * `tools/verify-demo-remote.py --stage m5` evaluates inside the demo page on
 * the software-WebGPU verification box — a minute per `--scenes-only` round
 * trip, far longer with the fixture. It cannot run in CI (it needs a GPU),
 * but it CAN be executed here against a stub bake: one that computes the
 * finishing passes with the check's own reference models over a synthetic
 * lightmap and a G-buffer rasterized on the CPU. A perfect device would
 * produce exactly what that stub produces, so every micro-scene check must
 * pass against it — which pins the harness's plumbing (layouts, atlas
 * indexing, G-buffer accessors, reports) in seconds instead of after a
 * remote run, and proves that a failing check on the box means the GPU.
 *
 * The reference models themselves are pinned against hand-computed cases,
 * and the seam list the blend model assumes — four seams, their order, which
 * edge is `a` — against the port's own seam detection.
 */

type Corner = { world: number[]; atlas: number[] };
type Cell = { corners: Corner[] };
interface Seam {
  a: number[][];
  b: number[][];
  cells?: number[];
}
interface Chart {
  rect: number;
  u0: number;
  u1: number;
  v0: number;
  v1: number;
}

interface Accessors {
  W: number;
  H: number;
  normal: (x: number, y: number) => number[];
  occlusion: (x: number, y: number) => number;
  position: (x: number, y: number) => number[];
}

interface Helpers {
  f16Word: (x: number) => number;
  wordToF32: (word: number) => number;
  f16: (x: number) => number;
  ulp16: (x: number) => number;
  dilateAtlas: (words: Uint16Array, width: number, height: number, supersamplingFactor?: number) => { words: Uint16Array; from: Int32Array };
  lineFragments: (p0: number[], p1: number[], s0: number[], s1: number[]) => Array<{ x: number; y: number; sx: number; sy: number }> | null;
  bilinear: (words: Uint16Array, width: number, height: number, sx: number, sy: number) => number[];
  simulateSeamBlend: (
    light: Uint16Array,
    width: number,
    height: number,
    mask: Uint8Array,
    seams: Seam[],
    debug?: boolean,
  ) => { words: Uint16Array; touched: Uint8Array; magenta: Uint8Array; inapplicable: number };
  jnlmTexel: (
    x: number,
    y: number,
    layer: number,
    sliceBase: number,
    isDirectional: boolean,
    strength: number,
    range: number,
    rgb: (x: number, y: number, layer: number) => number[],
    albedo: (x: number, y: number) => number[],
    normal: (x: number, y: number) => number[],
    occlusion: (x: number, y: number) => number,
  ) => { rgb: number[]; empty: boolean };
  slabFloorScene: (dynamicLight: number, BakeScene: new () => BakeScene) => BakeScene;
  blockScene: (BakeScene: new () => BakeScene) => { scene: BakeScene; cells: Cell[] };
  seamsOfCells: (cells: Cell[]) => Seam[];
  fillMask: (result: unknown, slice: number, charts: Chart[]) => Uint8Array;
  blockCharts: (cells: Cell[]) => Chart[];
  boxCharts: () => Chart[];
  fixtureCheck: (r: unknown) => Record<string, unknown>;
  albedoAtlasOf: (result: unknown, images: Array<{ width: number; height: number; data: Uint8Array }>) => (slice: number) => (x: number, y: number) => number[];
  gbufferAccessors: (gbuffer: unknown, slice: number) => Accessors;
  modeledFinishing: (result: unknown, gbuffer: unknown, images: unknown[], denoise: { strength: number; range: number }, shLayers: number) => Image16[];
  DILATE_DIRECTIONS: number[][];
  BLEND_SEAMS_UV_OFFSETS: number[][];
  ULP_TOL: number;
  REL_TOL: number;
  SLAB: { cx: number; cy: number; cz: number; hx: number; hy: number; hz: number };
  SLAB_CELLS: Array<{ u0: number; u1: number; v0: number; v1: number }>;
  FLOOR_CHART: { u0: number; u1: number; v0: number; v1: number };
  BLOCK: { cols: number[][]; rows: number[][]; y: number };
}

/**
 * The pure reference math and scene builders the self-check exposes.
 * Evaluating the script sets them synchronously (before its first await),
 * whatever the page provides — so no bake or hook is needed to get at them.
 */
function helpers(): Helpers {
  const g = globalThis as unknown as { __lightmapperM5Selfcheck?: Partial<Helpers>; window?: unknown };
  if (g.__lightmapperM5Selfcheck === undefined) {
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
  const h = g.__lightmapperM5Selfcheck;
  if (h === undefined) throw new Error('the self-check did not expose its reference math');
  return h as Helpers;
}

/** Evaluate the self-check exactly the way CDP's `Runtime.evaluate` does — as a script whose completion value is the promise it returns. */
function evaluateSelfCheck(): Promise<string> {
  const indirectEval = eval as (source: string) => Promise<string>;
  return indirectEval(selfCheckSource);
}

/* ------------------------------------------------------------------ */
/* The model-consistent stub                                           */
/* ------------------------------------------------------------------ */

type Image16 = { width: number; height: number; data: Uint16Array<ArrayBufferLike> };
type Image32 = { width: number; height: number; data: Float32Array<ArrayBufferLike> };
type Rect = { slice: number; offset: [number, number]; scale: [number, number] };
type Layout = { ok: true; atlasSize: [number, number]; atlasSlices: number; slots: Array<{ slice: number; offset: [number, number] }> };
type Denoise = { strength: number; range: number };
type BakeOptions = { denoise?: Denoise | null; bakeShadowmask?: boolean; blendSeamsDebug?: boolean; bakeDirectionalSH?: boolean };
type LightmapResult = {
  ok: true;
  atlasSize: [number, number];
  atlasSlices: number;
  meshRects: Rect[];
  rawLightmap: Image16[];
  lightmap: Image16[];
  shadowmasks: Array<{ width: number; height: number; data: Uint8Array<ArrayBuffer> }> | null;
  warnings: string[];
  destroy: () => void;
};
type GBufferResult = { ok: true; atlasSize: [number, number]; atlasSlices: number; meshRects: Rect[]; position: Image32[]; unocclude: Image32[]; normal: Image16[]; destroy: () => void };

const boxFaces = (c: number[], hx: number, hy: number, hz: number): number[][][] => {
  const [cx, cy, cz] = c;
  return [
    [[cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz]],
    [[cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz]],
    [[cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz]],
    [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]],
    [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]],
    [[cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz]],
  ];
};
const FACE_NORMALS = [
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
];

/** One chart of a mesh's lightmap image: its rectangle in image texels, the world quad it maps (p00, p10, p11, p01) and the face normal. */
interface WorldChart extends Chart {
  corners: number[][];
  normal: number[];
}

/** The charts of the slab scene: the floor and the slab's six faces. */
function slabCharts(h: Helpers): WorldChart[] {
  const [W, H] = [48, 32];
  const { cx, cy, cz, hx, hy, hz } = h.SLAB;
  const f = h.FLOOR_CHART;
  return [
    { rect: 0, u0: f.u0 * W, u1: f.u1 * W, v0: f.v0 * H, v1: f.v1 * H, corners: [[-0.5, 0.03, 1.5], [1.5, 0.03, 1.5], [1.5, 0.03, -0.5], [-0.5, 0.03, -0.5]], normal: [0, 1, 0] },
    ...boxFaces([cx, cy, cz], hx, hy, hz).map((face, i): WorldChart => {
      const c = h.SLAB_CELLS[i]!;
      return { rect: 0, u0: c.u0 * W, u1: c.u1 * W, v0: c.v0 * H, v1: c.v1 * H, corners: face, normal: FACE_NORMALS[i]! };
    }),
  ];
}

/** The charts of the block scene: its four cells and the far box's six faces. */
function blockChartsOf(h: Helpers, cells: Cell[]): WorldChart[] {
  void h;
  return [
    ...cells.map(
      (cell): WorldChart => ({
        rect: 0,
        u0: cell.corners[0]!.atlas[0]!,
        u1: cell.corners[1]!.atlas[0]!,
        v0: cell.corners[0]!.atlas[1]!,
        v1: cell.corners[3]!.atlas[1]!,
        corners: cell.corners.map((c) => c.world),
        normal: [0, 1, 0],
      }),
    ),
    ...boxFaces([2.5, 0.8, 2.5], 0.3, 0.3, 0.3).map((face, i): WorldChart => {
      const col = i % 3;
      const row = Math.floor(i / 3);
      return { rect: 1, u0: 1 + 4.5 * col, u1: 5 + 4.5 * col, v0: 1 + 7 * row, v1: 7 + 7 * row, corners: face, normal: FACE_NORMALS[i]! };
    }),
  ];
}

/** Atlas layout as the driver computes it (the padding always reserves the range: 8 with the denoiser off). */
function layoutOf(scene: BakeScene, denoise: { range: number } | null | undefined): { layout: Layout; meshes: ReturnType<BakeScene['resolveMeshes']> } {
  const meshes = scene.resolveMeshes();
  const layout = blitMeshesIntoAtlas(
    meshes.map((m) => ({ width: m.lightmapSizeHint![0], height: m.lightmapSizeHint![1] })),
    { maxTextureSize: 2048, deviceMaxTextureSize: 8192, denoiserRange: denoise ? denoise.range : 8, supersamplingFactor: 1 },
  );
  if (!layout.ok) throw new Error(`stub: atlas layout failed (${layout.error})`);
  return { layout, meshes };
}

const onQuad = (corners: number[][], tu: number, tv: number): number[] =>
  [0, 1, 2].map(
    (c) => (1 - tu) * (1 - tv) * corners[0]![c]! + tu * (1 - tv) * corners[1]![c]! + tu * tv * corners[2]![c]! + (1 - tu) * tv * corners[3]![c]!,
  );

/** A deterministic pseudo-random light in 0.4 … 0.9 per atlas texel. */
function rawLight(x: number, y: number): number {
  const v = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
  return 0.4 + 0.5 * (v - Math.floor(v));
}

/**
 * The stub bake: a CPU "rasterizer" writes each chart — and a one-texel
 * ring around it — into a G-buffer, a deterministic light is scattered over
 * every covered texel, and the finishing passes run through the check's own
 * reference models. `fault` breaks one thing, to prove the checks see it.
 */
function modelStub(
  h: Helpers,
  fault: { noShift?: boolean; blend?: number; skipSeams?: boolean } = {},
): { bakeLightmap: (scene: BakeScene, options: BakeOptions) => Promise<LightmapResult>; bakeGBuffer: (scene: BakeScene, options: { denoise?: { range: number } | null }) => Promise<GBufferResult> } {
  const blockOf = (scene: BakeScene): { cells: Cell[]; charts: WorldChart[] } => {
    const hints = scene.resolveMeshes().map((m) => m.lightmapSizeHint![0]);
    if (hints.length === 2 && hints[0] === 40) {
      const { cells } = h.blockScene(BakeScene);
      return { cells, charts: blockChartsOf(h, cells) };
    }
    return { cells: [], charts: slabCharts(h) };
  };

  const gbufferCache = new Map<BakeScene, Map<string, GBufferResult>>();
  const bakeGBuffer = async (scene: BakeScene, options: { denoise?: { range: number } | null }): Promise<GBufferResult> => {
    const key = options.denoise ? `range ${options.denoise.range}` : 'off';
    let perScene = gbufferCache.get(scene);
    if (perScene === undefined) gbufferCache.set(scene, (perScene = new Map()));
    const cached = perScene.get(key);
    if (cached) return cached;
    const { layout, meshes } = layoutOf(scene, options.denoise);
    const [W, H] = layout.atlasSize;
    const meshRects: Rect[] = layout.slots.map((slot, i) => ({
      slice: slot.slice,
      offset: [slot.offset[0] / W, slot.offset[1] / H],
      scale: [meshes[i]!.lightmapSizeHint![0] / W, meshes[i]!.lightmapSizeHint![1] / H],
    }));
    const { charts } = blockOf(scene);
    const position: Image32[] = [];
    const unocclude: Image32[] = [];
    const normal: Image16[] = [];
    for (let s = 0; s < layout.atlasSlices; s++) {
      const pos = new Float32Array(W * H * 4);
      const nrm = new Uint16Array(W * H * 4);
      for (const chart of charts) {
        const slot = layout.slots[chart.rect]!;
        if (slot.slice !== s) continue;
        for (let y = Math.max(0, Math.floor(slot.offset[1] + chart.v0) - 2); y <= Math.min(H - 1, Math.ceil(slot.offset[1] + chart.v1) + 1); y++) {
          for (let x = Math.max(0, Math.floor(slot.offset[0] + chart.u0) - 2); x <= Math.min(W - 1, Math.ceil(slot.offset[0] + chart.u1) + 1); x++) {
            const sx = x + 1 - slot.offset[0];
            const sy = y + 1 - slot.offset[1];
            // The chart and its edge-expansion ring: up to one texel beyond.
            if (sx < chart.u0 - 1 || sx > chart.u1 + 1 || sy < chart.v0 - 1 || sy > chart.v1 + 1) continue;
            const o = (y * W + x) * 4;
            if (pos[o + 3]! >= 0.5) continue; // an earlier chart (or its ring) won
            pos.set([...onQuad(chart.corners, (sx - chart.u0) / (chart.u1 - chart.u0), (sy - chart.v0) / (chart.v1 - chart.v0)), 1], o);
            nrm.set(chart.normal.map((v) => f32ToF16(v)), o);
            nrm[o + 3] = f32ToF16(1);
          }
        }
      }
      position.push({ width: W, height: H, data: pos });
      unocclude.push({ width: W, height: H, data: new Float32Array(W * H * 4) });
      normal.push({ width: W, height: H, data: nrm });
    }
    const result: GBufferResult = { ok: true, atlasSize: layout.atlasSize, atlasSlices: layout.atlasSlices, meshRects, position, unocclude, normal, destroy: () => undefined };
    perScene.set(key, result);
    return result;
  };

  const bakeLightmap = async (scene: BakeScene, options: BakeOptions): Promise<LightmapResult> => {
    const { layout, meshes } = layoutOf(scene, options.denoise);
    const [W, H] = layout.atlasSize;
    const shLayers = options.bakeDirectionalSH ? 4 : 1;
    const gbuffer = await bakeGBuffer(scene, options);
    const { cells, charts } = blockOf(scene);
    const images = meshes.map((m) => m.albedoOnUv2!);

    // The un-finished lightmap: every covered texel (ring included) carries
    // a deterministic light; with SH lightmaps four layers per slice.
    const raw: Image16[] = [];
    for (let s = 0; s < layout.atlasSlices; s++) {
      const covered = gbuffer.position[s]!.data;
      for (let i = 0; i < shLayers; i++) {
        const data = new Uint16Array(W * H * 4);
        for (let t = 0; t < W * H; t++) {
          if (covered[t * 4 + 3]! < 0.5) continue;
          const light = rawLight((t % W) + 3 * i, Math.floor(t / W));
          const factor = [1, 0.25, 0.3, 0.2, 0.4][i]!;
          data.set([light, light * 0.9, light * 0.8].map((v) => f32ToF16(factor * v + (i === 0 ? 0 : 0.1))).concat(f32ToF16(1)), t * 4);
        }
        raw.push({ width: W, height: H, data });
      }
    }
    const result: LightmapResult = {
      ok: true,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      meshRects: gbuffer.meshRects,
      rawLightmap: raw,
      lightmap: [],
      shadowmasks: null,
      warnings: [],
      destroy: () => undefined,
    };

    // The finishing passes, through the reference models.
    if (options.denoise === null || options.denoise === undefined) {
      result.lightmap = raw.map((l) => {
        const dilated = h.dilateAtlas(l.data, W, H).words;
        if (!fault.noShift) return { width: W, height: H, data: dilated };
        // A dilate without the quirk: a lit texel keeps its own light.
        const patched = Uint16Array.from(dilated);
        for (let t = 0; t < W * H; t++) {
          if (h.wordToF32(l.data[t * 4 + 3]!) > 0.5) patched.set(l.data.subarray(t * 4, t * 4 + 4), t * 4);
        }
        return { width: W, height: H, data: patched };
      });
    } else {
      result.lightmap = h.modeledFinishing(result, gbuffer, images, options.denoise, shLayers);
    }
    if (cells.length !== 0 && !fault.skipSeams) {
      // BLEND SEAMS over the block's layer, every triangle of the slice as the mask.
      const slice = result.meshRects[0]!.slice;
      const allCharts = result.meshRects[1]!.slice === slice ? [...h.blockCharts(cells), ...h.boxCharts()] : h.blockCharts(cells);
      const mask = h.fillMask(result, slice, allCharts);
      const ox = result.meshRects[0]!.offset[0] * W;
      const oy = result.meshRects[0]!.offset[1] * H;
      const seams = h.seamsOfCells(cells).map((s) => ({ a: s.a.map((p) => [p[0]! + ox, p[1]! + oy]), b: s.b.map((p) => [p[0]! + ox, p[1]! + oy]) }));
      const before = result.lightmap[slice]!.data;
      const debug = options.blendSeamsDebug === true;
      const model = h.simulateSeamBlend(before, W, H, mask, seams, debug);
      let words = model.words;
      if (fault.blend !== undefined && !debug) {
        // The same fragments, blended with the wrong factor: the model's value is
        // 0.5·source + 0.5·own, so the source is 2·model − own.
        words = Uint16Array.from(before);
        for (let t = 0; t < W * H; t++) {
          if (!model.touched[t]) continue;
          const o = t * 4;
          for (let c = 0; c < 3; c++) {
            const own = h.wordToF32(before[o + c]!);
            const source = 2 * h.wordToF32(model.words[o + c]!) - own;
            words[o + c] = h.f16Word(fault.blend * source + (1 - fault.blend) * own);
          }
        }
      }
      result.lightmap[slice] = { width: W, height: H, data: words };
    }

    // The shadowmask: what the primary kernel stores for a light straight
    // down (0 under the slab for an upward normal, 1 elsewhere), through the
    // JNLM and the dilate.
    const dynamic = scene.lights.filter((l) => l.kind === 'directional' && l.static === false).length;
    if (options.bakeShadowmask && dynamic > 0) {
      const denoise = options.denoise ?? null;
      const albedoAt = h.albedoAtlasOf(result, images);
      result.shadowmasks = [];
      for (let s = 0; s < layout.atlasSlices; s++) {
        const gb = h.gbufferAccessors(gbuffer, s);
        const stored = new Uint16Array(W * H * 4);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const n = gb.normal(x, y);
            if (Math.hypot(n[0]!, n[1]!, n[2]!) < 0.5) continue;
            const p = gb.position(x, y);
            const { cx, cz, hx, hz } = h.SLAB;
            const underSlab = p[0]! > cx - hx && p[0]! < cx + hx && p[2]! > cz - hz && p[2]! < cz + hz;
            const lit = n[1]! <= 1e-4 ? 0 : p[1]! > h.SLAB.cy ? 1 : underSlab ? 0 : 1;
            stored.set([lit, lit, lit, 1].map((v) => h.f16Word(v)), (y * W + x) * 4);
          }
        }
        let words = stored;
        if (denoise !== null) {
          const rgb = (x: number, y: number) => {
            if (x < 0 || y < 0 || x >= W || y >= H) return [0, 0, 0];
            const o = (y * W + x) * 4;
            return [0, 1, 2].map((c) => h.wordToF32(stored[o + c]!));
          };
          words = Uint16Array.from(stored);
          for (let y = 0; y < H; y++) {
            for (let x = 0; x < W; x++) {
              const r = h.jnlmTexel(x, y, 0, 0, false, denoise.strength, denoise.range, rgb, albedoAt(s), gb.normal, gb.occlusion);
              const byte = Math.round(Math.max(0, Math.min(1, r.rgb[0]!)) * 255);
              words.set([byte, byte, byte].map(() => h.f16Word(byte / 255)), (y * W + x) * 4);
            }
          }
        }
        const dilated = h.dilateAtlas(words, W, H).words;
        const data = new Uint8Array(W * H);
        for (let t = 0; t < W * H; t++) data[t] = Math.round(h.wordToF32(dilated[t * 4]!) * 255);
        result.shadowmasks.push({ width: W, height: H, data });
      }
    }
    if (options.bakeShadowmask && dynamic === 0) result.warnings = ['Shadowmask disabled: no directional light with their bake mode set to dynamic exists.'];
    if (dynamic > 1) result.warnings = [`${dynamic} directional lights detected for shadowmask baking. Only the first one will be used.`];
    return result;
  };
  return { bakeLightmap, bakeGBuffer };
}

async function runSelfCheck(stub: ReturnType<typeof modelStub>, device?: unknown, fixture?: unknown): Promise<Record<string, unknown>> {
  const g = globalThis as unknown as { window?: unknown };
  const previous = g.window;
  const hook: Record<string, unknown> = { BakeScene, bakeLightmap: stub.bakeLightmap, bakeGBuffer: stub.bakeGBuffer, f16ToF32 };
  if (device !== undefined) hook.getDevice = () => device;
  g.window = { __lightmapperDebug: hook };
  if (fixture !== undefined) {
    (g.window as Record<string, unknown>).__lightmapperLastLightmap = fixture;
  }
  try {
    return JSON.parse(await evaluateSelfCheck()) as Record<string, unknown>;
  } finally {
    if (previous === undefined) delete g.window;
    else g.window = previous;
  }
}

const SCENES = [
  'dilateExact',
  'denoise:range3',
  'denoise:weak',
  'denoise:range1',
  'denoise:sh',
  'seams:debug',
  'seams:blend',
  'seams:full',
  'shadowmask:raw',
  'shadowmask:denoised',
  'shadowmask:none',
  'shadowmask:two',
];

/** One run against the model-consistent stub, shared by the tests that only read its report (a run costs seconds of model math). */
let sharedRun: Promise<Record<string, unknown>> | null = null;
function sharedReport(): Promise<Record<string, unknown>> {
  sharedRun ??= runSelfCheck(modelStub(helpers()));
  return sharedRun;
}

/* ------------------------------------------------------------------ */
/* 1. The reference models                                             */
/* ------------------------------------------------------------------ */

describe('tools/selfcheck/m5-finishing-passes.js — reference models against hand-computed cases', () => {
  it('is a single awaitable expression that resolves to a JSON report', async () => {
    const report = await sharedReport();
    expect(report.gpuErrors).toEqual([]);
    expect(Object.keys(report.scenes as object).sort()).toEqual(SCENES.slice().sort());
  }, 120_000); // executes the self-check: the models compute a dozen small bakes

  it('its binary16 helpers are @lightmapper/core’s, both ways', () => {
    const h = helpers();
    let checked = 0;
    for (let word = 0; word < 0x10000; word += 7) {
      if ((word & 0x7c00) === 0x7c00) continue; // NaN / Inf payloads
      expect(h.wordToF32(word), `0x${word.toString(16)}`).toBe(f16ToF32(word));
      checked++;
    }
    expect(checked).toBeGreaterThan(9000);
    for (let bits = 0; bits < 1 << 24; bits += 997) {
      const x = new Float32Array(new Uint32Array([(bits | (0x3f80 << 8)) >>> 0]).buffer)[0]!; // exponents around 128
      if (!Number.isFinite(x)) continue;
      expect(h.f16Word(x), `${x}`).toBe(f32ToF16(x));
    }
    expect(h.f16Word(1)).toBe(0x3c00);
    expect(h.f16Word(0)).toBe(0);
    expect(h.f16Word(1.5)).toBe(0x3e00);
  });

  it('dilateAtlas: the first lit neighbour in the 8-direction order, taken by lit and empty texels alike (§9.11)', () => {
    const h = helpers();
    // A 13×9 atlas with one lit texel at its centre: a texel copies it when
    // a direction (±1, 0), (0, ±1) or (±1, ±1) reaches it within radius 4.
    const [W, H] = [13, 9];
    const words = new Uint16Array(W * H * 4);
    const lit = [h.f16Word(0.25), h.f16Word(0.5), h.f16Word(0.75), h.f16Word(1)];
    words.set(lit, (4 * W + 6) * 4);
    const model = h.dilateAtlas(words, W, H);
    const at = (x: number, y: number) => Array.from(model.words.slice((y * W + x) * 4, (y * W + x) * 4 + 4));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const dx = x - 6;
        const dy = y - 4;
        const reachable = Math.abs(dx) <= 4 && Math.abs(dy) <= 4 && (dx === 0 || dy === 0 || Math.abs(dx) === Math.abs(dy));
        expect(at(x, y), `${x},${y}`).toEqual(reachable ? lit : [0, 0, 0, 0]);
        expect(model.from[y * W + x]).toBe(reachable ? 4 * W + 6 : y * W + x);
      }
    }

    // The quirk: a lit texel with a lit LEFT neighbour takes that neighbour's light …
    const two = new Uint16Array(8);
    two.set([h.f16Word(0.2), 0, 0, h.f16Word(1)], 0);
    two.set([h.f16Word(0.7), 0, 0, h.f16Word(1)], 4);
    const shifted = h.dilateAtlas(two, 2, 1).words;
    expect(shifted[4]).toBe(h.f16Word(0.2)); // texel 1 ← its left neighbour
    expect(shifted[0]).toBe(h.f16Word(0.7)); // texel 0: left and up are off the atlas, its right neighbour is lit → that one, with its ORIGINAL light (the search reads the source)
    expect(shifted[7]).toBe(h.f16Word(1)); // alpha follows the neighbour
    // … and a lit texel alone in its row keeps its light (nothing lit within reach).
    const alone = new Uint16Array(8);
    alone.set([h.f16Word(0.3), 0, 0, h.f16Word(1)], 4);
    expect(h.dilateAtlas(alone, 2, 1).words[4]).toBe(h.f16Word(0.3));

    // Supersampling widens the search: max_radius = int(4 · factor).
    const wide = new Uint16Array(12 * 4);
    wide.set([h.f16Word(0.4), 0, 0, h.f16Word(1)], 0);
    expect(h.dilateAtlas(wide, 12, 1, 2).words[8 * 4]).toBe(h.f16Word(0.4)); // 8 steps: within radius 8
    expect(h.dilateAtlas(wide, 12, 1).words[8 * 4]).toBe(0);
    expect(h.dilateAtlas(wide, 12, 1).words[4 * 4]).toBe(h.f16Word(0.4)); // 4 steps: within radius 4
  });

  it('lineFragments: a seam line covers the half-open run of texel centers and interpolates its source edge', () => {
    const h = helpers();
    // Vertical line through the centers of rows 1 … 4, source from (9, 2)
    // to (9, 6): the larger-coordinate end (row 4) is not drawn (§9.12);
    // each fragment carries its parameter's source point.
    const fragments = h.lineFragments([17.5, 1.5], [17.5, 4.5], [9, 2], [9, 6])!;
    expect(fragments.map((f) => [f.x, f.y, f.sx, +f.sy.toFixed(9)])).toEqual([
      [17, 1, 9, 2],
      [17, 2, 9, 3.333333333],
      [17, 3, 9, 4.666666667],
    ]);
    // The direction of travel does not matter — only the geometry does.
    expect(h.lineFragments([17.5, 4.5], [17.5, 1.5], [9, 6], [9, 2])!.map((f) => [f.x, f.y, f.sx, +f.sy.toFixed(9)])).toEqual(
      fragments.map((f) => [f.x, f.y, f.sx, +f.sy.toFixed(9)]),
    );
    // Horizontal.
    expect(h.lineFragments([1.5, 9.5], [3.5, 9.5], [21, 2], [23, 2])!.map((f) => [f.x, f.y, f.sx, f.sy])).toEqual([
      [1, 9, 21, 2],
      [2, 9, 22, 2],
    ]);
    // The model does not apply off the texel centers or diagonally.
    expect(h.lineFragments([17.3, 1.5], [17.3, 4.5], [9, 2], [9, 6])).toBeNull();
    expect(h.lineFragments([1.5, 1.5], [3.5, 3.5], [9, 2], [9, 6])).toBeNull();
  });

  it('simulateSeamBlend: each texel is written once, chart interiors stay untouched, a fragment is half its own light and half the filtered source', () => {
    const h = helpers();
    // An 8×4 atlas, lit everywhere with light 0.1·column. One seam between
    // two chart edges at x = 3 and x = 5 (y from 0 to 4); a third chart
    // covers columns 5 … 7. The lines sit on column 2 and column 4 after the
    // half-pixel shift; with their end points on texel centers from −0.5 to
    // 3.5, each covers rows 0 … 2.
    const [W, H] = [8, 4];
    const light = new Uint16Array(W * H * 4);
    for (let t = 0; t < W * H; t++) light.set([h.f16Word(0.1 * (t % W)), 0, 0, h.f16Word(1)], t * 4);
    const mask = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 5; x < W; x++) mask[y * W + x] = 1;
    const seams = [{ a: [[3, 0], [3, 4]], b: [[5, 0], [5, 4]] }];
    const model = h.simulateSeamBlend(light, W, H, mask, seams);
    expect(model.inapplicable).toBe(0);

    const own = (x: number) => h.wordToF32(h.f16Word(0.1 * x));
    // The source of a fragment in row y on the x = 5 edge is (5, y + 1): a
    // texel boundary both ways — the average of columns 4 and 5 …
    const fromFive = (own(4) + own(5)) / 2;
    // … and that of the x = 3 edge is the average of columns 2 and 3.
    const fromThree = (own(2) + own(3)) / 2;
    const blend = (ownValue: number, source: number) => h.f16Word(0.5 * source + 0.5 * ownValue);
    const at = (x: number, y: number) => Array.from(model.words.slice((y * W + x) * 4, (y * W + x) * 4 + 4));
    const expected = [
      // column 0: untouched
      h.f16Word(0),
      // column 1: the left-shifted copy of the x = 3 line
      blend(own(1), fromFive),
      // column 2: the x = 3 line itself
      blend(own(2), fromFive),
      // column 3: the right-shifted copy of the x = 3 line and the left-shifted copy of the x = 5 line, the first to draw wins
      blend(own(3), fromFive),
      // column 4: the x = 5 line itself
      blend(own(4), fromThree),
    ];
    for (let y = 0; y < H; y++) {
      for (const [x, red] of expected.entries()) {
        expect(at(x, y), `${x},${y}`).toEqual([red, 0, 0, h.f16Word(1)]);
        expect(model.touched[y * W + x], `${x},${y}`).toBe(x === 0 ? 0 : 1);
      }
      // … and the third chart is untouched, in every row.
      for (let x = 5; x < W; x++) {
        expect(at(x, y), `${x},${y}`).toEqual(Array.from(light.slice((y * W + x) * 4, (y * W + x) * 4 + 4)));
        expect(model.touched[y * W + x]).toBe(0);
        expect(model.magenta[y * W + x]).toBe(0);
      }
    }
    // In debug mode exactly those texels are (1, 1, 0) with their alpha kept,
    // and the masked chart (1, 0, 1).
    const debug = h.simulateSeamBlend(light, W, H, mask, seams, true);
    expect(Array.from(debug.words.slice(2 * 4, 2 * 4 + 4))).toEqual([h.f16Word(1), h.f16Word(1), 0, h.f16Word(1)]);
    expect(Array.from(debug.words.slice(6 * 4, 6 * 4 + 4))).toEqual([h.f16Word(1), 0, h.f16Word(1), h.f16Word(1)]);
    expect(debug.touched.every((v, t) => v === model.touched[t]!)).toBe(true);
  });

  it('jnlmTexel: a constant field is its own denoising; empty normals and empty weights copy the light; a lone outlier is pulled toward its neighbours by the closed-form weights', () => {
    const h = helpers();
    const constant = () => [0.3, 0.5, 0.7];
    const flat = () => [0, 1, 0];
    const none = () => 0;
    const white = () => [1, 1, 1];
    const even = h.jnlmTexel(10, 10, 0, 0, false, 1, 3, constant, white, flat, none);
    expect(even.empty).toBe(false);
    expect(even.rgb.map((v) => h.f16Word(v))).toEqual(constant().map((v) => h.f16Word(v)));
    // An empty normal: the light is copied, nothing is filtered.
    expect(h.jnlmTexel(0, 0, 0, 0, false, 1, 3, constant, white, () => [0, 0, 0], none)).toEqual({ rgb: constant(), empty: true });
    // Every search position occluded: no weight at all, the light is copied.
    expect(h.jnlmTexel(50, 50, 0, 0, false, 1, 1, constant, white, flat, () => 1)).toEqual({ rgb: constant(), empty: false });

    // A bright outlier at the centre of a dark field, search window 1. The
    // patch distance is clamped to 0 (two differing texels per patch pair
    // is below 2σ² · 49 = 98 at σ_light = 1), so only the spatial term
    // remains: exp(−d²/50) for the 4 direct and exp(−2/50) for the 4
    // diagonal neighbours, 1 for the centre.
    const field = (x: number, y: number) => (x === 0 && y === 0 ? [0.8, 0.8, 0.8] : [0.2, 0.2, 0.2]);
    const centre = h.jnlmTexel(50, 50, 0, 0, false, 1, 1, (x, y) => field(x - 50, y - 50), white, flat, none);
    const direct = Math.exp(-1 / 50);
    const diagonal = Math.exp(-2 / 50);
    const outlier = (0.8 + 4 * 0.2 * direct + 4 * 0.2 * diagonal) / (1 + 4 * direct + 4 * diagonal);
    expect(centre.rgb[0]).toBeCloseTo(outlier, 12);
    expect(outlier).toBeLessThan(0.3);
    // A field texel far from the outlier sees only 0.2: unchanged.
    expect(h.jnlmTexel(50, 45, 0, 0, false, 1, 1, (x, y) => field(x - 50, y - 50), white, flat, none).rgb).toEqual([0.2, 0.2, 0.2]);
    // Another normal removes a neighbour's say entirely: Δn² = 1 against
    // σ_n = 0.1 is exp(−50). Only the two diagonal neighbours on the
    // diagonal x = y share the centre's normal — one carries 0.9, the
    // other 0.5; the six with a different normal do not count, whatever
    // their light or distance.
    const sameNormal = (x: number, y: number) => (x === y ? [1, 0, 0] : [0, 1, 0]);
    const lights = (x: number, y: number) => (x === 0 && y === 0 ? [0.3, 0.3, 0.3] : x === 1 && y === 1 ? [0.9, 0.9, 0.9] : [0.5, 0.5, 0.5]);
    const tilted = h.jnlmTexel(50, 50, 0, 0, false, 1, 1, (x, y) => lights(x - 50, y - 50), white, sameNormal, none);
    expect(tilted.rgb[0]).toBeCloseTo((0.3 + 0.9 * diagonal + 0.5 * diagonal) / (1 + 2 * diagonal), 12);
    // Another albedo only weighs a neighbour down: Δa² = 2 against σ_a = 1
    // is exp(−1) for each of the eight, on top of their spatial term.
    const tinted = h.jnlmTexel(50, 50, 0, 0, false, 1, 1, (x, y) => lights(x - 50, y - 50), (x, y) => (x === 50 && y === 50 ? [1, 0, 0] : [0, 1, 0]), flat, none);
    const albedoWeight = Math.exp(-1);
    const others = 4 * direct + 3 * diagonal; // the three 0.5 diagonals and the four 0.5 direct neighbours
    expect(tinted.rgb[0]).toBeCloseTo((0.3 + albedoWeight * (0.9 * diagonal + 0.5 * others)) / (1 + albedoWeight * (diagonal + others)), 12);
    // A step in the light (0.2 | 0.8), search window 2: across the edge 7
    // texels of a patch pair differ by 0.6 (Σ = 2.52), 14 two columns away.
    // The patch distance is (Σ − 49 · 2σ²) / 147 and its weight
    // exp(−distance / (100σ · 2σ²)) — steep in the strength: at 0.05 the
    // dark side is weighed exp(−12) and the edge holds; at 0.1 (Godot's
    // node default) exp(−0.52) and the edge softens; at 1 the distance is
    // clamped to zero and the edge is averaged away.
    const step = (x: number) => (x >= 50 ? [0.8, 0.8, 0.8] : [0.2, 0.2, 0.2]);
    expect(h.jnlmTexel(50, 50, 0, 0, false, 0.05, 2, (x) => step(x), white, flat, none).rgb[0]).toBeCloseTo(0.8, 4);
    expect(h.jnlmTexel(49, 50, 0, 0, false, 0.05, 2, (x) => step(x), white, flat, none).rgb[0]).toBeCloseTo(0.2, 4);
    const softened = h.jnlmTexel(50, 50, 0, 0, false, 0.1, 2, (x) => step(x), white, flat, none).rgb[0]!;
    expect(softened).toBeGreaterThan(0.6);
    expect(softened).toBeLessThan(0.79);
    const blurred = h.jnlmTexel(50, 50, 0, 0, false, 1, 2, (x) => step(x), white, flat, none).rgb[0]!;
    expect(blurred).toBeGreaterThan(0.3);
    expect(blurred).toBeLessThan(0.7);
    // … and the two orders of magnitude show: the weaker filter keeps more of the edge.
    expect(softened).toBeLessThan(h.jnlmTexel(50, 50, 0, 0, false, 0.05, 2, (x) => step(x), white, flat, none).rgb[0]!);
    expect(blurred).toBeLessThan(softened);
  });

  it('seamsOfCells: the block has the four seams of its cross, in the order and orientation the acceleration structure finds them', () => {
    const h = helpers();
    const { scene, cells } = h.blockScene(BakeScene);
    const seams = h.seamsOfCells(cells);
    expect(seams).toHaveLength(4);
    // Found when the SECOND cell sharing each edge is processed: (1,0) with
    // (0,0), (0,1) with (0,0), (1,1) with (0,1) — its left edge, before its
    // bottom edge — then (1,1) with (1,0).
    expect(seams.map((s) => s.cells)).toEqual([
      [0, 1],
      [0, 2],
      [2, 3],
      [1, 3],
    ]);
    expect(new Set(seams.flatMap((s) => [s.a, s.b]).map((e) => e.map((p) => p.join(',')).join('|'))).size).toBe(8); // eight distinct chart edges

    // The port's own detection: decode its seams buffer and vertex uvs.
    const meshes = scene.resolveMeshes();
    const layout = blitMeshesIntoAtlas(
      meshes.map((m) => ({ width: m.lightmapSizeHint![0], height: m.lightmapSizeHint![1] })),
      { maxTextureSize: 2048, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 },
    );
    if (!layout.ok) throw new Error('atlas layout failed');
    const accel = createAccelerationStructures(
      meshes.map((mesh, i) => ({
        positions: mesh.positions,
        normals: mesh.normals,
        uv2: mesh.uv2!,
        lightmapSize: [mesh.lightmapSizeHint![0], mesh.lightmapSizeHint![1]],
        slice: layout.slots[i]!.slice,
        offset: layout.slots[i]!.offset,
        cullMode: 2,
      })),
      layout.atlasSize,
      layout.atlasSlices,
      null,
      128,
    );
    expect(accel.sliceSeamCount.reduce((a, b) => a + b, 0)).toBe(4);
    const seamWords = new Uint32Array(accel.seams);
    const vertices = new Float32Array(accel.vertices);
    // Vertex: position (3 floats), normal_z, uv (2) — the uv is in atlas space.
    const uvOf = (index: number): [number, number] => [vertices[index * 8 + 4]! * layout.atlasSize[0] - layout.slots[0]!.offset[0], vertices[index * 8 + 5]! * layout.atlasSize[1] - layout.slots[0]!.offset[1]];
    const round = (e: number[][]) => e.map((p) => p.map((v) => Math.round(v * 1e4) / 1e4));
    const detected = Array.from({ length: 4 }, (_, k) => ({
      a: round([uvOf(seamWords[k * 4]!), uvOf(seamWords[k * 4 + 1]!)]),
      b: round([uvOf(seamWords[k * 4 + 2]!), uvOf(seamWords[k * 4 + 3]!)]),
    }));
    // Same order, same edges, same end points — and a[i] is the same point
    // of the surface as b[i] (that is what makes the blend's source match).
    expect(detected.map((s) => s.a)).toEqual(seams.map((s) => round(s.a)));
    expect(detected.map((s) => s.b)).toEqual(seams.map((s) => round(s.b)));
  });
});

/* ------------------------------------------------------------------ */
/* 2. The harness against the model-consistent stub                    */
/* ------------------------------------------------------------------ */

describe('tools/selfcheck/m5-finishing-passes.js — harness runs end to end (model-consistent stub bake)', () => {
  it('every micro-scene check passes against the models, and reports the fields the Python verdict reads', async () => {
    const report = await sharedReport();
    const scenes = report.scenes as Record<string, Record<string, unknown>>;
    const h = helpers();
    for (const name of SCENES) {
      expect(scenes[name], name).toBeDefined();
      expect(scenes[name]!.ok, `${name}: ${JSON.stringify(scenes[name]!.worst)}`).toBe(true);
    }
    // dilate: bit for bit, and the quirk happened.
    expect(scenes.dilateExact).toMatchObject({ mismatches: 0 });
    expect(scenes.dilateExact!.shifted as number).toBeGreaterThan(50);
    expect(scenes.dilateExact!.filled as number).toBeGreaterThan(50);
    expect(scenes.dilateExact!.texels).toBe(scenes['denoise:range3']!.checked); // one atlas, every texel
    // denoise: every texel within the tolerance, three distinct parameter sets, SH's four layers.
    for (const name of ['denoise:range3', 'denoise:weak', 'denoise:range1']) {
      expect(scenes[name]!.checked as number).toBeGreaterThan(1000);
      expect(scenes[name]!.maxUlp as number).toBeLessThanOrEqual(h.ULP_TOL);
      expect(scenes[name]!.moved as number).toBeGreaterThan(0);
    }
    expect(scenes['denoise:sh']!.checked).toBe(4 * (scenes['denoise:range3']!.checked as number));
    expect(new Set(['denoise:range3', 'denoise:weak', 'denoise:range1'].map((n) => scenes[n]!.checksum)).size).toBe(3);
    // seams: the debug paint is exact, the blend exact, the chain exact.
    expect(scenes['seams:debug']).toMatchObject({ wrongPaint: 0, wrongKeep: 0, wrongMask: 0, seams: 4, unpainted: [], stray: [] });
    expect(scenes['seams:blend']).toMatchObject({ mismatches: 0, seams: 4, inapplicable: 0, deviations: [] });
    expect(scenes['seams:debug']!.yellow).toBe(scenes['seams:blend']!.blended);
    expect(scenes['seams:debug']!.yellow as number).toBeGreaterThanOrEqual(20);
    expect(scenes['seams:full']).toMatchObject({ mismatches: 0, seams: 4 });
    // shadowmasks: exact bytes, and the two warnings.
    for (const name of ['shadowmask:raw', 'shadowmask:denoised']) {
      expect(scenes[name]).toMatchObject({ mismatches: 0, maxByte: 0 });
      expect(scenes[name]!.checked as number).toBeGreaterThan(300);
    }
    expect(scenes['shadowmask:none']).toMatchObject({
      shadowmasks: null,
      warnings: ['Shadowmask disabled: no directional light with their bake mode set to dynamic exists.'],
    });
    expect(scenes['shadowmask:two']).toMatchObject({ slices: 1, warnings: ['2 directional lights detected for shadowmask baking. Only the first one will be used.'] });
    // No autorun result: the fixture part says so.
    expect(report.fixture).toEqual({ skipped: 'no autorun result' });
  }, 120_000); // executes the self-check: the models compute a dozen small bakes

  it('the fixture part predicts every texel’s coverage after the dilate and measures the smoothing', () => {
    const h = helpers();
    // A synthetic autorun result: two 64×32 slices of lit texels with empty
    // gaps; the finished lightmap is the dilate of the raw one, smoothed.
    const W = 64;
    const H = 32;
    const raw: Image16[] = [];
    const fin: Image16[] = [];
    for (let s = 0; s < 2; s++) {
      const r = new Uint16Array(W * H * 4);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if ((x % 11 === 5 && y > 8) || y < 2) continue; // gaps
          const light = rawLight(x + 40 * s, y);
          r.set([f32ToF16(light), f32ToF16(light), f32ToF16(light), f32ToF16(1)], (y * W + x) * 4);
        }
      }
      raw.push({ width: W, height: H, data: r });
      const f = Uint16Array.from(h.dilateAtlas(r, W, H).words);
      for (let i = 4 * W; i < f.length; i += 4) {
        if (h.wordToF32(f[i + 3]!) < 0.5 || h.wordToF32(f[i - 1]!) < 0.5) continue;
        f[i] = h.f16Word(0.9 * h.wordToF32(f[i]!) + 0.1 * h.wordToF32(f[i - 4]!)); // a touch of smoothing
      }
      fin.push({ width: W, height: H, data: f });
    }
    const fixture = { ok: true, atlasSize: [W, H], atlasSlices: 2, rawLightmap: raw, lightmap: fin, shadowmasks: null, warnings: [], rayCount: 32 };
    const out = h.fixtureCheck(fixture);
    expect(out.litSet).toMatchObject({ checked: 2 * W * H, mismatches: 0 });
    expect((out.litSet as { paddingExpected: number }).paddingExpected).toBeGreaterThan(0);
    expect((out.roughness as { ratio: number }).ratio).toBeLessThan(1);
    expect(out.sweepFinished0).toMatchObject({ bad: 0 });
    expect(out.meanLight).toEqual({ raw: expect.any(Number), finished: expect.any(Number) });
    expect(h.fixtureCheck(undefined)).toEqual({ skipped: 'no autorun result' });

    // One texel left empty that the dilate lights is a mismatch, reported with its place.
    const broken = Uint16Array.from(fin[0]!.data);
    let hole = -1;
    for (let i = 0; i < broken.length && hole < 0; i += 4) {
      // a padding texel: empty in the raw atlas, lit after the dilate
      if (h.wordToF32(raw[0]!.data[i + 3]!) < 0.5 && h.wordToF32(broken[i + 3]!) > 0.5) hole = i;
    }
    expect(hole).toBeGreaterThanOrEqual(0);
    broken[hole + 3] = 0;
    const failed = h.fixtureCheck({ ...fixture, lightmap: [{ width: W, height: H, data: broken }, fin[1]!] });
    expect(failed.litSet).toMatchObject({ mismatches: 1, worst: { slice: 0, texel: hole / 4, rawLit: false, wantLit: true, gotLit: false } });
    // A NaN in the finished atlas is counted.
    const nan = Uint16Array.from(fin[1]!.data);
    nan[0] = 0x7e00;
    expect(h.fixtureCheck({ ...fixture, lightmap: [fin[0]!, { width: W, height: H, data: nan }] }).sweepFinished1).toMatchObject({ bad: 1 });
  });

  it('a dilate without the quirk, a wrong blend factor and a skipped seam blend are each caught', async () => {
    const h = helpers();
    const noShift = (await runSelfCheck(modelStub(h, { noShift: true }))).scenes as Record<string, Record<string, unknown>>;
    expect(noShift.dilateExact!.ok).toBe(false);
    expect(noShift.dilateExact!.mismatches as number).toBeGreaterThan(0);
    expect(noShift.dilateExact!.worst).toBeTruthy();
    // The seam scenes dilate too — they disagree as well.
    expect(noShift['seams:debug']!.ok).toBe(false);

    const wrongBlend = (await runSelfCheck(modelStub(h, { blend: 0.6 }))).scenes as Record<string, Record<string, unknown>>;
    expect(wrongBlend.dilateExact!.ok).toBe(true);
    expect(wrongBlend['seams:debug']).toMatchObject({ ok: true }); // the paint does not blend
    expect(wrongBlend['seams:blend']!.ok).toBe(false);
    expect(wrongBlend['seams:blend']!.mismatches as number).toBeGreaterThan(0);
    expect(wrongBlend['seams:blend']!.deviations).toContainEqual(expect.objectContaining({ where: expect.any(Array), got: expect.any(Array), want: expect.any(Array), own: expect.any(Array) }));
    expect(wrongBlend['seams:full']!.ok).toBe(false);

    const skipped = (await runSelfCheck(modelStub(h, { skipSeams: true }))).scenes as Record<string, Record<string, unknown>>;
    // Without the blend the seam texels keep their dilated light — the
    // debug paint is missing where lines should be, and the blend compares
    // unblended light against blended.
    expect(skipped['seams:debug']!.ok).toBe(false);
    expect(skipped['seams:blend']!.mismatches as number).toBeGreaterThan(0);
  }, 240_000); // three more full runs of the models

  it('listens for uncaptured GPU errors while the micro-scenes bake and reports every one', async () => {
    let listener: ((event: { error: Error }) => void) | null = null;
    const listeners = { added: 0, removed: 0 };
    const device = {
      addEventListener: (type: string, fn: (event: { error: Error }) => void) => {
        if (type === 'uncapturederror') listener = fn;
        listeners.added++;
      },
      removeEventListener: (type: string) => {
        if (type === 'uncapturederror') listener = null;
        listeners.removed++;
      },
    };
    const inner = modelStub(helpers());
    let fired = 0;
    const firing = {
      ...inner,
      bakeLightmap: async (scene: BakeScene, options: BakeOptions) => {
        // One error per bake, raised outside any driver error scope.
        fired++;
        listener?.({ error: new Error(`out of memory #${fired}\n    while allocating [Buffer "x"]`) });
        return inner.bakeLightmap(scene, options);
      },
    };
    const report = await runSelfCheck(firing, device);
    // 12 lightmap bakes (dilate 1, denoise 4, seams 3, shadowmask 4). The
    // G-buffer bakes go through the plain stub and never fire.
    expect(fired).toBe(12);
    expect(report.gpuErrors).toEqual(Array.from({ length: fired }, (_, i) => `out of memory #${i + 1}`));
    expect(listeners).toEqual({ added: 1, removed: 1 });
  }, 120_000);

  it('a scene whose bake throws is reported, not silently passed', async () => {
    const report = await runSelfCheck({
      ...modelStub(helpers()),
      bakeLightmap: async () => {
        throw new Error('device lost');
      },
    });
    expect(report.scenes).toMatchObject({ threw: expect.stringContaining('device lost') });
    expect((report.scenes as Record<string, unknown>).dilateExact).toBeUndefined();
  });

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
  });
});

/* ------------------------------------------------------------------ */
/* 3. The micro-scenes and the acceleration grid                       */
/* ------------------------------------------------------------------ */

describe('tools/selfcheck/m5-finishing-passes.js — the micro-scenes stay clear of the acceleration grid’s fragility', () => {
  /** Every triangle of the scene, plotted into a 128³ grid exactly as the bake does. */
  function plot(scene: BakeScene): { plotted: number; triangles: number } {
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
    return { plotted: new Set(accel.triangleIndices).size, triangles: accel.triangles.byteLength / 48 };
  }

  it('every micro-scene keeps all its triangles in the acceleration grid (§9.5)', () => {
    const h = helpers();
    const scenes: Record<string, BakeScene> = {
      slab: h.slabFloorScene(0, BakeScene),
      'slab+dynamic': h.slabFloorScene(1, BakeScene),
      'slab+two': h.slabFloorScene(2, BakeScene),
      block: h.blockScene(BakeScene).scene,
    };
    for (const [name, scene] of Object.entries(scenes)) {
      const { plotted, triangles } = plot(scene);
      expect(plotted, `${name}: triangles in the acceleration grid`).toBe(triangles);
    }
    // … and what the scenes are: explicit images, the lights each needs.
    const slab = scenes.slab!.resolveMeshes();
    expect(slab).toHaveLength(1);
    expect(slab[0]!.albedoOnUv2?.data).toHaveLength(48 * 32 * 4);
    expect(scenes.block!.resolveMeshes()).toHaveLength(2);
    expect(scenes['slab+dynamic']!.lights.filter((l) => l.kind === 'directional' && l.static === false)).toHaveLength(1);
  }, 60_000);
});
