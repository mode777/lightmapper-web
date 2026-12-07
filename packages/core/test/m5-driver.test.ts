import { describe, expect, it } from 'vitest';
import {
  BLEND_SEAMS_UV_OFFSETS,
  BakeScene,
  GpuValidationError,
  ParamsRing,
  STRUCT_SIZES,
  assembleLights,
  bakeIndirectLight,
  bakeLightmap,
  denoiseParams,
  denoiseProgress,
  denoiseRegionSize,
  planDenoiseDispatches,
  planDenoiseRegions,
  planDilateDispatches,
  planRegions,
  planSeamBlendPasses,
  resolveFinishingOptions,
  rgba8ToR8,
  runBlendSeamsStage,
  runDenoiseStage,
  runDilateStage,
  seamBlendUvOffset,
  shadowmaskLightIndices,
  writeRasterSeamsPushConstant,
  type GpuLight,
  type GpuRasterSeamsPushConstant,
} from '../src/index.js';
import { createAccelerationStructures } from '../src/accel/accel.js';
import {
  entryBuffer,
  entryTexture,
  fakeGpuBake,
  fakeTexture,
  quadScene,
  recordingDevice,
  withFakeAccelWorker,
  type FakeBuffer,
  type FakeGpuRecorder,
  type FakeLogEntry,
  type FakeTexture,
} from './helpers/fake-gpu.js';

/**
 * M5 driver logic without a GPU:
 *   1. the finishing-pass planning (Godot `bake()` / `_denoise` /
 *      `_dilate` / BLEND SEAMS arithmetic — pure),
 *   2. the denoise, dilate and blend-seams stages on a recording fake
 *      device — the push-constant schedule of the seam blend in particular,
 *   3. `bakeLightmap` end to end (… → secondary → probes → denoise →
 *      dilate → blend seams → readback) with the acceleration-structure
 *      worker faked — the SWAP chain of the two light textures, resource
 *      lifetime, shadowmasks, cancellation, GPU validation errors, device
 *      loss.
 *
 * The fake records what the real driver encodes; it never computes, so
 * nothing here says anything about the filtered values — that is
 * `tools/verify-demo-remote.py --stage m5` on software WebGPU.
 */

/* ------------------------------------------------------------------ */
/* 1. Planning                                                          */
/* ------------------------------------------------------------------ */

describe('finishing-pass planning (LightmapperRD::bake arithmetic, no device)', () => {
  it('denoiseParams: Godot’s constants, the user’s strength and range, 4 layers with SH lightmaps', () => {
    expect(denoiseParams(0.7, 3, false)).toEqual({
      spatialBandwidth: 5,
      lightBandwidth: 0.7,
      albedoBandwidth: 1,
      normalBandwidth: 0.1,
      halfSearchWindow: 3,
      filterStrength: 10,
      sliceCount: 1,
      pad: 0,
    });
    // p_bake_sh → slice_count 4 (all four layers of a slice in one dispatch).
    expect(denoiseParams(1, 8, true)).toMatchObject({ lightBandwidth: 1, halfSearchWindow: 8, sliceCount: 4 });
  });

  it('denoiseRegionSize / planDenoiseRegions: nearest power of two, halved for SH, the last region clipped', () => {
    // user_region_size = nearest_power_of_2(region_size); SH: / 2 (integer).
    expect(denoiseRegionSize(512, false)).toBe(512);
    expect(denoiseRegionSize(512, true)).toBe(256);
    expect(denoiseRegionSize(300, false)).toBe(512); // rounds up
    expect(denoiseRegionSize(300, true)).toBe(256);
    expect(denoiseRegionSize(2, true)).toBe(1);

    const plain = planDenoiseRegions([1024, 512], 512, false);
    expect(plain.map((r) => [r.x, r.y, r.w, r.h, r.groupsX, r.groupsY])).toEqual([
      [0, 0, 512, 512, 64, 64],
      [512, 0, 512, 512, 64, 64],
    ]);
    // "a region with 1/4 the amount of pixels if we're denoising SH lightmaps"
    const sh = planDenoiseRegions([1024, 512], 512, true);
    expect(sh).toHaveLength(8);
    expect(sh.map((r) => [r.x, r.y])).toEqual([[0, 0], [0, 256], [256, 0], [256, 256], [512, 0], [512, 256], [768, 0], [768, 256]]);
    expect(sh.every((r) => r.w === 256 && r.h === 256 && r.groupsX === 32 && r.groupsY === 32)).toBe(true);

    // The last region per axis is clipped to the atlas.
    const clipped = planDenoiseRegions([600, 100], 512, false);
    expect(clipped.map((r) => [r.x, r.y, r.w, r.h, r.groupsX, r.groupsY])).toEqual([
      [0, 0, 512, 100, 64, 13],
      [512, 0, 88, 100, 11, 13],
    ]);

    // A region size of 1 halves to 0 for SH lightmaps — upstream divides by
    // zero there (`division_round_up(w, 0)`); refuse instead.
    expect(() => planDenoiseRegions([64, 64], 1, true)).toThrow(RangeError);
  });

  it('planDenoiseDispatches / planDilateDispatches: the fields the kernels read', () => {
    const regions = planDenoiseRegions([64, 32], 32, false); // (0,0) and (32,0)
    const plan = planDenoiseDispatches(2, regions, 8);
    expect(plan.map((d) => [d.atlasSlice, d.region.x, d.params.regionOfs])).toEqual([
      [0, 0, [0, 0]],
      [0, 32, [32, 0]],
      [1, 0, [0, 0]],
      [1, 32, [32, 0]],
    ]);
    // ray_count / ray_from / ray_to / probe_count are leftovers upstream and
    // unread — zero here; region_ofs selects the region.
    expect(plan[0]!.params).toEqual({ atlasSlice: 0, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 });

    // Dilate: one dispatch per LAYER over the whole atlas (SH: 4 × slices).
    const dilate = planDilateDispatches(3, 8);
    expect(dilate.map((p) => p.atlasSlice)).toEqual([0, 1, 2]);
    expect(dilate.every((p) => p.regionOfs[0] === 0 && p.regionOfs[1] === 0 && p.rayCount === 0 && p.probeCount === 0)).toBe(true);
    expect(planDilateDispatches(0, 8)).toEqual([]);
  });

  it('denoiseProgress copies the step function (integer percent on the 1-based slice, fraction on the 0-based)', () => {
    // percent = (s + 1) * 100 / n; p = float(s) / n * 0.1
    expect(denoiseProgress(0, 1)).toEqual({ fraction: 0.8, message: 'Denoising 100%' });
    expect(denoiseProgress(0, 3)).toEqual({ fraction: 0.8, message: 'Denoising 33%' });
    expect(denoiseProgress(2, 3)).toEqual({ fraction: 0.8 + (2 / 3) * 0.1, message: 'Denoising 100%' });
  });

  it('seamBlendUvOffset: (offset − 0.5) / atlas, in binary32', () => {
    expect(seamBlendUvOffset([0, 0], [1024, 512])).toEqual([-0.00048828125, -0.0009765625]);
    expect(seamBlendUvOffset([1, -1], [1024, 512])).toEqual([0.00048828125, -0.0029296875]);
    // An atlas that is not a power of two: the quotient is rounded once, as
    // the C++ floats divide (float32 discipline).
    for (const atlas of [[1000, 700], [300, 2000]] as const) {
      const [ux, uy] = seamBlendUvOffset([-1, 1], atlas);
      expect(ux).toBe(Math.fround(Math.fround(-1.5) / Math.fround(atlas[0])));
      expect(uy).toBe(Math.fround(Math.fround(0.5) / Math.fround(atlas[1])));
      expect(new Float32Array([ux])[0]).toBe(ux);
      expect(new Float32Array([uy])[0]).toBe(uy);
    }
  });

  it('planSeamBlendPasses: the 9-offset schedule with the push constant as upstream leaves it', () => {
    const seams = [2, 0, 3];
    const tris = [4, 2, 6];
    const passes = planSeamBlendPasses([1024, 512], seams, tris, 1);
    // A slice without seams is skipped — its offsets still advance.
    expect(passes.map((p) => [p.slice, p.layer])).toEqual([
      [0, 0],
      [2, 2],
    ]);
    expect(passes.every((p) => p.draws.length === 10)).toBe(true);

    const uv = (j: number): [number, number] => [
      (BLEND_SEAMS_UV_OFFSETS[j]![0] - 0.5) / 1024,
      (BLEND_SEAMS_UV_OFFSETS[j]![1] - 0.5) / 512,
    ];
    const first = passes[0]!.draws;
    /* step 1 use lines to blend the edges */
    expect(first[0]).toEqual({ kind: 'lines', vertexCount: 8, params: { baseIndex: 0, slice: 0, uvOffset: uv(0), debug: 0, blend: 0.5, pad: [0, 0] } });
    /* step 2 use triangles to mask the interior */
    // GODOT-QUIRK: the triangle draw inherits the step-1 half-pixel offset,
    // and blends with 0.
    expect(first[1]).toEqual({ kind: 'triangles', vertexCount: 12, params: { baseIndex: 0, slice: 0, uvOffset: uv(0), debug: 0, blend: 0, pad: [0, 0] } });
    /* step 3 blend around the triangle */
    for (let j = 1; j <= 8; j++) {
      // GODOT-QUIRK: blend comes from uv_offsets[0].z (0.5), never [j].z.
      expect(first[j + 1]).toEqual({ kind: 'lines', vertexCount: 8, params: { baseIndex: 0, slice: 0, uvOffset: uv(j), debug: 0, blend: 0.5, pad: [0, 0] } });
    }

    // The next pass starts at the advanced offsets.
    const second = passes[1]!.draws;
    expect(second[0]!.params).toMatchObject({ baseIndex: 2, slice: 2 });
    expect(second[1]).toMatchObject({ kind: 'triangles', vertexCount: 18, params: { baseIndex: 6, slice: 2, blend: 0 } });
    expect(second[9]!.params).toMatchObject({ baseIndex: 2, slice: 2, uvOffset: uv(8), blend: 0.5 });

    // SH lightmaps: every slice with seams gets its four sublayers.
    const shPasses = planSeamBlendPasses([1024, 512], seams, tris, 4);
    expect(shPasses.map((p) => [p.slice, p.layer, p.draws[0]!.params.slice])).toEqual([
      [0, 0, 0],
      [0, 1, 1],
      [0, 2, 2],
      [0, 3, 3],
      [2, 8, 8],
      [2, 9, 9],
      [2, 10, 10],
      [2, 11, 11],
    ]);
    // No seams anywhere: nothing to draw.
    expect(planSeamBlendPasses([64, 64], [0], [4], 1)).toEqual([]);

    // Upstream's debug flag travels into every push constant.
    const debug = planSeamBlendPasses([64, 64], [1], [1], 1, true)[0]!.draws;
    expect(debug.every((d) => d.params.debug === 1)).toBe(true);
    expect(debug[0]!.params).toEqual({ baseIndex: 0, slice: 0, uvOffset: [-0.5 / 64, -0.5 / 64], debug: 1, blend: 0.5, pad: [0, 0] });
  });

  it('shadowmaskLightIndices: the dynamic directional lights, by index in the type-sorted list', () => {
    const lights = assembleLights([
      { kind: 'omni', position: [0, 1, 0], range: 5, static: true },
      { kind: 'directional', direction: [0, -1, 0], static: true },
      { kind: 'directional', direction: [1, -1, 0], static: false },
      { kind: 'spot', position: [0, 2, 0], direction: [0, -1, 0], range: 5, static: false },
      { kind: 'directional', direction: [0, 0, -1], static: false },
    ]);
    expect(lights.map((l: GpuLight) => l.type)).toEqual([0, 0, 0, 1, 2]); // directional < omni < spot
    expect(shadowmaskLightIndices(lights)).toEqual([1, 2]);
    expect(shadowmaskLightIndices(lights.slice(0, 1))).toEqual([]);
  });

  it('resolveFinishingOptions: Godot’s default is a denoised bake; refuses a zero strength and a non-positive range', () => {
    expect(resolveFinishingOptions({})).toEqual({ denoise: { strength: 1, range: 8 }, bakeShadowmask: false, blendSeamsDebug: false });
    expect(resolveFinishingOptions({ denoise: null, bakeShadowmask: true, blendSeamsDebug: true })).toEqual({
      denoise: null,
      bakeShadowmask: true,
      blendSeamsDebug: true,
    });
    expect(resolveFinishingOptions({ denoise: { strength: 0.5, range: 3 } }).denoise).toEqual({ strength: 0.5, range: 3 });
    for (const denoise of [{ strength: 0, range: 8 }, { strength: Number.NaN, range: 8 }, { strength: 1, range: 0 }, { strength: 1, range: 2.5 }]) {
      expect(() => resolveFinishingOptions({ denoise }), JSON.stringify(denoise)).toThrow(RangeError);
    }
  });

  it('rgba8ToR8 keeps the red channel (Godot: convert(FORMAT_R8))', () => {
    const r8 = rgba8ToR8({ width: 2, height: 2, data: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]) });
    expect(r8).toEqual({ width: 2, height: 2, data: new Uint8Array([1, 5, 9, 13]) });
  });

  it('writeRasterSeamsPushConstant round-trips the plan', () => {
    const pass = planSeamBlendPasses([64, 32], [3], [2], 1)[0]!;
    const bytes = new Uint8Array(STRUCT_SIZES.rasterSeamsPushConstant);
    writeRasterSeamsPushConstant(new DataView(bytes.buffer), 0, pass.draws[4]!.params);
    expect(decodeSeams(bytes)).toEqual(pass.draws[4]!.params);
  });
});

/* ------------------------------------------------------------------ */
/* Test doubles                                                         */
/* ------------------------------------------------------------------ */

function decodeSeams(bytes: Uint8Array): GpuRasterSeamsPushConstant {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    baseIndex: v.getUint32(0, true),
    slice: v.getUint32(4, true),
    uvOffset: [v.getFloat32(8, true), v.getFloat32(12, true)],
    debug: v.getUint32(16, true),
    blend: v.getFloat32(20, true),
    pad: [v.getUint32(24, true), v.getUint32(28, true)],
  };
}

function decodeDenoiseParams(bytes: Uint8Array) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    spatialBandwidth: v.getFloat32(0, true),
    lightBandwidth: v.getFloat32(4, true),
    albedoBandwidth: v.getFloat32(8, true),
    normalBandwidth: v.getFloat32(12, true),
    halfSearchWindow: v.getInt32(16, true),
    filterStrength: v.getFloat32(20, true),
    sliceCount: v.getUint32(24, true),
    pad: v.getUint32(28, true),
  };
}

function decodeParams(bytes: Uint8Array): { atlasSlice: number; rayCount: number; rayFrom: number; rayTo: number; regionOfs: [number, number]; probeCount: number; denoiserRange: number } {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    atlasSlice: v.getUint32(0, true),
    rayCount: v.getUint32(4, true),
    rayFrom: v.getUint32(8, true),
    rayTo: v.getUint32(12, true),
    regionOfs: [v.getInt32(16, true), v.getInt32(20, true)],
    probeCount: v.getUint32(24, true),
    denoiserRange: v.getUint32(28, true),
  };
}

const ATLAS: [number, number] = [64, 32];
/** One region dispatch as the real driver encodes it. */
const REGION_TRACE = ['bind0', 'bind1', 'write', 'bind2', 'dispatch', 'submit', 'workDone'];

/** Compact event trace, error-scope bookkeeping and pipeline switches removed. */
function trace(recorder: FakeGpuRecorder, from = 0): string[] {
  return recorder.log
    .slice(from)
    .filter((e) => e.t !== 'scope')
    .map((e) => {
      switch (e.t) {
        case 'write':
          return 'write';
        case 'bind':
          return `bind${e.group}`;
        case 'dispatch':
          return 'dispatch';
        case 'copyBuffer':
          return `copyBuffer(${e.size})`;
        default:
          return e.t;
      }
    });
}

function labelOf(obj: { descriptor?: { label?: string } }): string | undefined {
  return obj.descriptor?.label;
}

function submits(recorder: FakeGpuRecorder, prefix: string): number {
  return recorder.log.filter((e) => e.t === 'submit' && e.encoder?.startsWith(prefix)).length;
}

function readbackSources(recorder: FakeGpuRecorder): string[] {
  return recorder.log
    .filter((e) => e.t === 'copy')
    .map((e) => ((e as { texture?: FakeTexture }).texture?.descriptor as { label?: string }).label ?? '?');
}

/** The draws of the seam-blend pipelines (label of the bound pipeline first). */
function seamDraws(recorder: FakeGpuRecorder): Array<{ count: number; label: string | undefined }> {
  return recorder.log
    .filter((e): e is Extract<FakeLogEntry, { t: 'draw' }> => e.t === 'draw')
    .map((e) => ({ count: e.count, label: labelOf(e.pipeline as { descriptor?: { label?: string } }) }))
    .filter((d) => d.label?.startsWith('lm_blendseams'));
}

/** The render passes a command encoder labelled `encoder` began, with their descriptors. */
function renderPasses(recorder: FakeGpuRecorder, encoder: string): Array<Extract<FakeLogEntry, { t: 'renderPass' }>> {
  return recorder.log.filter((e): e is Extract<FakeLogEntry, { t: 'renderPass' }> => e.t === 'renderPass' && e.encoder === encoder);
}

/** The recorded label of the buffer a write went to. */
const writeBufferLabel = (e: FakeLogEntry): string | undefined =>
  e.t === 'write' ? (e.buffer as { descriptor?: { label?: string } }).descriptor?.label : undefined;

/** Every Params-ring write of the bake, in order (the ring pads each to a 256 B slot). */
const ringWrites = (recorder: FakeGpuRecorder): Uint8Array[] =>
  recorder.log.filter((e) => e.t === 'write' && writeBufferLabel(e) === 'lightmapper-params-ring').map((e) => (e.t === 'write' ? e.head : new Uint8Array()));

/** The Params-ring writes encoded while a pass of the stage with `ioLabel` was current. */
function ringWritesFor(recorder: FakeGpuRecorder, ioLabel: string): Uint8Array[] {
  let current: string | undefined;
  const out: Uint8Array[] = [];
  for (const e of recorder.log) {
    if (e.t === 'bind' && e.group === 1) {
      current = (e.bindGroup as { descriptor?: { label?: string } }).descriptor?.label;
    } else if (e.t === 'write' && writeBufferLabel(e) === 'lightmapper-params-ring' && current === ioLabel) {
      out.push(e.head);
    }
  }
  return out;
}

/** The one upload to the buffer labelled `label` (the fake keeps up to 256 B of it). */
function uploadBytes(recorder: FakeGpuRecorder, label: string): Uint8Array {
  const uploads = recorder.log.filter((e) => e.t === 'write' && writeBufferLabel(e) === label);
  expect(uploads, `upload to ${label}`).toHaveLength(1);
  return (uploads[0] as { t: 'write'; head: Uint8Array }).head;
}

/** The one upload to the buffer labelled `label`, as a DataView of its bytes. */
function uploadView(recorder: FakeGpuRecorder, label: string): DataView {
  const head = uploadBytes(recorder, label);
  return new DataView(head.buffer, head.byteOffset, head.byteLength);
}

/* ------------------------------------------------------------------ */
/* 2. The denoise stage on a recording device                           */
/* ------------------------------------------------------------------ */

interface DenoiseFixture {
  recorder: FakeGpuRecorder;
  gpu: Parameters<typeof runDenoiseStage>[0];
  source: FakeTexture;
  dest: FakeTexture;
  normal: FakeTexture;
  unocclude: FakeTexture;
}

function denoiseFixture(slices = 2, variant: 'lightmap' | 'shadowmask' = 'lightmap'): DenoiseFixture {
  const recorder = recordingDevice();
  const { gpu } = fakeGpuBake(recorder, ATLAS, slices);
  const format = variant === 'shadowmask' ? 'rgba8unorm' : 'rgba16float';
  return {
    recorder,
    gpu,
    source: fakeTexture(recorder, 'before', format, slices),
    dest: fakeTexture(recorder, 'after', format, slices),
    normal: fakeTexture(recorder, 'gbuffer-normal', 'rgba16float', slices),
    unocclude: fakeTexture(recorder, 'gbuffer-unocclude', 'rgba32float', slices),
  };
}

function runDenoise(f: DenoiseFixture, overrides: Partial<Parameters<typeof runDenoiseStage>[1]> = {}) {
  return runDenoiseStage(f.gpu, {
    source: f.source as unknown as GPUTexture,
    dest: f.dest as unknown as GPUTexture,
    normal: f.normal as unknown as GPUTexture,
    unocclude: f.unocclude as unknown as GPUTexture,
    strength: 0.7,
    range: 3,
    regions: planDenoiseRegions(ATLAS, 32, false), // (0,0) and (32,0)
    shLightmaps: false,
    variant: 'lightmap',
    denoiserRange: 8,
    onSlice: () => undefined,
    ...overrides,
  });
}

describe('runDenoiseStage — region-chunked JNLM pass', () => {
  it('submits every region on its own and steps once per slice, after its last region', async () => {
    const f = denoiseFixture(2);
    const progress: Array<[number, number]> = [];
    const out = await runDenoise(f, { onSlice: (s, n) => progress.push([s, n]) });

    // 2 slices × 2 regions → 4 dispatches, each its own submit + await; the
    // first write is the DenoiseParams upload.
    expect(trace(f.recorder)).toEqual(['write', ...REGION_TRACE, ...REGION_TRACE, ...REGION_TRACE, ...REGION_TRACE]);
    expect(progress).toEqual([
      [0, 2],
      [1, 2],
    ]);
    expect(out.dispatches).toBe(4);

    const writes = ringWrites(f.recorder);
    expect(writes.map(decodeParams)).toEqual([
      { atlasSlice: 0, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 0, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [32, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 1, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 1, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [32, 0], probeCount: 0, denoiserRange: 8 },
    ]);
    // 32×32 regions of the 8×8 kernel → 4 × 4 workgroups.
    expect(f.recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? [d.encoder, d.x, d.y] : null))).toEqual([
      ['lm_denoise-s0-0-0', 4, 4],
      ['lm_denoise-s0-32-0', 4, 4],
      ['lm_denoise-s1-0-0', 4, 4],
      ['lm_denoise-s1-32-0', 4, 4],
    ]);
    // Every dispatch binds group 2 at its own ring write; the two-slot ring
    // never wraps for four dispatches.
    const group2 = f.recorder.log.filter((e) => e.t === 'bind' && e.group === 2);
    const offsets = f.recorder.log.filter((e) => e.t === 'write' && e.head.byteLength === 256).map((w) => (w.t === 'write' ? w.offset : 0));
    expect(group2.map((b) => (b.t === 'bind' ? b.dynamic : undefined))).toEqual(offsets);
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('uploads DenoiseParams with Godot’s constants and frees the buffer with the pass', async () => {
    const f = denoiseFixture(1);
    await runDenoise(f);
    const buffer = f.recorder.buffers.find((b) => b.descriptor.label === 'lightmapper-denoise-params')!;
    expect(buffer.descriptor.size).toBe(STRUCT_SIZES.denoiseParams);
    expect(buffer.descriptor.usage).toBe(0x40 | 0x08); // UNIFORM | COPY_DST
    expect(buffer.destroyed).toBe(1);
    const upload = f.recorder.log.find((e) => e.t === 'write' && writeBufferLabel(e) === 'lightmapper-denoise-params');
    expect(upload?.t === 'write' ? decodeDenoiseParams(upload.head) : null).toEqual({
      spatialBandwidth: 5,
      lightBandwidth: Math.fround(0.7), // p_denoiser_strength
      albedoBandwidth: 1,
      normalBandwidth: Math.fround(0.1),
      halfSearchWindow: 3, // p_denoiser_range
      filterStrength: 10,
      sliceCount: 1,
      pad: 0,
    });
    // SH lightmaps: slice_count 4.
    await runDenoise(f, { shLightmaps: true });
    const uploads = f.recorder.log.filter((e) => e.t === 'write' && writeBufferLabel(e) === 'lightmapper-denoise-params');
    expect(uploads.map((u) => (u.t === 'write' ? decodeDenoiseParams(u.head).sliceCount : 0))).toEqual([1, 4]);
  });

  it('binds dest / source / normal / unocclude / params exactly as the kernel contract says (DESIGN §5)', async () => {
    const f = denoiseFixture(1);
    await runDenoise(f);
    expect(entryTexture(f.recorder, 'lm_denoise-io', 0, 0)).toBe(f.dest);
    expect(entryTexture(f.recorder, 'lm_denoise-io', 0, 1)).toBe(f.source);
    expect(entryTexture(f.recorder, 'lm_denoise-io', 0, 2)).toBe(f.normal);
    expect(entryTexture(f.recorder, 'lm_denoise-io', 0, 3)).toBe(f.unocclude);
    expect(entryBuffer(f.recorder, 'lm_denoise-io', 0, 4).descriptor.label).toBe('lightmapper-denoise-params');

    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_denoise-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 1, 2, 3, 4]);
    expect(JSON.stringify([...layout.entries][0]!.storageTexture)).toBe(JSON.stringify({ access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' })); // dest_light
    for (const binding of [1, 2]) {
      expect(JSON.stringify([...layout.entries][binding]!.texture)).toBe(JSON.stringify({ sampleType: 'float', viewDimension: '2d-array' })); // source_light, source_normal
    }
    // rgba32float is only sampleable (never filterable) in core WebGPU.
    expect(JSON.stringify([...layout.entries][3]!.texture)).toBe(JSON.stringify({ sampleType: 'unfilterable-float', viewDimension: '2d-array' })); // unocclude_mask
    expect(JSON.stringify([...layout.entries][4]!.buffer)).toBe(JSON.stringify({ type: 'uniform', minBindingSize: 32 })); // denoise_params
    expect([...layout.entries].every((e) => e.visibility === 4)).toBe(true); // COMPUTE

    const pipeline = f.recorder.pipelines.find((p) => p.label === 'lm_denoise') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.entryPoint).toBe('main');
    // No override constant (playbook §5.21) — the fake would have failed the
    // scope otherwise.
    expect(pipeline.compute.constants).toBeUndefined();
    expect((pipeline.compute.module as unknown as { descriptor: GPUShaderModuleDescriptor }).descriptor.label).toBe('lm_denoise');
  });

  it('the shadowmask variant is the same pass with an rgba8unorm destination', async () => {
    const f = denoiseFixture(1, 'shadowmask');
    await runDenoise(f, { variant: 'shadowmask' });
    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_denoise-io')!;
    expect(JSON.stringify([...layout.entries][0]!.storageTexture)).toBe(JSON.stringify({ access: 'write-only', format: 'rgba8unorm', viewDimension: '2d-array' }));
    const pipeline = f.recorder.pipelines.find((p) => p.label === 'lm_denoise_shadowmask') as GPUComputePipelineDescriptor;
    expect((pipeline.compute.module as unknown as { descriptor: GPUShaderModuleDescriptor }).descriptor.label).toBe('lm_denoise_shadowmask');
    expect(f.recorder.pipelines.some((p) => p.label === 'lm_denoise')).toBe(false);
  });

  it('stops at the slice boundary when the step callback throws (cancellation)', async () => {
    const f = denoiseFixture(2);
    const stop = new Error('aborted by onProgress');
    const error = await runDenoise(f, {
      onSlice: (s) => {
        if (s === 0) throw stop;
      },
    }).catch((e: unknown) => e);
    expect(error).toBe(stop);
    // Slice 1's two regions were never dispatched; the params buffer is
    // still freed.
    expect(trace(f.recorder)).toEqual(['write', ...REGION_TRACE, ...REGION_TRACE]);
    expect(f.recorder.buffers.find((b) => b.descriptor.label === 'lightmapper-denoise-params')!.destroyed).toBe(1);
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('rejects with GpuValidationError on the first GPU error', async () => {
    const f = denoiseFixture(1);
    const error = await runDenoise(f, {
      onSlice: () => f.recorder.failNextScope('lm_denoise: invalid'),
    }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as Error).message).toBe('Denoise stage GPU validation error: lm_denoise: invalid');
    expect(f.recorder.scopeDepth()).toBe(0);
  });
});

/* ------------------------------------------------------------------ */
/* 3. The dilate stage on a recording device                            */
/* ------------------------------------------------------------------ */

describe('runDilateStage — one compute list, a dispatch per layer', () => {
  function fixture(ringSlots = 256, variant: 'lightmap' | 'shadowmask' = 'lightmap') {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 3, ringSlots);
    const format = variant === 'shadowmask' ? 'rgba8unorm' : 'rgba16float';
    return {
      recorder,
      run: (overrides: Partial<Parameters<typeof runDilateStage>[1]> = {}) =>
        runDilateStage(gpu, {
          source: fakeTexture(recorder, 'before', format, 3) as unknown as GPUTexture,
          dest: fakeTexture(recorder, 'after', format, 3) as unknown as GPUTexture,
          layers: 3,
          denoiserRange: 8,
          variant,
          ...overrides,
        }),
    };
  }

  it('dispatches every layer over the whole atlas in a single submit, region_ofs = 0', async () => {
    const f = fixture();
    const out = await f.run();
    expect(out).toEqual({ dispatches: 3, submits: 1 });
    expect(trace(f.recorder)).toEqual([
      'bind0',
      'bind1',
      'write',
      'bind2',
      'dispatch',
      'write',
      'bind2',
      'dispatch',
      'write',
      'bind2',
      'dispatch',
      'submit',
      'workDone',
    ]);
    expect(ringWrites(f.recorder).map(decodeParams)).toEqual([
      { atlasSlice: 0, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 1, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 2, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
    ]);
    // division_round_up(atlas_size, 8) → 8 × 4 workgroups, every dispatch.
    expect(f.recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? [d.encoder, d.x, d.y] : null))).toEqual([
      ['lm_dilate', 8, 4],
      ['lm_dilate', 8, 4],
      ['lm_dilate', 8, 4],
    ]);

    const before = f.recorder.textures.find((t) => t.descriptor.label === 'before')!;
    const after = f.recorder.textures.find((t) => t.descriptor.label === 'after')!;
    expect(entryTexture(f.recorder, 'lm_dilate-io', 0, 0)).toBe(after);
    expect(entryTexture(f.recorder, 'lm_dilate-io', 0, 1)).toBe(before);
    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_dilate-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 1]);
    expect(JSON.stringify([...layout.entries][0]!.storageTexture)).toBe(JSON.stringify({ access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' }));
    const pipeline = f.recorder.pipelines.find((p) => p.label === 'lm_dilate') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.constants).toBeUndefined(); // no override: the kernel never traces
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('batches by the Params ring capacity when the layers do not fit one submit', async () => {
    // A two-slot ring: layers 0–1, then layer 2 — one await in between.
    const f = fixture(2);
    const out = await f.run({ layers: 3 });
    expect(out).toEqual({ dispatches: 3, submits: 2 });
    expect(trace(f.recorder)).toEqual([
      'bind0',
      'bind1',
      'write',
      'bind2',
      'dispatch',
      'write',
      'bind2',
      'dispatch',
      'submit',
      'workDone',
      'bind0',
      'bind1',
      'write',
      'bind2',
      'dispatch',
      'submit',
      'workDone',
    ]);
    expect(ringWrites(f.recorder).map((w) => decodeParams(w).atlasSlice)).toEqual([0, 1, 2]);
  });

  it('the shadowmask variant stores rgba8unorm; no layers, no submits', async () => {
    const f = fixture(256, 'shadowmask');
    const out = await f.run({ variant: 'shadowmask', layers: 0 });
    expect(out).toEqual({ dispatches: 0, submits: 0 });
    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_dilate-io')!;
    expect(JSON.stringify([...layout.entries][0]!.storageTexture)).toBe(JSON.stringify({ access: 'write-only', format: 'rgba8unorm', viewDimension: '2d-array' }));
    expect(f.recorder.pipelines.some((p) => p.label === 'lm_dilate_shadowmask')).toBe(true);
  });
});

/* ------------------------------------------------------------------ */
/* 4. The blend-seams stage on a recording device                       */
/* ------------------------------------------------------------------ */

describe('runBlendSeamsStage — pre-copy, then the line / mask / shifted-line draw lists', () => {
  const SEAMS = [2, 0, 3];
  const TRIS = [4, 2, 6];

  function fixture(ringSlots = 256, subslices = 1) {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 3, ringSlots);
    Object.assign(gpu.accel, { sliceSeamCount: SEAMS, sliceTriangleCount: TRIS });
    const accum = fakeTexture(recorder, 'light-accum', 'rgba16float', 3 * subslices);
    const copyTarget = fakeTexture(recorder, 'light-accum-2', 'rgba16float', 3 * subslices);
    const depth = recorder.device.createTexture({
      label: 'lightmapper-depth',
      size: { width: 64, height: 32, depthOrArrayLayers: 1 },
      format: 'depth32float',
      usage: 0x10,
    }) as unknown as FakeTexture;
    return {
      recorder,
      accum,
      copyTarget,
      depth,
      run: (overrides: Partial<Parameters<typeof runBlendSeamsStage>[1]> = {}) =>
        runBlendSeamsStage(gpu, {
          accum: accum as unknown as GPUTexture,
          copyTarget: copyTarget as unknown as GPUTexture,
          depth: depth as unknown as GPUTexture,
          layers: 3 * subslices,
          subslices,
          ...overrides,
        }),
    };
  }

  const drawsOf = (recorder: FakeGpuRecorder) => recorder.log.filter((e) => e.t === 'draw');
  const pipelinesOf = (recorder: FakeGpuRecorder) => drawsOf(recorder).map((d) => labelOf(d.pipeline as { descriptor?: { label?: string } }));

  it('copies every layer first, then renders each layer with seams in one submit', async () => {
    const f = fixture();
    const out = await f.run();
    expect(out).toEqual({ passes: 2, draws: 20, submits: 1 });

    // Pre copy: light_accum_tex → light_accum_tex2 for every layer.
    const copies = f.recorder.log.filter((e) => e.t === 'copyTexture');
    expect(copies).toHaveLength(3);
    for (const copy of copies) {
      expect(copy.t === 'copyTexture' && [copy.from, copy.to, copy.encoder]).toEqual([f.accum, f.copyTarget, 'lm_blendseams-copy']);
    }
    expect(trace(f.recorder)).toEqual([
      'copyTexture',
      'copyTexture',
      'copyTexture',
      'submit',
      'workDone',
      'renderPass',
      'bind0',
      'bind1',
      ...Array.from({ length: 10 }, () => ['write', 'bind2', 'draw']).flat(),
      'renderPass',
      'bind0',
      'bind1',
      ...Array.from({ length: 10 }, () => ['write', 'bind2', 'draw']).flat(),
      'submit',
      'workDone',
    ]);

    // Each pass renders its layer of light_accum_tex under a freshly cleared
    // depth buffer, loading the color.
    const renderPasses = f.recorder.log.filter((e) => e.t === 'renderPass');
    expect(renderPasses.map((p) => p.encoder)).toEqual(['lm_blendseams', 'lm_blendseams']);
    for (const [i, layer] of [0, 2].entries()) {
      const pass = renderPasses[i]!;
      const color = [...pass.descriptor.colorAttachments][0]!;
      expect((color.view as unknown as { texture: FakeTexture }).texture).toBe(f.accum);
      expect((color.view as unknown as { view: GPUTextureViewDescriptor }).view).toMatchObject({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 });
      expect([color.loadOp, color.storeOp]).toEqual(['load', 'store']);
      const depthAttachment = pass.descriptor.depthStencilAttachment!;
      expect((depthAttachment.view as unknown as { texture: FakeTexture }).texture).toBe(f.depth);
      expect([depthAttachment.depthClearValue, depthAttachment.depthLoadOp, depthAttachment.depthStoreOp]).toEqual([1.0, 'clear', 'store']);
    }

    // Fragments sample the copy.
    expect(entryTexture(f.recorder, 'lm_blendseams-io', 0, 0)).toBe(f.copyTarget);
    const io = f.recorder.bindGroups.find((b) => b.label === 'lm_blendseams-io')!;
    expect(([...io.entries][0]!.resource as unknown as { view: GPUTextureViewDescriptor }).view.dimension).toBe('2d-array');
    const ioLayout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_blendseams-io')!;
    expect(JSON.stringify([...ioLayout.entries][0])).toBe(JSON.stringify({ binding: 0, visibility: 2, texture: { sampleType: 'float', viewDimension: '2d-array' } }));
  });

  it('draws lines, the triangle mask and eight shifted line draws with the push constants of the schedule', async () => {
    const f = fixture();
    await f.run();
    // Pipeline per draw, in order.
    expect(pipelinesOf(f.recorder)).toEqual([
      'lm_blendseams_lines',
      'lm_blendseams_triangles',
      ...Array.from({ length: 8 }, () => 'lm_blendseams_lines'),
      'lm_blendseams_lines',
      'lm_blendseams_triangles',
      ...Array.from({ length: 8 }, () => 'lm_blendseams_lines'),
    ]);
    // Vertex counts: seams × 4 (a line list of two vertices per edge), triangles × 3.
    expect(drawsOf(f.recorder).map((d) => d.count)).toEqual([8, 12, ...Array.from({ length: 8 }, () => 8), 12, 18, ...Array.from({ length: 8 }, () => 12)]);

    const plan = planSeamBlendPasses(ATLAS, SEAMS, TRIS, 1);
    expect(ringWrites(f.recorder).map(decodeSeams)).toEqual(plan.flatMap((p) => p.draws.map((d) => d.params)));
    // The ATLAS-sized offsets: (uv_offsets[j] − 0.5) / atlas, blend 0.5 everywhere but the mask.
    expect(ringWrites(f.recorder).slice(0, 3).map(decodeSeams)).toEqual([
      { baseIndex: 0, slice: 0, uvOffset: [-0.0078125, -0.015625], debug: 0, blend: 0.5, pad: [0, 0] },
      { baseIndex: 0, slice: 0, uvOffset: [-0.0078125, -0.015625], debug: 0, blend: 0, pad: [0, 0] },
      { baseIndex: 0, slice: 0, uvOffset: [-0.0078125, 0.015625], debug: 0, blend: 0.5, pad: [0, 0] },
    ]);
    // Every draw binds group 2 at its own ring write.
    const group2 = f.recorder.log.filter((e) => e.t === 'bind' && e.group === 2);
    const offsets = f.recorder.log.filter((e) => e.t === 'write' && writeBufferLabel(e) === 'lightmapper-params-ring').map((w) => (w.t === 'write' ? w.offset : 0));
    expect(group2.map((b) => (b.t === 'bind' ? b.dynamic : undefined))).toEqual(offsets);
  });

  it('builds the two pipelines exactly as the pass needs them (create_blend + alpha keep, depth LESS, no culling)', async () => {
    const f = fixture();
    await f.run();
    const lines = f.recorder.pipelines.find((p) => p.label === 'lm_blendseams_lines') as GPURenderPipelineDescriptor;
    const triangles = f.recorder.pipelines.find((p) => p.label === 'lm_blendseams_triangles') as GPURenderPipelineDescriptor;
    for (const [pipeline, topology, label] of [
      [lines, 'line-list', 'lm_blendseams_lines'],
      [triangles, 'triangle-list', 'lm_blendseams_triangles'],
    ] as const) {
      expect(pipeline.primitive).toEqual({ topology, cullMode: 'none' });
      expect(pipeline.vertex.entryPoint).toBe('vs_main');
      expect(pipeline.fragment?.entryPoint).toBe('fs_main');
      expect((pipeline.vertex.module as unknown as { descriptor: GPUShaderModuleDescriptor }).descriptor.label).toBe(label);
      // depth_compare_operator = COMPARE_OP_LESS // so it does not render same pixel twice
      expect(pipeline.depthStencil).toEqual({ format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' });
      expect(pipeline.fragment?.targets).toEqual([
        {
          format: 'rgba16float',
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
          },
        },
      ]);
    }
  });

  it('with SH lightmaps every sublayer of a slice with seams is rendered', async () => {
    const f = fixture(256, 4);
    const out = await f.run();
    expect(out).toEqual({ passes: 8, draws: 80, submits: 1 });
    const layers = f.recorder.log
      .filter((e) => e.t === 'renderPass')
      .map((p) => ([...p.descriptor.colorAttachments][0]!.view as unknown as { view: GPUTextureViewDescriptor }).view.baseArrayLayer);
    expect(layers).toEqual([0, 1, 2, 3, 8, 9, 10, 11]);
    expect(ringWrites(f.recorder).slice(0, 10).every((w) => decodeSeams(w).slice === 0)).toBe(true);
    expect(ringWrites(f.recorder).slice(10, 20).every((w) => decodeSeams(w).slice === 1)).toBe(true);
  });

  it('recycles the Params ring between layers when their writes do not fit', async () => {
    // A two-slot ring cannot hold a layer's ten push constants at once.
    const f = fixture(10);
    const out = await f.run();
    expect(out.submits).toBe(2);
    expect(f.recorder.log.filter((e) => e.t === 'workDone')).toHaveLength(3); // copy + two batches
    expect(drawsOf(f.recorder)).toHaveLength(20);
  });

  it('the debug flag reaches every push constant; a layer-count mismatch is refused', async () => {
    const f = fixture();
    await f.run({ debug: true });
    expect(ringWrites(f.recorder).every((w) => decodeSeams(w).debug === 1)).toBe(true);
    await expect(f.run({ layers: 2 })).rejects.toThrow(RangeError);
  });

  it('rejects with GpuValidationError on the first GPU error', async () => {
    const f = fixture();
    f.recorder.failNextScope('lm_blendseams_lines: invalid');
    const error = await f.run().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as Error).message).toBe('Blend-seams stage GPU validation error: lm_blendseams_lines: invalid');
    expect(f.recorder.scopeDepth()).toBe(0);
  });
});

/* ------------------------------------------------------------------ */
/* 5. bakeLightmap end to end (fake device + inline accel build)        */
/* ------------------------------------------------------------------ */

/** The 64² quad packs into a 128² atlas, one slice, no seams (one chart). */
const QUAD_ATLAS: [number, number] = [128, 128];

/** The 6 outward faces of a cube (fixture order: +x, −x, +y, −y, +z, −z). */
function cubeFaces(center: [number, number, number], h: number): Array<[number, number, number][]> {
  const [cx, cy, cz] = center;
  return [
    [[cx + h, cy - h, cz + h], [cx + h, cy - h, cz - h], [cx + h, cy + h, cz - h], [cx + h, cy + h, cz + h]],
    [[cx - h, cy - h, cz - h], [cx - h, cy - h, cz + h], [cx - h, cy + h, cz + h], [cx - h, cy + h, cz - h]],
    [[cx - h, cy + h, cz + h], [cx + h, cy + h, cz + h], [cx + h, cy + h, cz - h], [cx - h, cy + h, cz - h]],
    [[cx - h, cy - h, cz - h], [cx + h, cy - h, cz - h], [cx + h, cy - h, cz + h], [cx - h, cy - h, cz + h]],
    [[cx - h, cy - h, cz + h], [cx + h, cy - h, cz + h], [cx + h, cy + h, cz + h], [cx - h, cy + h, cz + h]],
    [[cx + h, cy - h, cz - h], [cx - h, cy - h, cz - h], [cx - h, cy + h, cz - h], [cx + h, cy + h, cz - h]],
  ];
}

/** `p00, p10, p11, p01` in chart order (u right, v up) mapped onto `chart`, clockwise front faces toward the viewer. */
function pushQuad(mesh: { positions: number[]; uv2: number[] }, q: Array<[number, number, number]>, chart: { u0: number; u1: number; v0: number; v1: number }): void {
  const uvs = [
    [chart.u0, chart.v0],
    [chart.u1, chart.v0],
    [chart.u1, chart.v1],
    [chart.u0, chart.v1],
  ];
  for (const tri of [[0, 2, 1], [0, 3, 2]]) {
    for (const k of tri) {
      mesh.positions.push(...q[k]!);
      mesh.uv2.push(...uvs[k]!);
    }
  }
}

/**
 * A scene with a seam to blend: three coplanar floor quads in ONE mesh, each
 * mapped to its own chart (a 3×1 grid of the lightmap image, with a gap
 * between the charts) — their two shared edges have the same positions and
 * the same flat normals but different UVs, which is what `LightmapperRD`
 * calls a seam. (Two things defeat it: charts that touch in the atlas share
 * the UV edge — "seam shared UV space, no need to blend" — and a cube's
 * edges meet with different normals.)
 * A small closed box stands away from the plane so the acceleration bounds
 * are not symmetric about it (playbook §9.5).
 */
function seamedScene(hint: [number, number] = [24, 8]): BakeScene {
  const scene = new BakeScene();
  const strip = { positions: [] as number[], uv2: [] as number[] };
  for (let i = 0; i < 3; i++) {
    // floor (−y face): inward +y — u = +x, v = −z
    pushQuad(strip, [[i, 0, 1], [i + 1, 0, 1], [i + 1, 0, 0], [i, 0, 0]], { u0: i / 3 + 0.02, u1: (i + 1) / 3 - 0.02, v0: 0.02, v1: 0.98 });
  }
  scene.addMesh({ positions: new Float32Array(strip.positions), uv2: new Float32Array(strip.uv2), lightmapSizeHint: hint });
  const box = { positions: [] as number[], uv2: [] as number[] };
  cubeFaces([1.5, 1.3, 3.7], 0.3).forEach((face, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    pushQuad(box, face, { u0: col / 3, u1: (col + 1) / 3, v0: row / 2, v1: (row + 1) / 2 });
  });
  scene.addMesh({ positions: new Float32Array(box.positions), uv2: new Float32Array(box.uv2), lightmapSizeHint: [16, 16] });
  return scene;
}

/** The seams / triangles the acceleration structure reports for a scene's first mesh. */
function accelCounts(scene: BakeScene, lightmapSize: [number, number]): { seams: number; triangles: number } {
  const mesh = scene.resolveMeshes()[0]!;
  const accel = createAccelerationStructures(
    [{ positions: mesh.positions, normals: mesh.normals, uv2: mesh.uv2!, lightmapSize, slice: 0, offset: [0, 0], cullMode: 2 }],
    [32, 32],
    1,
    null,
  );
  return { seams: accel.sliceSeamCount.reduce((sum, n) => sum + n, 0), triangles: accel.sliceTriangleCount.reduce((sum, n) => sum + n, 0) };
}

const QUAD_OPTIONS = { regionSize: 64, quality: 'low', raysPerPass: 32, bounces: 1 } as const;

describe('bakeLightmap — the whole graph through the finishing passes', () => {
  it('bakes the quad with Godot’s step sequence: denoise → dilate → (no seams) → readback', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: Array<[number, string]> = [];
      const result = await bakeLightmap(quadScene(), {
        device: recorder.device,
        ...QUAD_OPTIONS,
        onProgress: (fraction, message) => {
          messages.push([fraction, message]);
          return true;
        },
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;

      expect(result.atlasSize).toEqual(QUAD_ATLAS);
      expect(result.atlasSlices).toBe(1);
      expect(result.warnings).toEqual([]);
      expect(result.shadowmasks).toBeNull();
      expect(result.rayCount).toBe(32);
      expect(result.probeRayCount).toBe(64);
      // The finished lightmap, the un-finished one, the two primary atlases.
      const texelWords = 128 * 128 * 4;
      expect(result.lightmap.map((i) => [i.width, i.height, i.data.length])).toEqual([[128, 128, texelWords]]);
      expect(result.rawLightmap.map((i) => i.data.length)).toEqual([texelWords]);
      expect(result.directLight.map((i) => i.data.length)).toEqual([texelWords]);
      expect(result.lightSource.map((i) => i.data.length)).toEqual([texelWords]);
      expect(result.probes).not.toBeNull();

      // Exactly Godot's p_step_function calls after the probes.
      const tail = messages.slice(messages.findIndex(([, m]) => m === 'Integrating light probes 0%') + 1);
      expect(tail).toEqual([
        [0.8, 'Denoising'],
        [0.8, 'Denoising 100%'], // one slice: percent (s + 1) * 100 / 1, fraction 0.8 + 0 / 1 * 0.1
        [0.9, 'Retrieving textures'],
      ]);

      // 4 regions of the denoise, one submit for the dilate, one for the
      // seam pre-copy (the quad has no seams: no render pass).
      expect(submits(recorder, 'lm_denoise-')).toBe(4);
      expect(submits(recorder, 'lm_dilate')).toBe(1);
      expect(submits(recorder, 'lm_blendseams-copy')).toBe(1);
      // (The G-buffer's own two raster passes are the only render passes.)
      expect(renderPasses(recorder, 'lm_blendseams')).toHaveLength(0);
      expect(recorder.log.filter((e) => e.t === 'renderPass').map((p) => (p.t === 'renderPass' ? p.encoder : ''))).toEqual(['lightmapper-gbuffer', 'lightmapper-gbuffer']);
      // Readbacks: the primary stage's two atlases, the un-finished lightmap,
      // the finished one.
      expect(readbackSources(recorder)).toEqual([
        'lightmapper-light-source',
        'lightmapper-light-accum',
        'lightmapper-light-accum', // rawLightmap
        'lightmapper-light-accum', // lightmap: denoise swapped the pair, dilate swapped it back
      ]);

      // The SWAP chain: the denoise read light_accum_tex (the raw lightmap)
      // into light_accum_tex2, the dilate read that back into light_accum_tex.
      const denoiseSource = entryTexture(recorder, 'lm_denoise-io', 0, 1);
      const denoiseDest = entryTexture(recorder, 'lm_denoise-io', 0, 0);
      expect([labelOf(denoiseSource), labelOf(denoiseDest)]).toEqual(['lightmapper-light-accum', 'lightmapper-light-dest']);
      expect(entryTexture(recorder, 'lm_dilate-io', 0, 1)).toBe(denoiseDest);
      expect(entryTexture(recorder, 'lm_dilate-io', 0, 0)).toBe(denoiseSource);
      // The denoiser read the G-buffer's normal and unocclusion atlases.
      expect(entryTexture(recorder, 'lm_denoise-io', 0, 2).descriptor.label).toBe('lightmapper-normal');
      expect(entryTexture(recorder, 'lm_denoise-io', 0, 3).descriptor.label).toBe('lightmapper-unocclude-out');
      expect(recorder.scopeDepth()).toBe(0);

      // Dead resources are freed as soon as their last consumer ran: the
      // raster sources with the unocclude pass, light_source_tex and the
      // panorama after the probes, the G-buffer atlases after the denoiser
      // (position with the secondary pass — freed with them), the depth
      // buffer after the seam blend. The stale half of the light pair is
      // NOT freed: the finishing passes swap it back in.
      // (Creation order: the registry lists what died when it was created.)
      expect(recorder.textures.filter((t) => t.destroyed !== 0).map(labelOf)).toEqual([
        'lightmapper-position',
        'lightmapper-unocclude',
        'lightmapper-normal',
        'lightmapper-depth',
        'lightmapper-position-out',
        'lightmapper-unocclude-out',
        'lightmapper-light-source',
        'lightmapper-shadowmask-dummy',
        'lightmapper-environment',
      ]);
      expect(recorder.buffers.filter((b) => b.destroyed !== 0).map(labelOf)).toEqual([
        'lightmapper-readback-rgba16float-0', // light_source_tex
        'lightmapper-readback-rgba16float-0', // light_accum_tex (primary)
        'lightmapper-light-probes',
        'lightmapper-light-probes-buffer',
        'lightmapper-readback-rgba16float-0', // rawLightmap
        'lightmapper-denoise-params', // freed with the denoise pass
        'lightmapper-readback-rgba16float-0', // lightmap
      ]);
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
      expect(recorder.deviceDestroyed()).toBe(0); // a caller's device is never touched
    });
  });

  it('denoise: null skips the denoiser — and the un-occlusion runs with denoiser_range 1, as Godot passes it', async () => {
    await withFakeAccelWorker(async () => {
      const on = recordingDevice();
      const withDenoise = await bakeLightmap(quadScene(), { device: on.device, ...QUAD_OPTIONS });
      const off = recordingDevice();
      const messages: string[] = [];
      const without = await bakeLightmap(quadScene(), {
        device: off.device,
        ...QUAD_OPTIONS,
        denoise: null,
        onProgress: (_fraction, message) => (messages.push(message), true),
      });
      expect(withDenoise.ok && without.ok).toBe(true);

      expect(submits(off, 'lm_denoise-')).toBe(0);
      expect(off.pipelines.some((p) => p.label === 'lm_denoise')).toBe(false);
      expect(messages).not.toContain('Denoising');
      expect(submits(off, 'lm_dilate')).toBe(1);
      // One swap fewer: the finished lightmap comes back from light_dest_tex.
      expect(readbackSources(off).slice(2)).toEqual(['lightmapper-light-accum', 'lightmapper-light-dest']);

      // push_constant.denoiser_range = p_use_denoiser ? p_denoiser_range : 1.0
      // The un-occlusion params are the first ring write whose ray_count /
      // ray_from / ray_to are all zero (the raster push constant before it
      // carries floats there).
      const unoccludeRange = (recorder: FakeGpuRecorder): number =>
        decodeParams(ringWrites(recorder).find((w) => w.slice(4, 16).every((b) => b === 0))!).denoiserRange;
      expect(unoccludeRange(on)).toBe(8);
      expect(unoccludeRange(off)).toBe(1);
      withDenoise.ok && withDenoise.destroy();
      without.ok && without.destroy();
    });
  });

  it('SH lightmaps: four layers everywhere — pack, denoise regions halved, dilate, seam sublayers, readback', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeLightmap(quadScene(), { ...QUAD_OPTIONS, device: recorder.device, bakeDirectionalSH: true });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.lightmap).toHaveLength(4);
      expect(result.rawLightmap).toHaveLength(4);
      expect(result.directLight).toHaveLength(4);
      // region_size 64 → nearest power of two 64 → halved for the denoise: 32²
      // regions → 4 × 4 per slice, one dispatch per (all four layers).
      expect(submits(recorder, 'lm_denoise-')).toBe(16);
      expect(recorder.log.filter((e) => e.t === 'dispatch' && e.encoder?.startsWith('lm_denoise-')).map((d) => (d.t === 'dispatch' ? [d.x, d.y] : null))).toEqual(
        Array.from({ length: 16 }, () => [4, 4]),
      );
      expect(decodeDenoiseParams(uploadBytes(recorder, 'lightmapper-denoise-params')).sliceCount).toBe(4);
      // _dilate over atlas_slices * 4 layers (one dispatch each, in one
      // submit); the seam pre-copy covers the four layers too.
      expect(ringWritesFor(recorder, 'lm_dilate-io').map((w) => decodeParams(w).atlasSlice)).toEqual([0, 1, 2, 3]);
      expect(recorder.log.filter((e) => e.t === 'dispatch' && e.encoder === 'lm_dilate')).toHaveLength(4);
      expect(submits(recorder, 'lm_dilate')).toBe(1);
      expect(recorder.log.filter((e) => e.t === 'copyTexture')).toHaveLength(4);
      // One ray chunk per region × 4 regions → the bounce sum stays in
      // light_accum, the packed SH lightmaps go to light_dest: they are read
      // back from there, and so is the finished lightmap (denoise + dilate
      // swap the pair back).
      expect(submits(recorder, 'lm_secondary-')).toBe(4);
      expect(readbackSources(recorder)).toEqual([
        'lightmapper-light-source',
        ...Array.from({ length: 4 }, () => 'lightmapper-light-accum'), // the primary pass's SH layers
        ...Array.from({ length: 8 }, () => 'lightmapper-light-dest'), // rawLightmap ×4, lightmap ×4
      ]);
      result.destroy();
    });
  });

  it('seams: a strip of three coplanar quads blends its two shared edges — ten draws per layer, the mask included', async () => {
    await withFakeAccelWorker(async () => {
      const scene = seamedScene();
      const { seams, triangles } = accelCounts(scene, [24, 8]);
      expect(seams).toBe(2);
      expect(triangles).toBe(6);

      const recorder = recordingDevice();
      const result = await bakeLightmap(scene, { ...QUAD_OPTIONS, device: recorder.device, regionSize: 4096, bounces: 0 });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.atlasSlices).toBeGreaterThanOrEqual(1);
      const seamPasses = renderPasses(recorder, 'lm_blendseams');
      expect(seamPasses).toHaveLength(1); // the strip's slice; the box's has no seams
      expect(recorder.log.filter((e) => e.t === 'submit' && e.encoder === 'lm_blendseams')).toHaveLength(1);
      // (The G-buffer's eight raster draws came first: four per slice.)
      const draws = seamDraws(recorder);
      expect(recorder.log.filter((e) => e.t === 'draw')).toHaveLength(8 + 10);
      expect(draws.map((d) => d.count)).toEqual([
        seams * 4, // a line list: two vertices per edge, both edges of each seam
        triangles * 3, // the strip's triangles, re-drawn for the depth mask
        ...Array.from({ length: 8 }, () => seams * 4),
      ]);
      expect(draws.map((d) => d.label)).toEqual([
        'lm_blendseams_lines',
        'lm_blendseams_triangles',
        ...Array.from({ length: 8 }, () => 'lm_blendseams_lines'),
      ]);
      // The fragments sample the pre-pass copy (light_accum_tex2 = light_dest
      // here); the atlas rendered and read back is light_accum_tex.
      const io = recorder.bindGroups.find((b) => b.label === 'lm_blendseams-io')!;
      expect(labelOf(([...io.entries][0]!.resource as unknown as { texture: FakeTexture }).texture)).toBe('lightmapper-light-dest');
      const rendered = [...seamPasses[0]!.descriptor.colorAttachments][0]!.view as unknown as { texture: FakeTexture; view: GPUTextureViewDescriptor };
      expect(labelOf(rendered.texture)).toBe('lightmapper-light-accum');
      expect(rendered.view.baseArrayLayer).toBe(result.meshRects[0]!.slice); // the strip's slice
      const n = result.atlasSlices;
      expect(readbackSources(recorder)).toEqual([
        ...Array.from({ length: n }, () => 'lightmapper-light-source'), // the primary stage
        ...Array.from({ length: n }, () => 'lightmapper-light-accum'),
        ...Array.from({ length: 2 * n }, () => 'lightmapper-light-accum'), // rawLightmap, lightmap (the pair swapped back)
      ]);
      result.destroy();
    });
  });

  it('shadowmasks: a dynamic directional light gets its rgba8 atlas, denoised and dilated like the lightmap', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const scene = quadScene();
      scene.addOmniLight({ position: [0.5, 1, 0.5], range: 5 });
      scene.addDirectionalLight({ direction: [0.25, -1, 0.15], static: false });
      const result = await bakeLightmap(scene, { ...QUAD_OPTIONS, device: recorder.device, bakeShadowmask: true });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.warnings).toEqual([]);
      expect(result.shadowmasks).toHaveLength(1);
      expect(result.shadowmasks![0]).toEqual({ width: 128, height: 128, data: new Uint8Array(128 * 128) });

      // shadowmask_tex / shadowmask_tex2: rgba8unorm, one layer per slice.
      const masks = recorder.textures.filter((t) => t.descriptor.label?.startsWith('lightmapper-shadowmask'));
      expect(masks.map(labelOf)).toEqual(['lightmapper-shadowmask', 'lightmapper-shadowmask-2']);
      expect(masks.map((t) => t.descriptor.format)).toEqual(['rgba8unorm', 'rgba8unorm']);
      expect((masks[0]!.descriptor.size as GPUExtent3DDict).depthOrArrayLayers).toBe(1);
      expect(masks.map((t) => t.descriptor.usage)).toEqual([0x10 | 0x4 | 0x8 | 0x1 | 0x2, 0x10 | 0x4 | 0x8 | 0x1 | 0x2]);
      // No stand-in while the variant is on; the primary kernel stores into the atlas.
      expect(recorder.textures.some((t) => t.descriptor.label === 'lightmapper-shadowmask-dummy')).toBe(false);
      const primary = recorder.pipelines.find((p) => p.label === 'lm_primary') as GPUComputePipelineDescriptor;
      expect(primary.compute.constants).toMatchObject({ USE_SHADOWMASK: 1, USE_SH_LIGHTMAPS: 0 });
      const primaryIo = recorder.bindGroups.find((b) => b.label === 'lm_primary-io')!;
      expect(([...primaryIo.entries].find((e) => e.binding === 5)!.resource as unknown as { texture: FakeTexture }).texture).toBe(masks[0]);

      // shadowmask_light_idx: the first dynamic directional light of the sorted list.
      expect(uploadView(recorder, 'lightmapper-bake-params').getInt32(116, true)).toBe(0);
      expect(uploadView(recorder, 'lightmapper-bake-params').getUint32(44, true)).toBe(2); // light_count

      // Both finishing passes run twice: the lightmaps, then the shadowmasks.
      expect(recorder.pipelines.map((p) => p.label)).toEqual(expect.arrayContaining(['lm_denoise', 'lm_denoise_shadowmask', 'lm_dilate', 'lm_dilate_shadowmask']));
      expect(submits(recorder, 'lm_denoise-')).toBe(8); // 4 regions × 2 atlases
      expect(submits(recorder, 'lm_dilate')).toBe(2);
      // The shadowmask readback is the rgba8 atlas's red channel; it comes
      // back from shadowmask_tex — the pair's [0] after the two swaps.
      expect(readbackSources(recorder)).toEqual([
        'lightmapper-light-source',
        'lightmapper-light-accum', // primary
        'lightmapper-light-accum', // rawLightmap
        'lightmapper-light-accum', // lightmap
        'lightmapper-shadowmask',
      ]);
      const maskDilate = recorder.bindGroups.filter((b) => b.label === 'lm_dilate-io')[1]!;
      expect(labelOf(([...maskDilate.entries].find((e) => e.binding === 0)!.resource as unknown as { texture: FakeTexture }).texture)).toBe('lightmapper-shadowmask');
      expect(labelOf(([...maskDilate.entries].find((e) => e.binding === 1)!.resource as unknown as { texture: FakeTexture }).texture)).toBe('lightmapper-shadowmask-2');
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('shadowmasks without a dynamic directional light: none, and Godot’s warning', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const scene = quadScene();
      scene.addDirectionalLight({ direction: [0, -1, 0], static: true }); // static: not shadowmask material
      const result = await bakeLightmap(scene, { ...QUAD_OPTIONS, device: recorder.device, bakeShadowmask: true });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.shadowmasks).toBeNull();
      expect(result.warnings).toEqual(['Shadowmask disabled: no directional light with their bake mode set to dynamic exists.']);
      expect(recorder.textures.some((t) => t.descriptor.label === 'lightmapper-shadowmask')).toBe(false);
      expect(recorder.pipelines.some((p) => p.label === 'lm_denoise_shadowmask')).toBe(false);
      expect(uploadView(recorder, 'lightmapper-bake-params').getInt32(116, true)).toBe(-1);
      expect((recorder.pipelines.find((p) => p.label === 'lm_primary') as GPUComputePipelineDescriptor).compute.constants).toMatchObject({ USE_SHADOWMASK: 0 });
      result.destroy();

      // Two dynamic directional lights: the first is baked, Godot says so.
      const twice = recordingDevice();
      const two = quadScene();
      two.addDirectionalLight({ direction: [0, -1, 0], static: false });
      two.addDirectionalLight({ direction: [1, -1, 0], static: false });
      const second = await bakeLightmap(two, { ...QUAD_OPTIONS, device: twice.device, bakeShadowmask: true });
      expect(second.ok).toBe(true);
      if (!second.ok) return;
      expect(second.warnings).toEqual(['2 directional lights detected for shadowmask baking. Only the first one will be used.']);
      expect(uploadView(twice, 'lightmapper-bake-params').getInt32(116, true)).toBe(0);
      expect(second.shadowmasks).toHaveLength(1);
      second.destroy();
    });
  });

  it('blendSeamsDebug paints the seam lines instead of blending', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeLightmap(seamedScene(), { ...QUAD_OPTIONS, device: recorder.device, regionSize: 4096, bounces: 0, blendSeamsDebug: true });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      // Every push constant of the seam pass carries debug = 1 — all ten
      // draws of the strip's layer.
      const seamPushConstants = ringWritesFor(recorder, 'lm_blendseams-io');
      expect(seamPushConstants).toHaveLength(10);
      expect(seamPushConstants.map((w) => decodeSeams(w).debug)).toEqual(Array.from({ length: 10 }, () => 1));
      result.destroy();

      // … and none does without the flag.
      const plain = recordingDevice();
      const plainResult = await bakeLightmap(seamedScene(), { ...QUAD_OPTIONS, device: plain.device, regionSize: 4096, bounces: 0 });
      expect(plainResult.ok).toBe(true);
      expect(ringWritesFor(plain, 'lm_blendseams-io').every((w) => decodeSeams(w).debug === 0)).toBe(true);
      plainResult.ok && plainResult.destroy();
    });
  });

  it('the earlier entry points are unchanged: bakeIndirectLight frees the stale half and reports no finishing steps', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: string[] = [];
      const result = await bakeIndirectLight(quadScene(), {
        ...QUAD_OPTIONS,
        device: recorder.device,
        onProgress: (_fraction, message) => (messages.push(message), true),
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(messages).not.toContain('Denoising');
      expect(submits(recorder, 'lm_denoise-')).toBe(0);
      expect(submits(recorder, 'lm_dilate')).toBe(0);
      expect(recorder.textures.find((t) => t.descriptor.label === 'lightmapper-light-dest')!.destroyed).toBe(1);
      expect(recorder.textures.find((t) => t.descriptor.label === 'lightmapper-normal')!.destroyed).toBe(0);
      result.destroy();
    });
  });

  it('invalid options fail before any work is done', async () => {
    const recorder = recordingDevice();
    await expect(bakeLightmap(quadScene(), { device: recorder.device, denoise: { strength: 0, range: 8 } })).rejects.toThrow(/denoise.strength/);
    await expect(bakeLightmap(quadScene(), { device: recorder.device, denoise: { strength: 1, range: 0 } })).rejects.toThrow(/denoise.range/);
    await expect(bakeLightmap(quadScene(), { device: recorder.device, bounces: 17 })).rejects.toThrow(/bounces/);
    expect(recorder.log).toEqual([]);
    expect(recorder.objects).toEqual([]);
  });

  it('cancels at a denoise slice boundary: { aborted }, no finishing readback, every resource freed', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeLightmap(quadScene(), {
        ...QUAD_OPTIONS,
        device: recorder.device,
        onProgress: (_fraction, message) => message !== 'Denoising 100%',
      });
      expect(result).toEqual({ ok: false, error: 'aborted' });
      expect(submits(recorder, 'lm_denoise-')).toBe(4);
      expect(submits(recorder, 'lm_dilate')).toBe(0);
      expect(submits(recorder, 'lm_blendseams-copy')).toBe(0);
      // The primary stage's two atlases and the un-finished lightmap.
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(3);
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('a GPU validation error in the denoise rejects and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const promise = bakeLightmap(quadScene(), {
        ...QUAD_OPTIONS,
        device: recorder.device,
        onProgress: (_fraction, message) => {
          if (message === 'Denoising 100%') recorder.failNextScope('lm_denoise: invalid');
          return true;
        },
      });
      await expect(promise).rejects.toThrow('Denoise stage GPU validation error: lm_denoise: invalid');
      expect(submits(recorder, 'lm_dilate')).toBe(0);
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('device lost during the denoise resolves to { deviceLost } and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeLightmap(quadScene(), {
        ...QUAD_OPTIONS,
        device: recorder.device,
        onProgress: (_fraction, message) => {
          if (message === 'Denoising') recorder.loseDevice();
          return true;
        },
      });
      expect(result).toEqual({ ok: false, error: 'deviceLost' });
      // The race leaves the stage running until its next await; let it unwind.
      await recorder.settle();
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });
});
