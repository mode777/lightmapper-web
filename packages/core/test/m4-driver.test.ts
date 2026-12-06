import { describe, expect, it } from 'vitest';
import {
  BakeScene,
  DEFAULT_RAYS_PER_PASS,
  DEFAULT_RAYS_PER_PROBE_PASS,
  ENVIRONMENT_FALLBACK_SIZE,
  GpuValidationError,
  MAX_BOUNCES,
  ParamsRing,
  PROBE_BUFFER_STRIDE,
  QUALITY_PROBE_RAY_COUNT,
  STRUCT_SIZES,
  bakeIndirectLight,
  createEnvironmentTexture,
  decodeProbeSh,
  environmentTextureFormat,
  f16ToF32,
  gatherLiveSlices,
  indirectLightProgress,
  lightProbesProgress,
  packEnvironmentRgba16F,
  packEnvironmentRgba32F,
  planIndirectLightDispatches,
  planLightProbeDispatches,
  planPackL1Dispatches,
  planRegions,
  probePositionsXyz,
  rayChunks,
  resolveIndirectOptions,
  runIndirectLightStage,
  runLightProbesStage,
  runPackL1Stage,
  secondaryChunkParity,
  writeParams,
  type GpuBake,
  type GpuBakeParameters,
  type GpuParams,
} from '../src/index.js';
import { GpuResourceRegistry } from '../src/driver/registry.js';
import type { AccelStructures } from '../src/accel/accel.js';
import {
  quadScene,
  recordingDevice,
  shaderInterfaceOverrides,
  withFakeAccelWorker,
  type FakeGpuRecorder,
  type FakeLogEntry,
  type FakeTexture,
} from './helpers/fake-gpu.js';
import { lmPackL1, lmSecondary } from '@lightmapper/shaders';

/** Type guard: the `setBindGroup` entries of the fake's log. */
function isBind(e: FakeLogEntry): e is Extract<FakeLogEntry, { t: 'bind' }> {
  return e.t === 'bind';
}

/** The recorded descriptor of a texture the fake created (typed GPUTexture elsewhere). */
function descriptorOf(texture: GPUTexture): GPUTextureDescriptor {
  return (texture as unknown as FakeTexture).descriptor;
}

/**
 * M4 driver logic without a GPU:
 *   1. the indirect-light planning (Godot `bake()` arithmetic — pure),
 *   2. the secondary and light-probe stages' dispatch loops on a recording
 *      fake device — the ping-pong accumulation in particular,
 *   3. `bakeIndirectLight` end to end (G-buffer → primary → secondary →
 *      probes → readback) with the acceleration-structure worker faked —
 *      resource lifetime, cancellation, GPU validation errors, device loss.
 *
 * The fake (test/helpers/fake-gpu.ts `recordingDevice`) records what the real
 * driver encodes; it never computes, so nothing here says anything about
 * lighting values — that is `tools/verify-demo-remote.py --stage m4` on
 * software WebGPU.
 */

/* ------------------------------------------------------------------ */
/* 1. Planning                                                          */
/* ------------------------------------------------------------------ */

describe('indirect-light planning (LightmapperRD::bake arithmetic, no device)', () => {
  it('probe ray counts are the register_types.cpp presets', () => {
    expect(QUALITY_PROBE_RAY_COUNT).toEqual({ low: 64, medium: 256, high: 512, ultra: 2048 });
    expect(DEFAULT_RAYS_PER_PASS).toBe(4); // max_rays_per_pass
    expect(DEFAULT_RAYS_PER_PROBE_PASS).toBe(64); // max_rays_per_probe_pass
  });

  it('rayChunks: division_round_up(ray_count, max_rays), the last chunk clipped to ray_count', () => {
    expect(rayChunks(32)).toEqual([
      { rayFrom: 0, rayTo: 4 },
      { rayFrom: 4, rayTo: 8 },
      { rayFrom: 8, rayTo: 12 },
      { rayFrom: 12, rayTo: 16 },
      { rayFrom: 16, rayTo: 20 },
      { rayFrom: 20, rayTo: 24 },
      { rayFrom: 24, rayTo: 28 },
      { rayFrom: 28, rayTo: 32 },
    ]);
    expect(rayChunks(10, 4)).toEqual([
      { rayFrom: 0, rayTo: 4 },
      { rayFrom: 4, rayTo: 8 },
      { rayFrom: 8, rayTo: 10 }, // MIN((k + 1) * max_rays, ray_count)
    ]);
    expect(rayChunks(2048, 64)).toHaveLength(32);
    expect(rayChunks(2048, 2048)).toEqual([{ rayFrom: 0, rayTo: 2048 }]);
    expect(rayChunks(2048, 4096)).toEqual([{ rayFrom: 0, rayTo: 2048 }]);
    expect(rayChunks(0)).toEqual([]);
  });

  it('rayChunks refuses what the push constant could not carry', () => {
    expect(() => rayChunks(3.5)).toThrow(RangeError);
    expect(() => rayChunks(-1)).toThrow(RangeError);
    expect(() => rayChunks(32, 0)).toThrow(RangeError);
    expect(() => rayChunks(32, 2.5)).toThrow(RangeError);
  });

  it('planIndirectLightDispatches: slices → regions → ray chunks, with Godot’s push constant', () => {
    const regions = planRegions([1024, 300], 512); // (0,0) and (512,0)
    const plan = planIndirectLightDispatches(2, regions, 10, 8, 4);
    expect(plan.map((d) => [d.atlasSlice, d.region.x, d.region.y, d.params.rayFrom, d.params.rayTo])).toEqual([
      [0, 0, 0, 0, 4],
      [0, 0, 0, 4, 8],
      [0, 0, 0, 8, 10],
      [0, 512, 0, 0, 4],
      [0, 512, 0, 4, 8],
      [0, 512, 0, 8, 10],
      [1, 0, 0, 0, 4],
      [1, 0, 0, 4, 8],
      [1, 0, 0, 8, 10],
      [1, 512, 0, 0, 4],
      [1, 512, 0, 4, 8],
      [1, 512, 0, 8, 10],
    ]);
    for (const d of plan) {
      const bytes = new Uint8Array(new ArrayBuffer(STRUCT_SIZES.params));
      writeParams(new DataView(bytes.buffer), 0, d.params);
      expect(decodeParams(bytes)).toEqual({
        atlasSlice: d.atlasSlice,
        rayCount: 10,
        rayFrom: d.params.rayFrom,
        rayTo: d.params.rayTo,
        regionOfs: [d.region.x, d.region.y],
        probeCount: 0,
        denoiserRange: 8,
      });
    }
  });

  it('progress copies the step functions (integer percent)', () => {
    expect(indirectLightProgress(1, 8).fraction).toBeCloseTo(0.6125, 12);
    expect(indirectLightProgress(1, 8).message).toBe('Integrate indirect lighting 12%');
    expect(indirectLightProgress(8, 8)).toEqual({ fraction: 0.7, message: 'Integrate indirect lighting 100%' });
    // GODOT-QUIRK: the probe step is computed from the 0-based chunk index —
    // the first chunk reports 0 %, the last one never reaches 100 %.
    expect(lightProbesProgress(0, 4)).toEqual({ fraction: 0.7, message: 'Integrating light probes 0%' });
    expect(lightProbesProgress(3, 4).fraction).toBeCloseTo(0.775, 12);
    expect(lightProbesProgress(3, 4).message).toBe('Integrating light probes 75%');
  });

  it('secondaryChunkParity: per SLICE — a slice’s sum ends in the destination iff it saw an odd number of chunks', () => {
    const regions = planRegions([64, 300], 512); // two regions (300 high)
    // 2 slices × 2 regions × 3 chunks (10 rays in chunks of 4).
    expect(secondaryChunkParity(planIndirectLightDispatches(2, regions, 10, 8, 4), 2)).toEqual([true, true]);
    expect(secondaryChunkParity(planIndirectLightDispatches(2, regions, 8, 8, 4), 2)).toEqual([false, false]);
    expect(secondaryChunkParity(planIndirectLightDispatches(3, planRegions([64, 32], 64), 10, 8, 4), 3)).toEqual([true, true, true]);
    expect(secondaryChunkParity(planIndirectLightDispatches(3, planRegions([64, 32], 64), 32, 8, 4), 3)).toEqual([false, false, false]);
    // A plan whose slices disagree is reported as such (the stage then
    // gathers); Godot’s loop gives every slice the same chunk count.
    const mixed = [
      ...planIndirectLightDispatches(1, regions, 10, 8, 4),
      ...planIndirectLightDispatches(1, regions, 8, 8, 4).map((d) => ({ ...d, atlasSlice: 1, params: { ...d.params, atlasSlice: 1 } })),
    ];
    expect(secondaryChunkParity(mixed, 2)).toEqual([true, false]);
  });

  it('planLightProbeDispatches / planPackL1Dispatches write the fields their kernels read', () => {
    const probes = planLightProbeDispatches(300, 150, 8);
    expect(probes.map((p) => [p.rayFrom, p.rayTo, p.rayCount, p.probeCount])).toEqual([
      [0, 64, 150, 300],
      [64, 128, 150, 300],
      [128, 150, 150, 300],
    ]);
    expect(probes[0]).toEqual({ atlasSlice: 0, rayCount: 150, rayFrom: 0, rayTo: 64, regionOfs: [0, 0], probeCount: 300, denoiserRange: 8 });
    const pack = planPackL1Dispatches(2, 8);
    expect(pack).toEqual([
      { atlasSlice: 0, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
      { atlasSlice: 1, rayCount: 0, rayFrom: 0, rayTo: 0, regionOfs: [0, 0], probeCount: 0, denoiserRange: 8 },
    ]);
  });

  it('probe buffer decode: 9 × rgba per probe → 9 × rgb (alpha dropped, order kept)', () => {
    expect(PROBE_BUFFER_STRIDE).toBe(144); // sizeof(float) * 4 * 9
    const raw = new Float32Array(2 * 36);
    for (let i = 0; i < raw.length; i++) raw[i] = i + 1;
    const sh = decodeProbeSh(raw.buffer, 2);
    expect(sh).toHaveLength(2 * 27);
    // probe 0: coefficient 1 (L1n1) keeps its rgb and loses alpha.
    expect(Array.from(sh.slice(3, 6))).toEqual([5, 6, 7]);
    // probe 1 starts at float 36 → coefficient 0 rgb.
    expect(Array.from(sh.slice(27, 30))).toEqual([37, 38, 39]);
    expect(() => decodeProbeSh(new Float32Array(35), 1)).toThrow(RangeError);
    expect(probePositionsXyz(new Float32Array([1, 2, 3, 0, 4, 5, 6, 0]))).toEqual(new Float32Array([1, 2, 3, 4, 5, 6]));
  });

  it('environment panorama: rgba16f by default, rgba32f only with float32-filterable (ADR-0006)', () => {
    expect(environmentTextureFormat({ features: new Set() } as unknown as GPUDevice)).toBe('rgba16float');
    expect(environmentTextureFormat({ features: new Set(['float32-filterable']) } as unknown as GPUDevice)).toBe('rgba32float');
    expect(ENVIRONMENT_FALLBACK_SIZE).toEqual([8, 8]);
  });

  it('environment panorama packing: rgb or rgba in, rows padded to 256 B', () => {
    // 2×2 rgb: 2 texels × 8 B = 16 B per row → padded to 256 B = 128 words.
    const rgb = { width: 2, height: 2, data: new Float32Array([1, 2, 3, 4, 5, 6, 0.5, -0.25, 7, 8, 9, 10]) };
    const packed = packEnvironmentRgba16F(rgb);
    expect(packed.bytesPerRow).toBe(256);
    expect(packed.data).toHaveLength(128 * 2);
    const words = (row: number, col: number) => Array.from(packed.data.subarray(row * 128 + col * 4, row * 128 + col * 4 + 4));
    // f16 bit patterns as independent reference values (1 = 0x3c00, 2 = 0x4000, …).
    expect(words(0, 0)).toEqual([0x3c00, 0x4000, 0x4200, 0x3c00]); // rgb → alpha 1
    expect(words(0, 1)).toEqual([0x4400, 0x4500, 0x4600, 0x3c00]);
    expect(words(1, 0).map(f16ToF32)).toEqual([0.5, -0.25, 7, 1]);
    // Row padding is zero.
    expect(Array.from(packed.data.subarray(3 * 4, 128))).toEqual(Array(116).fill(0));

    // rgba input keeps its alpha; a 64-wide image needs no padding (512 B rows).
    const rgba = { width: 2, height: 1, data: new Float32Array(2 * 4).fill(0.25) };
    rgba.data[3] = 0.75;
    const wide = { ...rgba, width: 64, data: new Float32Array(64 * 4).fill(0.25) };
    expect(packEnvironmentRgba16F(wide).bytesPerRow).toBe(512);
    expect(Array.from(packEnvironmentRgba16F(rgba).data.subarray(0, 8)).map(f16ToF32)).toEqual([0.25, 0.25, 0.25, 0.75, 0.25, 0.25, 0.25, 0.25]);

    // rgba32float: 16 B texels, same rule.
    const f32 = packEnvironmentRgba32F({ width: 3, height: 1, data: new Float32Array([1, 2, 3, 0.5, 4, 5, 6, 1, 7, 8, 9, 0.25]) });
    expect(f32.bytesPerRow).toBe(256);
    expect(Array.from(f32.data.subarray(0, 12))).toEqual([1, 2, 3, 0.5, 4, 5, 6, 1, 7, 8, 9, 0.25]);

    expect(() => packEnvironmentRgba16F({ width: 2, height: 2, data: new Float32Array(5) })).toThrow(/rgb \(3\) or rgba \(4\)/);
    expect(() => packEnvironmentRgba16F({ width: 0, height: 2, data: new Float32Array(0) })).toThrow(/positive integer size/);
  });

  it('resolveIndirectOptions: Godot’s LightmapGI defaults, the node’s rules', () => {
    expect(resolveIndirectOptions({})).toEqual({
      bounces: 3,
      bounceIndirectEnergy: 1,
      textureForBounces: true,
      raysPerPass: 4,
      probeQuality: 'medium',
      bakeDirectionalSH: false,
    });
    // probeQuality falls back to the lightmap preset.
    expect(resolveIndirectOptions({ quality: 'low' }).probeQuality).toBe('low');
    expect(resolveIndirectOptions({ quality: 'low', probeQuality: 'ultra' }).probeQuality).toBe('ultra');
    expect(resolveIndirectOptions({ bounces: 0 }).bounces).toBe(0);
    expect(resolveIndirectOptions({ bounces: MAX_BOUNCES, textureForBounces: false, raysPerPass: 64, bakeDirectionalSH: true })).toMatchObject({
      bounces: 16,
      textureForBounces: false,
      raysPerPass: 64,
      bakeDirectionalSH: true,
    });
    // LightmapGI::set_bounces: ERR_FAIL_COND(p_bounces < 0 || p_bounces > 16)
    for (const bounces of [-1, 17, 1.5, NaN]) {
      expect(() => resolveIndirectOptions({ bounces })).toThrow(/bounces/);
    }
    expect(() => resolveIndirectOptions({ bounceIndirectEnergy: -1 })).toThrow(/bounceIndirectEnergy/);
    expect(() => resolveIndirectOptions({ bounceIndirectEnergy: Number.NaN })).toThrow(/bounceIndirectEnergy/);
    expect(() => resolveIndirectOptions({ raysPerPass: 0 })).toThrow(/raysPerPass/);
  });
});

/* ------------------------------------------------------------------ */
/* Test doubles                                                         */
/* ------------------------------------------------------------------ */

function decodeParams(bytes: Uint8Array): {
  atlasSlice: number;
  rayCount: number;
  rayFrom: number;
  rayTo: number;
  regionOfs: [number, number];
  probeCount: number;
  denoiserRange: number;
} {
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

function fakeTexture(recorder: FakeGpuRecorder, label: string, format: GPUTextureFormat, layers = 1): FakeTexture {
  return recorder.device.createTexture({
    label,
    size: { width: 64, height: 32, depthOrArrayLayers: layers },
    format,
    usage: 0,
  }) as unknown as FakeTexture;
}

/** A GpuBake with only what the indirect stages touch. */
function fakeGpuBake(recorder: FakeGpuRecorder, atlasSize: [number, number], atlasSlices: number): {
  gpu: GpuBake;
  registry: GpuResourceRegistry;
} {
  const registry = new GpuResourceRegistry(recorder.device);
  const gpu = {
    device: recorder.device,
    registry,
    atlasSize,
    atlasSlices,
    accel: {} as AccelStructures,
    bakeParameters: {} as GpuBakeParameters,
    albedoTex: fakeTexture(recorder, 'albedo', 'rgba8unorm'),
    emissionTex: fakeTexture(recorder, 'emission', 'rgba16float'),
    baseLayout: {} as GPUBindGroupLayout,
    baseBindGroup: {} as GPUBindGroup,
    // Two slots for a long chunk loop: proves the ring is marked synced
    // after every dispatch (ParamsRing throws rather than wrap).
    ring: new ParamsRing(recorder.device, 2, registry),
    paramsLayout: {} as GPUBindGroupLayout,
    paramsBindGroup: {} as GPUBindGroup,
    clusterAabbOffsetU32: 40,
  } as unknown as GpuBake;
  return { gpu, registry };
}

/** Compact event trace of the whole log, error-scope bookkeeping removed. */
function trace(recorder: FakeGpuRecorder): string[] {
  return recorder.log
    .filter((e) => e.t !== 'scope')
    .map((e) => {
      switch (e.t) {
        case 'write':
          return 'write';
        case 'bind':
          return `bind${e.group}`;
        case 'dispatch':
          return 'dispatch';
        case 'submit':
          return 'submit';
        case 'workDone':
          return 'workDone';
        case 'copyBuffer':
          return `copyBuffer(${e.size})`;
        default:
          return e.t;
      }
    });
}

/**
 * One chunk as the real driver encodes it: base set, kernel I/O, the Params
 * write (while binding group 2), the dispatch, the submit, and the await
 * before the step callback.
 */
const CHUNK_TRACE = ['bind0', 'bind1', 'write', 'bind2', 'dispatch', 'submit', 'workDone'];

const ATLAS: [number, number] = [64, 32];
const ONE_REGION = planRegions(ATLAS, 64); // (0,0,64,32) → 8 × 4 workgroups

interface SecondaryFixture {
  recorder: FakeGpuRecorder;
  gpu: GpuBake;
  registry: GpuResourceRegistry;
  position: FakeTexture;
  normal: FakeTexture;
  lightSource: FakeTexture;
  lightAccum: FakeTexture;
  lightDest: FakeTexture;
  environment: ReturnType<typeof createEnvironmentTexture>;
}

function secondaryFixture(slices = 1): SecondaryFixture {
  const recorder = recordingDevice();
  const { gpu, registry } = fakeGpuBake(recorder, ATLAS, slices);
  return {
    recorder,
    gpu,
    registry,
    position: fakeTexture(recorder, 'gbuffer-position', 'rgba32float'),
    normal: fakeTexture(recorder, 'gbuffer-normal', 'rgba16float'),
    lightSource: fakeTexture(recorder, 'light-source', 'rgba16float'),
    lightAccum: fakeTexture(recorder, 'light-accum', 'rgba16float'),
    lightDest: fakeTexture(recorder, 'light-dest', 'rgba16float'),
    environment: createEnvironmentTexture(gpu, undefined),
  };
}

function runSecondary(f: SecondaryFixture, overrides: Partial<Parameters<typeof runIndirectLightStage>[1]> = {}) {
  return runIndirectLightStage(f.gpu, {
    rayCount: 10,
    denoiserRange: 1,
    regions: ONE_REGION,
    raysPerPass: 4,
    gbuffer: { position: f.position, normal: f.normal } as unknown as Parameters<typeof runIndirectLightStage>[1]['gbuffer'],
    lightSource: f.lightSource as unknown as GPUTexture,
    accumPair: [f.lightAccum as unknown as GPUTexture, f.lightDest as unknown as GPUTexture],
    environment: f.environment,
    textureForBounces: true,
    shLightmaps: false,
    onDispatch: () => undefined,
    ...overrides,
  });
}

/** The texture behind a bind-group entry of a recorded descriptor. */
function entryTexture(recorder: FakeGpuRecorder, label: string, index: number, binding: number): FakeTexture {
  const descriptor = recorder.bindGroups.filter((b) => b.label === label)[index]!;
  const resource = [...descriptor.entries].find((e) => e.binding === binding)!.resource as unknown as { texture: FakeTexture };
  return resource.texture;
}

/* ------------------------------------------------------------------ */
/* 2. The secondary stage on a recording device                        */
/* ------------------------------------------------------------------ */

describe('runIndirectLightStage — ray-chunked ping-pong accumulation', () => {
  it('submits every ray chunk on its own, awaiting the GPU in between, with Godot’s push constant', async () => {
    const f = secondaryFixture();
    const progress: Array<[number, number]> = [];
    const out = await runSecondary(f, { onDispatch: (count, total) => progress.push([count, total]) });

    // 10 rays in chunks of 4 → 3 dispatches, each its own submit + await.
    expect(trace(f.recorder)).toEqual([...CHUNK_TRACE, ...CHUNK_TRACE, ...CHUNK_TRACE]);
    expect(progress).toEqual([
      [1, 3],
      [2, 3],
      [3, 3],
    ]);
    expect(out.dispatches).toBe(3);

    const writes = f.recorder.log.filter((e) => e.t === 'write');
    expect(writes.map((w) => (w.t === 'write' ? decodeParams(w.head) : null))).toEqual([
      { atlasSlice: 0, rayCount: 10, rayFrom: 0, rayTo: 4, regionOfs: [0, 0], probeCount: 0, denoiserRange: 1 },
      { atlasSlice: 0, rayCount: 10, rayFrom: 4, rayTo: 8, regionOfs: [0, 0], probeCount: 0, denoiserRange: 1 },
      { atlasSlice: 0, rayCount: 10, rayFrom: 8, rayTo: 10, regionOfs: [0, 0], probeCount: 0, denoiserRange: 1 },
    ]);
    // Every dispatch binds group 2 at its own ring write, and the ring never
    // wraps although it has two slots for three chunks.
    const group2 = f.recorder.log.filter((e) => e.t === 'bind' && e.group === 2);
    expect(group2.map((b) => (b.t === 'bind' ? b.dynamic : undefined))).toEqual(writes.map((w) => (w.t === 'write' ? w.offset : 0)));
    // 64×32 region → 8 × 4 workgroups.
    expect(f.recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? [d.encoder, d.x, d.y] : null))).toEqual([
      ['lm_secondary-s0-0-0-r0', 8, 4],
      ['lm_secondary-s0-0-0-r4', 8, 4],
      ['lm_secondary-s0-0-0-r8', 8, 4],
    ]);
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('ping-pongs PER SLICE: each slice’s chunk k reads what its chunk k−1 wrote, starting from the direct lightmap', async () => {
    const f = secondaryFixture(2); // TWO slices
    const group1 = () => f.recorder.log.filter(isBind).filter((e) => e.group === 1 && e.pass === 'compute');

    // 10 rays → 3 chunks per slice, two slices: 6 dispatches. The parity
    // runs PER SLICE — forward, backward, forward, then forward again for
    // the next slice, whose texels the first slice's chunks never wrote.
    const progress: Array<[number, number]> = [];
    const odd = await runSecondary(f, {
      onDispatch: (count, total) => progress.push([count, total]),
    });
    expect(trace(f.recorder)).toEqual(Array.from({ length: 6 }, () => CHUNK_TRACE).flat());
    expect(progress).toEqual([
      [1, 6],
      [2, 6],
      [3, 6],
      [4, 6],
      [5, 6],
      [6, 6],
    ]);
    expect(odd.dispatches).toBe(6);
    const binds = group1();
    const forward = binds[0]!.bindGroup;
    const backward = binds[1]!.bindGroup;
    expect(new Set(binds.map((b) => b.bindGroup))).toEqual(new Set([forward, backward]));
    expect(binds.map((b) => (b.bindGroup === forward ? 'F' : 'B'))).toEqual(['F', 'B', 'F', 'F', 'B', 'F']);
    // An odd chunk count per slice leaves EVERY slice’s sum in light_dest.
    expect(odd.accum).toBe(f.lightDest);
    expect(odd.stale).toBe(f.lightAccum);
    // Godot’s loop order: slice 0’s chunks, then slice 1’s.
    expect(f.recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? d.encoder : ''))).toEqual([
      'lm_secondary-s0-0-0-r0',
      'lm_secondary-s0-0-0-r4',
      'lm_secondary-s0-0-0-r8',
      'lm_secondary-s1-0-0-r0',
      'lm_secondary-s1-0-0-r4',
      'lm_secondary-s1-0-0-r8',
    ]);

    // The two kernel-I/O sets: forward reads accum (the direct lightmap) →
    // writes dest, backward the reverse; the rest is shared.
    expect(entryTexture(f.recorder, 'lm_secondary-io', 0, 4)).toBe(f.lightAccum);
    expect(entryTexture(f.recorder, 'lm_secondary-io', 0, 0)).toBe(f.lightDest);
    expect(entryTexture(f.recorder, 'lm_secondary-io', 1, 4)).toBe(f.lightDest);
    expect(entryTexture(f.recorder, 'lm_secondary-io', 1, 0)).toBe(f.lightAccum);
    for (const index of [0, 1]) {
      expect(entryTexture(f.recorder, 'lm_secondary-io', index, 1)).toBe(f.lightSource);
      expect(entryTexture(f.recorder, 'lm_secondary-io', index, 2)).toBe(f.position);
      expect(entryTexture(f.recorder, 'lm_secondary-io', index, 3)).toBe(f.normal);
      const environment = [...f.recorder.bindGroups.filter((b) => b.label === 'lm_secondary-io')[index]!.entries].find((e) => e.binding === 5)!
        .resource as unknown as { texture: FakeTexture };
      expect(environment.texture).toBe(f.environment.texture);
    }

    // An even number of chunks per slice leaves them all in light_accum.
    const even = await runSecondary(f, { rayCount: 8 });
    expect(even.accum).toBe(f.lightAccum);
    expect(even.stale).toBe(f.lightDest);
  });

  it('gatherLiveSlices copies exactly the slices whose sum ended in the destination back into the accumulator', async () => {
    const recorder = recordingDevice();
    const accum = fakeTexture(recorder, 'light-accum', 'rgba16float', 3);
    const dest = fakeTexture(recorder, 'light-dest', 'rgba16float', 3);
    const pair = [accum as unknown as GPUTexture, dest as unknown as GPUTexture] as const;
    await gatherLiveSlices(recorder.device, pair, [false, true, true], { width: 64, height: 32 });
    const copies = recorder.log.filter((e) => e.t === 'copyTexture');
    expect(copies).toHaveLength(2);
    for (const copy of copies) {
      expect(copy.t === 'copyTexture' && [copy.from, copy.to, copy.encoder]).toEqual([dest, accum, 'lm_secondary-gather']);
    }
    expect(trace(recorder)).toEqual(['copyTexture', 'copyTexture', 'submit', 'workDone']);
    // Nothing to gather: an empty command buffer, still one submit.
    const idle = recordingDevice();
    await gatherLiveSlices(idle.device, pair, [false, false, false], { width: 64, height: 32 });
    expect(trace(idle)).toEqual(['submit', 'workDone']);
  });

  it('builds the secondary pipeline exactly as the kernel contract says (DESIGN §5, ADR-0015)', async () => {
    const f = secondaryFixture();
    await runSecondary(f, { textureForBounces: false, shLightmaps: true });

    const pipeline = f.recorder.pipelines.find((p) => p.label === 'lm_secondary') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.entryPoint).toBe('main');
    expect(pipeline.compute.constants).toEqual({
      cluster_aabb_offset_u32: 40,
      USE_SH_LIGHTMAPS: 1,
      USE_LIGHT_TEXTURE_FOR_BOUNCES: 0,
    });

    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_secondary-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 1, 2, 3, 4, 5]);
    expect([...layout.entries].map((e) => JSON.stringify((e as { storageTexture?: unknown; texture?: unknown }).storageTexture ?? (e as { texture?: unknown }).texture))).toEqual([
      JSON.stringify({ access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' }), // dest_light
      JSON.stringify({ sampleType: 'float', viewDimension: '2d-array' }), // source_light
      JSON.stringify({ sampleType: 'unfilterable-float', viewDimension: '2d-array' }), // source_position
      JSON.stringify({ sampleType: 'float', viewDimension: '2d-array' }), // source_normal
      JSON.stringify({ sampleType: 'float', viewDimension: '2d-array' }), // accum_light (the sampled ping-pong source)
      JSON.stringify({ sampleType: 'float' }), // environment
    ]);
  });

  it('stops at the chunk boundary when the step callback throws (cancellation)', async () => {
    const f = secondaryFixture();
    const stop = new Error('aborted by onProgress');
    const error = await runSecondary(f, {
      onDispatch: (count) => {
        if (count === 2) throw stop;
      },
    }).catch((e: unknown) => e);
    expect(error).toBe(stop);
    expect(trace(f.recorder)).toEqual([...CHUNK_TRACE, ...CHUNK_TRACE]);
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('rejects with GpuValidationError on the first GPU error, even when raised mid-pass', async () => {
    const f = secondaryFixture();
    const error = await runSecondary(f, {
      onDispatch: (count) => {
        if (count === 1) f.recorder.failNextScope('lm_secondary: bind group is invalid');
      },
    }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as Error).message).toBe('Indirect-light stage GPU validation error: lm_secondary: bind group is invalid');
    expect(f.recorder.scopeDepth()).toBe(0);
  });
});

/* ------------------------------------------------------------------ */
/* 3. The light-probe stage on a recording device                      */
/* ------------------------------------------------------------------ */

describe('runLightProbesStage — ray-chunked buffer accumulation + readback', () => {
  const PROBES = 100;

  function probePositions(count: number): Float32Array {
    const out = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      out[i * 4] = i;
      out[i * 4 + 1] = 2;
      out[i * 4 + 2] = 3;
    }
    return out;
  }

  function fixture() {
    const recorder = recordingDevice();
    const { gpu, registry } = fakeGpuBake(recorder, ATLAS, 1);
    const lightSource = fakeTexture(recorder, 'light-source', 'rgba16float');
    return {
      recorder,
      gpu,
      registry,
      lightSource,
      environment: createEnvironmentTexture(gpu, undefined),
      run: (overrides: Partial<Parameters<typeof runLightProbesStage>[1]> = {}) =>
        runLightProbesStage(gpu, {
          probePositions: probePositions(PROBES),
          probeRayCount: 150,
          raysPerPass: DEFAULT_RAYS_PER_PROBE_PASS,
          denoiserRange: 1,
          lightSource: lightSource as unknown as GPUTexture,
          environment: createEnvironmentTexture(gpu, undefined),
          textureForBounces: true,
          onDispatch: () => undefined,
          ...overrides,
        }),
    };
  }

  it('dispatches one chunk per submit (64 rays each), then copies the probe buffer out and frees it', async () => {
    const f = fixture();
    const progress: Array<[number, number]> = [];
    const out = await f.run({ onDispatch: (i, n) => progress.push([i, n]) });

    // 150 probe rays in chunks of 64 → 3 dispatches, then the readback copy.
    expect(trace(f.recorder)).toEqual([...CHUNK_TRACE, ...CHUNK_TRACE, ...CHUNK_TRACE, 'copyBuffer(14400)', 'submit', 'workDone']);
    expect(progress).toEqual([
      [0, 3],
      [1, 3],
      [2, 3],
    ]);

    const writes = f.recorder.log.filter((e) => e.t === 'write');
    expect(writes.map((w) => (w.t === 'write' ? decodeParams(w.head) : null))).toEqual([
      { atlasSlice: 0, rayCount: 150, rayFrom: 0, rayTo: 64, regionOfs: [0, 0], probeCount: PROBES, denoiserRange: 1 },
      { atlasSlice: 0, rayCount: 150, rayFrom: 64, rayTo: 128, regionOfs: [0, 0], probeCount: PROBES, denoiserRange: 1 },
      { atlasSlice: 0, rayCount: 150, rayFrom: 128, rayTo: 150, regionOfs: [0, 0], probeCount: PROBES, denoiserRange: 1 },
    ]);
    // 100 probes at one invocation each → division_round_up(100, 64) = 2 workgroups.
    expect(f.recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? [d.encoder, d.x, d.y] : null))).toEqual([
      ['lm_light_probes-r0', 2, 1],
      ['lm_light_probes-r64', 2, 1],
      ['lm_light_probes-r128', 2, 1],
    ]);

    // The probe buffer: 144 B per probe, copied out whole, then freed.
    const buffer = f.recorder.buffers.find((b) => b.descriptor.label === 'lightmapper-light-probes')!;
    expect(buffer.descriptor.size).toBe(PROBES * PROBE_BUFFER_STRIDE);
    expect(buffer.descriptor.usage).toBe(0x80 | 0x4); // STORAGE | COPY_SRC
    expect(buffer.destroyed).toBe(1);

    // Decoded result: positions + 27 SH floats per probe (zeros from the fake).
    expect(out).not.toBeNull();
    expect(out!.positions).toHaveLength(PROBES * 3);
    expect(Array.from(out!.positions.slice(0, 6))).toEqual([0, 2, 3, 1, 2, 3]);
    expect(out!.sh9).toHaveLength(PROBES * 27);
    expect(f.recorder.scopeDepth()).toBe(0);
  });

  it('builds the light-probe pipeline exactly as the kernel contract says (DESIGN §5)', async () => {
    const f = fixture();
    await f.run({ textureForBounces: false });

    const pipeline = f.recorder.pipelines.find((p) => p.label === 'lm_light_probes') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.entryPoint).toBe('main');
    expect(pipeline.compute.constants).toEqual({ cluster_aabb_offset_u32: 40, USE_LIGHT_TEXTURE_FOR_BOUNCES: 0 });

    const layout = f.recorder.bindGroupLayouts.find((l) => l.label === 'lm_light_probes-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 1, 2]);
    expect(JSON.stringify([...layout.entries][0]!.buffer)).toBe(JSON.stringify({ type: 'storage' })); // read_write light_probes
    const io = f.recorder.bindGroups.find((b) => b.label === 'lm_light_probes-io')!;
    expect([...io.entries].map((e) => e.binding)).toEqual([0, 1, 2]);
  });

  it('resolves to null without touching the GPU when the scene has no probes', async () => {
    const f = fixture();
    expect(await f.run({ probePositions: new Float32Array(0) })).toBeNull();
    expect(f.recorder.log.filter((e) => e.t !== 'scope')).toEqual([]);
  });

  it('stops at the chunk boundary on cancellation; a GPU error rejects with its stage', async () => {
    const f = fixture();
    const stop = new Error('aborted by onProgress');
    expect(
      await f.run({
        onDispatch: (i) => {
          if (i === 1) throw stop;
        },
      }).catch((e: unknown) => e),
    ).toBe(stop);
    expect(trace(f.recorder)).toEqual([...CHUNK_TRACE, ...CHUNK_TRACE]);

    const g = fixture();
    const error = await g
      .run({
        onDispatch: (i) => {
          if (i === 0) g.recorder.failNextScope('lm_light_probes: invalid');
        },
      })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as Error).message).toBe('Light-probes stage GPU validation error: lm_light_probes: invalid');
    expect(g.recorder.scopeDepth()).toBe(0);
  });
});

/* ------------------------------------------------------------------ */
/* 4. The pack-L1 stage on a recording device                          */
/* ------------------------------------------------------------------ */

describe('runPackL1Stage — one compute list, one dispatch per slice', () => {
  it('dispatches every slice in a single submit over the whole atlas, region_ofs = 0', async () => {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 3);
    // The pack pass writes one Params per slice into a single submit — the
    // ring must hold all of them (createGpuBake sizes it 2 × slices).
    (gpu as { ring?: ParamsRing }).ring!.destroy();
    Object.assign(gpu, { ring: new ParamsRing(recorder.device, 256, new GpuResourceRegistry(recorder.device)) });
    const source = fakeTexture(recorder, 'light-accum', 'rgba16float', 12);
    const dest = fakeTexture(recorder, 'light-dest', 'rgba16float', 12);
    await runPackL1Stage(gpu, { source: source as unknown as GPUTexture, dest: dest as unknown as GPUTexture, denoiserRange: 8 });

    expect(trace(recorder)).toEqual(['bind0', 'bind1', 'write', 'bind2', 'dispatch', 'write', 'bind2', 'dispatch', 'write', 'bind2', 'dispatch', 'submit', 'workDone']);
    const writes = recorder.log.filter((e) => e.t === 'write');
    expect(writes.map((w) => (w.t === 'write' ? decodeParams(w.head).atlasSlice : -1))).toEqual([0, 1, 2]);
    expect(recorder.log.filter((e) => e.t === 'dispatch').map((d) => (d.t === 'dispatch' ? [d.x, d.y] : null))).toEqual([
      [8, 4],
      [8, 4],
      [8, 4],
    ]);
    expect(entryTexture(recorder, 'lm_pack_l1-io', 0, 1)).toBe(source);
    expect(entryTexture(recorder, 'lm_pack_l1-io', 0, 0)).toBe(dest);
    const layout = recorder.bindGroupLayouts.find((l) => l.label === 'lm_pack_l1-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 1]);
    const pipeline = recorder.pipelines.find((p) => p.label === 'lm_pack_l1') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.entryPoint).toBe('main');
    // No override constant: the shared include declares
    // cluster_aabb_offset_u32, but nothing this kernel runs uses it, so it is
    // not in the module's interface — naming it invalidates the pipeline
    // (the recording fake reports that through the error scope, as Dawn does;
    // the first SH bake on a real device found the fault).
    expect(pipeline.compute.constants).toBeUndefined();
    expect(recorder.scopeDepth()).toBe(0);
  });
});

describe('the recording fake applies the pipeline-constant rule', () => {
  it('shaderInterfaceOverrides: what the entry point reaches, and nothing else', () => {
    // lm_pack_l1 never traces: the shared include's cluster override is declared, not in the interface.
    expect(shaderInterfaceOverrides(lmPackL1)).toEqual(new Set());
    // The secondary kernel's own variant constants, and (it traces) the cluster offset.
    const secondary = shaderInterfaceOverrides(lmSecondary);
    for (const name of ['USE_SH_LIGHTMAPS', 'USE_LIGHT_TEXTURE_FOR_BOUNCES', 'cluster_aabb_offset_u32']) {
      expect(secondary.has(name), name).toBe(true);
    }
    // An override only a dead function reads is not in the interface; a const built from one is followed.
    const synthetic = `
override DEAD: u32 = 0u;
override ALIVE: u32 = 1u;
const HALF = ALIVE / 2u;
fn dead() -> u32 { return DEAD; }
fn helper() -> u32 { return HALF; }
@compute @workgroup_size(1)
fn main() { _ = helper(); }
`;
    expect(shaderInterfaceOverrides(synthetic)).toEqual(new Set(['ALIVE']));
  });

  it('a pipeline naming a constant outside the interface fails its error scope, as on a real device', async () => {
    const recorder = recordingDevice();
    const device = recorder.device;
    const module = device.createShaderModule({ label: 'lm_unused', code: '@compute @workgroup_size(1)\nfn main() {}' });
    device.pushErrorScope('validation');
    device.createComputePipeline({
      label: 'lm_unused',
      layout: 'auto',
      compute: { module, entryPoint: 'main', constants: { cluster_aabb_offset_u32: 4 } },
    });
    // (The fake resolves the scope with the message, as a browser does; the
    // driver's withGpuValidation turns it into a rejection.)
    await expect(device.popErrorScope()).resolves.toMatchObject({
      message: expect.stringContaining('Pipeline overridable constant "cluster_aabb_offset_u32" not found in [ShaderModule "lm_unused"]'),
    });
    // … while a constant the entry point reaches is accepted.
    device.pushErrorScope('validation');
    const used = device.createShaderModule({ code: 'override SCALE: f32 = 1.0;\n@compute @workgroup_size(1)\nfn main() { _ = SCALE; }' });
    device.createComputePipeline({ layout: 'auto', compute: { module: used, entryPoint: 'main', constants: { SCALE: 2 } } });
    expect(await device.popErrorScope()).toBeNull();
  });
});

/* ------------------------------------------------------------------ */
/* 5. The environment texture                                          */
/* ------------------------------------------------------------------ */

describe('createEnvironmentTexture — Godot’s "env" block (ADR-0006)', () => {
  it('without a panorama: the 8×8 black fallback, nothing uploaded', () => {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 1);
    const env = createEnvironmentTexture(gpu, undefined);
    expect(env).toMatchObject({ format: 'rgba16float', width: 8, height: 8 });
    expect(env.texture).toBe(recorder.textures.find((t) => t.descriptor.label === 'lightmapper-environment'));
    expect(descriptorOf(env.texture)).toMatchObject({ format: 'rgba16float', size: { width: 8, height: 8, depthOrArrayLayers: 1 } });
    expect(recorder.log.filter((e) => e.t !== 'scope')).toEqual([]); // zero-initialized, like Godot's black fill
  });

  it('a float panorama keeps its size and is uploaded as rgba16f — rgba32f where float32-filterable is enabled', () => {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 1);
    const panorama = { width: 128, height: 64, data: new Float32Array(128 * 64 * 3) };
    const env = createEnvironmentTexture(gpu, panorama);
    expect(env).toMatchObject({ format: 'rgba16float', width: 128, height: 64 });

    recorder.features.add('float32-filterable');
    const f32 = createEnvironmentTexture(gpu, panorama);
    expect(f32.format).toBe('rgba32float');
    expect(descriptorOf(f32.texture)).toMatchObject({ format: 'rgba32float', size: { width: 128, height: 64, depthOrArrayLayers: 1 } });
  });

  it('an ImageBitmap goes through copyExternalImageToTexture with RENDER_ATTACHMENT usage', () => {
    const recorder = recordingDevice();
    const { gpu } = fakeGpuBake(recorder, ATLAS, 1);
    const bitmap = { width: 256, height: 128, close: () => undefined } as unknown as ImageBitmap;
    const env = createEnvironmentTexture(gpu, bitmap);
    expect(env).toMatchObject({ format: 'rgba16float', width: 256, height: 128 });
    expect(recorder.log.filter((e) => e.t === 'externalCopy')).toHaveLength(1);
    expect(descriptorOf(env.texture)).toMatchObject({ usage: 0x4 | 0x2 | 0x10 }); // TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT
  });
});

/* ------------------------------------------------------------------ */
/* 6. bakeIndirectLight end to end (fake device + inline accel build)  */
/* ------------------------------------------------------------------ */

/** The 64² quad packs into a 128² atlas, one slice. */
const QUAD_ATLAS: [number, number] = [128, 128];

function submits(recorder: FakeGpuRecorder, prefix: string): number {
  return recorder.log.filter((e) => e.t === 'submit' && e.encoder?.startsWith(prefix)).length;
}

function labelOf(obj: { descriptor?: { label?: string } }): string | undefined {
  return obj.descriptor?.label;
}

describe('bakeIndirectLight — G-buffer → primary → secondary → probes, resource contract', () => {
  it('bakes the fixture quad with Godot’s step sequence through "Retrieving textures"', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: Array<[number, string]> = [];
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64, // 2×2 regions on the 128² atlas
        quality: 'low', // 32 lightmap rays, 64 probe rays
        raysPerPass: 32, // … in one chunk
        bounces: 1,
        onProgress: (fraction, message) => {
          messages.push([fraction, message]);
          return true;
        },
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;

      expect(result.atlasSize).toEqual(QUAD_ATLAS);
      expect(result.atlasSlices).toBe(1);
      expect(result.meshRects).toHaveLength(1);
      expect(result.rayCount).toBe(32);
      expect(result.probeRayCount).toBe(64); // the low probe preset

      // Three light atlases + the probes.
      expect(result.lightmap.map((i) => [i.width, i.height, i.data.length])).toEqual([[128, 128, 128 * 128 * 4]]);
      expect(result.directLight.map((i) => i.data.length)).toEqual([128 * 128 * 4]);
      expect(result.lightSource.map((i) => i.data.length)).toEqual([128 * 128 * 4]);
      expect(result.probes).not.toBeNull();
      // No probe generation: Godot's 8 endpoint probes.
      expect(result.probes!.positions).toHaveLength(8 * 3);
      expect(result.probes!.sh9).toHaveLength(8 * 27);

      // Exactly Godot's p_step_function calls, in order.
      expect(messages.map(([, message]) => message)).toEqual([
        'Determining optimal atlas size',
        'Blitting albedo and emission',
        'Plotting mesh into acceleration structure 1/1',
        'Preparing shaders',
        'Un-occluding geometry',
        'Plot direct lighting',
        ...Array.from({ length: 4 }, (_, k) => `Plot direct lighting ${Math.trunc(((k + 1) * 100) / 4)}%`),
        'Integrate indirect lighting',
        ...Array.from({ length: 4 }, (_, k) => `Integrate indirect lighting ${Math.trunc(((k + 1) * 100) / 4)}%`),
        'Baking light probes',
        'Integrating light probes 0%', // one chunk of 64 rays: i = 0
        'Retrieving textures',
      ]);
      const fractions = Object.fromEntries(messages.map(([f, m]) => [m, f]));
      expect(fractions['Integrate indirect lighting']).toBe(0.6);
      expect(fractions['Integrate indirect lighting 100%']).toBeCloseTo(0.7, 10);
      expect(fractions['Baking light probes']).toBe(0.7);
      expect(fractions['Integrating light probes 0%']).toBe(0.7);
      expect(fractions['Retrieving textures']).toBe(0.9);

      // 4 regions × 1 chunk of the secondary pass, one probe chunk, the
      // final lightmap readback (the primary stage read its two atlases).
      expect(submits(recorder, 'lm_secondary-')).toBe(4);
      expect(submits(recorder, 'lm_light_probes-')).toBe(1);
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(3); // light_source, accum (primary), lightmap (final)
      expect(recorder.log.filter((e) => e.t === 'copyBuffer')).toHaveLength(1);
      expect(recorder.scopeDepth()).toBe(0);

      // Dead resources are freed as soon as their last consumer ran: the
      // stale half of the ping-pong pair (4 chunks → even → the sum stays
      // in light_accum), light_source_tex and the panorama after the
      // probes, the probe buffer after its readback. Everything else waits
      // for destroy(); the readbacks' staging buffers free themselves.
      // (Creation order: the registry lists what died when it was created.)
      expect(recorder.textures.filter((t) => t.destroyed !== 0).map(labelOf)).toEqual([
        'lightmapper-position', // the raster sources die with the unocclude pass
        'lightmapper-unocclude',
        'lightmapper-light-source', // after the probes
        'lightmapper-light-dest', // stale after the secondary pass
        'lightmapper-shadowmask-dummy', // the stand-in dies with the primary pass
        'lightmapper-environment',
      ]);
      expect(recorder.buffers.filter((b) => b.destroyed !== 0).map(labelOf)).toEqual([
        'lightmapper-readback-rgba16float-0', // light_source_tex (primary stage readback)
        'lightmapper-readback-rgba16float-0', // light_accum_tex
        'lightmapper-light-probes', // read back, then freed
        'lightmapper-light-probes-buffer', // … through this staging buffer
        'lightmapper-readback-rgba16float-0', // the final lightmap
      ]);
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
      expect(recorder.deviceDestroyed()).toBe(0); // a caller's device is never touched
      expect(result.probes!.sh9.length).toBe(8 * 27); // readbacks stay valid
    });
  });

  it('two atlas slices: every slice keeps its bounce light (the ping-pong parity is per slice)', async () => {
    // Three meshes of two lightmap sizes pack into two atlas slices. With
    // one ray chunk per slice the running sum of EACH ends in light_dest —
    // a global chunk count would leave slice 1 reading an empty texture and
    // return the lightmap from the texture slice 0's light was written away
    // from (the first version of the stage did exactly that; every texel of
    // a two-slice scene came back 0 or lost its bounce light).
    const threeQuads = (): BakeScene => {
      const scene = new BakeScene();
      for (const [x, hint] of [
        [0, [16, 16]],
        [3, [32, 32]],
        [7, [32, 32]],
      ] as const) {
        scene.addMesh({
          positions: new Float32Array([x, 0, 0, x + 1, 0, 0, x, 1, 0, x + 1, 1, 0]),
          indices: new Uint32Array([0, 2, 1, 1, 2, 3]),
          uv2: new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
          lightmapSizeHint: [...hint],
        });
      }
      return scene;
    };
    const readbackSources = (recorder: FakeGpuRecorder): string[] =>
      recorder.log
        .filter((e) => e.t === 'copy')
        .map((e) => ((e as { texture?: FakeTexture }).texture?.descriptor as { label?: string }).label ?? '?');

    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeIndirectLight(threeQuads(), { device: recorder.device, quality: 'low', raysPerPass: 32, regionSize: 4096 });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.atlasSlices).toBe(2);
      // slice 0: 1 chunk, slice 1: 1 chunk (odd each) → both sums in light_dest …
      expect(recorder.log.filter((e) => e.t === 'dispatch' && e.encoder?.startsWith('lm_secondary-')).map((d) => (d.t === 'dispatch' ? d.encoder : ''))).toEqual([
        'lm_secondary-s0-0-0-r0',
        'lm_secondary-s1-0-0-r0',
      ]);
      // … so the final lightmap is read from light_dest. (The first four
      // copies are the primary stage's readbacks, light_source and accum
      // per slice.)
      expect(readbackSources(recorder)).toEqual([
        'lightmapper-light-source',
        'lightmapper-light-source',
        'lightmapper-light-accum',
        'lightmapper-light-accum',
        'lightmapper-light-dest',
        'lightmapper-light-dest',
      ]);
      expect(result.lightmap).toHaveLength(2);
      result.destroy();
    });

    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      // Two chunks per slice (even) → both sums end in light_accum again.
      const result = await bakeIndirectLight(threeQuads(), { device: recorder.device, quality: 'low', raysPerPass: 16, regionSize: 4096 });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(recorder.log.filter((e) => e.t === 'dispatch' && e.encoder?.startsWith('lm_secondary-')).map((d) => (d.t === 'dispatch' ? d.encoder : ''))).toEqual([
        'lm_secondary-s0-0-0-r0',
        'lm_secondary-s0-0-0-r16',
        'lm_secondary-s1-0-0-r0',
        'lm_secondary-s1-0-0-r16',
      ]);
      expect(readbackSources(recorder).slice(4)).toEqual(['lightmapper-light-accum', 'lightmapper-light-accum']);
      result.destroy();
    });
  });

  it('bounces = 0 skips the secondary pass — but still bakes the probes (one bounce each)', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: string[] = [];
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        bounces: 0,
        onProgress: (_fraction, message) => (messages.push(message), true),
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(submits(recorder, 'lm_secondary-')).toBe(0);
      expect(submits(recorder, 'lm_light_probes-')).toBe(1);
      expect(messages).not.toContain('Integrate indirect lighting');
      expect(messages.slice(messages.indexOf('Plot direct lighting 100%') + 1)).toEqual([
        'Baking light probes',
        'Integrating light probes 0%',
        'Retrieving textures',
      ]);
      // The lightmap is the primary pass's accumulator, read back as is.
      expect(result.lightmap.map((i) => i.data.length)).toEqual([128 * 128 * 4]);
      expect(result.probes).not.toBeNull();
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('SH lightmaps: 4 accumulator layers, the pack pass after the probes, the packed texture read back', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        raysPerPass: 32,
        bounces: 1,
        bakeDirectionalSH: true,
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.directLight).toHaveLength(4); // raw L0 + L1 of the primary pass
      expect(result.lightmap).toHaveLength(4); // packed
      const accum = recorder.textures.find((t) => t.descriptor.label === 'lightmapper-light-accum')!;
      expect((accum.descriptor.size as GPUExtent3DDict).depthOrArrayLayers).toBe(4);
      expect(submits(recorder, 'lm_secondary-')).toBe(4);
      expect(submits(recorder, 'lm_pack_l1')).toBe(1);
      // 1 + 4 (primary stage: light_source + the SH accumulator) + 4 (the
      // packed lightmap) texture readbacks.
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(9);
      for (const label of ['lm_primary', 'lm_secondary']) {
        const pipeline = recorder.pipelines.find((p) => p.label === label) as GPUComputePipelineDescriptor;
        expect(pipeline.compute.constants).toMatchObject({ USE_SH_LIGHTMAPS: 1 });
      }
      // The pack pass names no override (see runPackL1Stage's test) — the
      // fake would have failed this bake otherwise.
      expect((recorder.pipelines.find((p) => p.label === 'lm_pack_l1') as GPUComputePipelineDescriptor).compute.constants).toBeUndefined();
      // 4 chunks → the sum stays in light_accum; the packed result is written
      // to the other one (light_dest). Neither dies before destroy().
      const packIo = recorder.bindGroups.find((b) => b.label === 'lm_pack_l1-io')!;
      const packSource = ([...packIo.entries].find((e) => e.binding === 1)!.resource as unknown as { texture: FakeTexture }).texture;
      const packDest = ([...packIo.entries].find((e) => e.binding === 0)!.resource as unknown as { texture: FakeTexture }).texture;
      expect(labelOf(packSource)).toBe('lightmapper-light-accum');
      expect(labelOf(packDest)).toBe('lightmapper-light-dest');
      expect([packSource.destroyed, packDest.destroyed]).toEqual([0, 0]);
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('textureForBounces reaches both indirect pipelines as the override constant', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        textureForBounces: false,
      });
      expect(result.ok).toBe(true);
      for (const label of ['lm_secondary', 'lm_light_probes']) {
        const pipeline = recorder.pipelines.find((p) => p.label === label) as GPUComputePipelineDescriptor;
        expect(pipeline.compute.constants).toMatchObject({ USE_LIGHT_TEXTURE_FOR_BOUNCES: 0 });
      }
      result.ok && result.destroy();
    });
  });

  it('a scene environment becomes the panorama texture of both indirect passes', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const scene = quadScene();
      scene.setEnvironment({ panorama: { width: 8, height: 4, data: new Float32Array(8 * 4 * 3).fill(0.5) }, rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1] });
      const result = await bakeIndirectLight(scene, { device: recorder.device, regionSize: 64, quality: 'low' });
      expect(result.ok).toBe(true);
      const environment = recorder.textures.find((t) => t.descriptor.label === 'lightmapper-environment')!;
      expect(environment.descriptor).toMatchObject({ format: 'rgba16float', size: { width: 8, height: 4, depthOrArrayLayers: 1 } });
      // Bound by the secondary pass and by the probe pass.
      for (const label of ['lm_secondary-io', 'lm_light_probes-io']) {
        const groups = recorder.bindGroups.filter((b) => b.label === label);
        const binding = label === 'lm_secondary-io' ? 5 : 2;
        for (const group of groups) {
          const resource = [...group.entries].find((e) => e.binding === binding)!.resource as unknown as { texture: FakeTexture };
          expect(resource.texture).toBe(environment);
        }
      }
      result.ok && result.destroy();
    });
  });

  it('invalid options fail before any work is done', async () => {
    const recorder = recordingDevice();
    await expect(bakeIndirectLight(quadScene(), { device: recorder.device, bounces: 17 })).rejects.toThrow(/bounces/);
    await expect(bakeIndirectLight(quadScene(), { device: recorder.device, raysPerPass: 0 })).rejects.toThrow(/raysPerPass/);
    expect(recorder.log).toEqual([]);
    expect(recorder.objects).toEqual([]);
  });

  it('cancels at a chunk boundary: { aborted }, no readback, every resource freed, no scope left open', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      let chunks = 0;
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        onProgress: (_fraction, message) => !(/^Integrate indirect lighting \d+%$/.test(message) && ++chunks === 3),
      });
      expect(result).toEqual({ ok: false, error: 'aborted' });
      expect(chunks).toBe(3);
      // 4 regions × 8 chunks (low: 32 rays, default 4 per pass): stopped after the 3rd.
      expect(submits(recorder, 'lm_secondary-')).toBe(3);
      expect(submits(recorder, 'lm_light_probes-')).toBe(0);
      // No probe readback and no final lightmap readback (the two copies are
      // the primary stage's own atlases, read before the indirect pass).
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(2);
      expect(recorder.log.filter((e) => e.t === 'copyBuffer')).toHaveLength(0);
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('a GPU validation error in the probe pass rejects and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const promise = bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        raysPerPass: 32,
        onProgress: (_fraction, message) => {
          if (message === 'Baking light probes') recorder.failNextScope('lm_light_probes: invalid');
          return true;
        },
      });
      await expect(promise).rejects.toThrow('Light-probes stage GPU validation error: lm_light_probes: invalid');
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('device lost during the secondary pass resolves to { deviceLost } and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeIndirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 64,
        quality: 'low',
        raysPerPass: 32,
        onProgress: (_fraction, message) => {
          if (message === 'Integrate indirect lighting 25%') recorder.loseDevice();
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
