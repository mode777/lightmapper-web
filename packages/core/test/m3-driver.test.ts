import { describe, expect, it } from 'vitest';
import {
  BakeScene,
  GpuValidationError,
  ParamsRing,
  QUALITY_RAY_COUNT,
  STRUCT_SIZES,
  bakeDirectLight,
  bakeGBuffer,
  clampRayCount,
  directLightProgress,
  planDirectLightDispatches,
  planRegions,
  runDirectLightStage,
  withGpuValidation,
  writeParams,
  type GpuBake,
  type GpuBakeParameters,
} from '../src/index.js';
import { GpuResourceRegistry } from '../src/driver/registry.js';
import type { GBufferTextures } from '../src/driver/stages/gbuffer.js';
import type { AccelStructures } from '../src/accel/accel.js';
import { quadScene, recordingDevice, withFakeAccelWorker, type FakeGpuRecorder, type FakeLogEntry, type FakeTexture } from './helpers/fake-gpu.js';

/**
 * M3 driver logic without a GPU:
 *   1. the primary pass planning (Godot `bake()` arithmetic — pure),
 *   2. the direct-light stage's dispatch loop on a recording fake device,
 *   3. `bakeDirectLight` end to end (G-buffer → primary) with the
 *      acceleration-structure worker faked — resource lifetime, cancellation,
 *      GPU validation errors and device loss.
 *
 * The fake (test/helpers/fake-gpu.ts `recordingDevice`) records what the real
 * driver encodes; it never computes, so nothing here says anything about
 * lighting values — that is `tools/verify-demo-remote.py` on software WebGPU.
 */

/* ------------------------------------------------------------------ */
/* 1. Planning                                                          */
/* ------------------------------------------------------------------ */

describe('direct-light planning (LightmapperRD::bake arithmetic, no device)', () => {
  it('ray counts are the register_types.cpp presets, clamped to 16–8192 like the push constant', () => {
    expect(QUALITY_RAY_COUNT).toEqual({ low: 32, medium: 128, high: 512, ultra: 2048 });
    expect(clampRayCount(1)).toBe(16);
    expect(clampRayCount(15)).toBe(16);
    expect(clampRayCount(16)).toBe(16);
    expect(clampRayCount(128)).toBe(128);
    expect(clampRayCount(8192)).toBe(8192);
    expect(clampRayCount(100000)).toBe(8192);
  });

  it('planRegions: nearest_power_of_2(region_size), x outer / y inner, clipped last column + row', () => {
    expect(planRegions([1024, 512])).toEqual([
      { x: 0, y: 0, w: 512, h: 512, groupsX: 64, groupsY: 64 },
      { x: 512, y: 0, w: 512, h: 512, groupsX: 64, groupsY: 64 },
    ]);
    expect(planRegions([1000, 700], 512).map((r) => [r.x, r.y, r.w, r.h, r.groupsX, r.groupsY])).toEqual([
      [0, 0, 512, 512, 64, 64],
      [0, 512, 512, 188, 64, 24], // division_round_up(188, 8) = 24
      [512, 0, 488, 512, 61, 64],
      [512, 512, 488, 188, 61, 24],
    ]);
    // The region size is rounded to a power of two first: 200 → 256.
    expect(planRegions([300, 200], 200).map((r) => [r.x, r.y, r.w, r.h, r.groupsX, r.groupsY])).toEqual([
      [0, 0, 256, 200, 32, 25],
      [256, 0, 44, 200, 6, 25],
    ]);
    // One workgroup per region at the kernel's 8×8 size.
    expect(planRegions([16, 8], 8).map((r) => [r.w, r.h, r.groupsX, r.groupsY])).toEqual([
      [8, 8, 1, 1],
      [8, 8, 1, 1],
    ]);
  });

  it('planDirectLightDispatches: every region of every slice, slices outer, Godot’s push constant', () => {
    const regions = planRegions([1024, 300], 512); // 512 + 512 wide, 300 high
    const plan = planDirectLightDispatches(2, regions, 128, 8);
    expect(plan.map((d) => [d.atlasSlice, d.region.x, d.region.y])).toEqual([
      [0, 0, 0],
      [0, 512, 0],
      [1, 0, 0],
      [1, 512, 0],
    ]);
    for (const d of plan) {
      const bytes = new Uint8Array(new ArrayBuffer(STRUCT_SIZES.params));
      writeParams(new DataView(bytes.buffer), 0, d.params);
      expect(decodeParams(bytes)).toEqual({
        atlasSlice: d.atlasSlice,
        rayCount: 128,
        rayFrom: 0, // the push constant is zero-initialized here
        rayTo: 0,
        regionOfs: [d.region.x, d.region.y],
        probeCount: 0,
        denoiserRange: 8,
      });
    }
  });

  it('directLightProgress copies the step function (integer percent, 0.5 + count/total·0.1)', () => {
    expect(directLightProgress(1, 8)).toEqual({ fraction: 0.5125, message: 'Plot direct lighting 12%' });
    expect(directLightProgress(1, 3).message).toBe('Plot direct lighting 33%'); // 100/3, truncated
    expect(directLightProgress(8, 8)).toEqual({ fraction: 0.6, message: 'Plot direct lighting 100%' });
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

function fakeTexture(recorder: FakeGpuRecorder, label: string, format: GPUTextureFormat): FakeTexture {
  return recorder.device.createTexture({
    label,
    size: { width: 64, height: 64, depthOrArrayLayers: 1 },
    format,
    usage: 0,
  }) as unknown as FakeTexture;
}

/** A GpuBake with only what the direct-light stage touches. */
function fakeGpuBake(recorder: FakeGpuRecorder, atlasSize: [number, number], atlasSlices: number): {
  gpu: GpuBake;
  registry: GpuResourceRegistry;
  gbuffer: GBufferTextures;
} {
  const registry = new GpuResourceRegistry(recorder.device);
  const gbuffer = {
    position: fakeTexture(recorder, 'gbuffer-position', 'rgba32float'),
    normal: fakeTexture(recorder, 'gbuffer-normal', 'rgba16float'),
    unocclude: fakeTexture(recorder, 'gbuffer-unocclude', 'rgba32float'),
  } as unknown as GBufferTextures;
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
    // Two slots for 4+ dispatches: proves the ring is marked synced after
    // every region (ParamsRing throws rather than wrap).
    ring: new ParamsRing(recorder.device, 2, registry),
    paramsLayout: {} as GPUBindGroupLayout,
    paramsBindGroup: {} as GPUBindGroup,
    clusterAabbOffsetU32: 40,
  } as unknown as GpuBake;
  return { gpu, registry, gbuffer };
}

/**
 * The log of an isolated stage run: everything up to the first readback copy,
 * error-scope bookkeeping removed.
 */
function stageLog(recorder: FakeGpuRecorder): FakeLogEntry[] {
  const end = recorder.log.findIndex((e) => e.t === 'copy');
  return recorder.log.slice(0, end < 0 ? undefined : end).filter((e) => e.t !== 'scope');
}

/** Compact event trace, e.g. `bind0 bind1 write bind2 dispatch submit workDone`. */
function trace(entries: FakeLogEntry[]): string[] {
  return entries.map((e) => {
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
      default:
        return e.t;
    }
  });
}

/**
 * One region as the real driver encodes it: base set, kernel I/O, then the
 * Params write (the ring write happens while binding group 2), the dispatch,
 * the submit, and the await before the step callback.
 */
const REGION_TRACE = ['bind0', 'bind1', 'write', 'bind2', 'dispatch', 'submit', 'workDone'];

/** Submits of the primary pass (its encoders are labeled per slice/region). */
function primarySubmits(recorder: FakeGpuRecorder): number {
  return recorder.log.filter((e) => e.t === 'submit' && e.encoder?.startsWith('lm_primary-s')).length;
}

/** Make `navigator.gpu` hand out `device` so a bake "creates" (and must destroy) it. */
function withNavigatorGpu<T>(device: unknown, run: () => Promise<T>): Promise<T> {
  const nav = globalThis.navigator as unknown as { gpu?: unknown };
  Object.defineProperty(nav, 'gpu', {
    configurable: true,
    value: { requestAdapter: async () => ({ requestDevice: async () => device, info: {}, features: new Set() }) },
  });
  return run().finally(() => {
    Object.defineProperty(nav, 'gpu', { configurable: true, value: undefined });
  });
}

/** The 64² quad packs into a 128² atlas (72² padded → next power of two), one slice. */
const QUAD_ATLAS: [number, number] = [128, 128];
const REGION_STEPS = Array.from({ length: 16 }, (_, k) => `Plot direct lighting ${Math.trunc(((k + 1) * 100) / 16)}%`);

/* ------------------------------------------------------------------ */
/* 2. Error-scope discipline                                            */
/* ------------------------------------------------------------------ */

describe('withGpuValidation — the error-scope contract (ARCHITECTURE §6)', () => {
  it('resolves with the body’s result and leaves a caller’s scope on the stack', async () => {
    const recorder = recordingDevice();
    recorder.device.pushErrorScope('validation'); // the caller's own scope
    expect(await withGpuValidation(recorder.device, 'x', async () => 42)).toBe(42);
    expect(recorder.scopeDepth()).toBe(1);
    await recorder.device.popErrorScope();
    expect(recorder.scopeDepth()).toBe(0);
  });

  it('rejects with a GpuValidationError naming the stage — and pops exactly once', async () => {
    const recorder = recordingDevice();
    recorder.device.pushErrorScope('validation'); // the caller's own scope
    recorder.failNextScope('bad bind group');
    const error = await withGpuValidation(recorder.device, 'Direct-light stage', async () => 1).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as GpuValidationError).stage).toBe('Direct-light stage');
    expect((error as Error).message).toBe('Direct-light stage GPU validation error: bad bind group');
    // The caller's scope survived: the failing pop was not repeated.
    expect(recorder.scopeDepth()).toBe(1);
  });

  it('rethrows the body’s error unchanged after balancing the stack', async () => {
    const recorder = recordingDevice();
    const stop = new Error('aborted by onProgress');
    const error = await withGpuValidation(recorder.device, 'x', async () => {
      throw stop;
    }).catch((e: unknown) => e);
    expect(error).toBe(stop);
    expect(recorder.scopeDepth()).toBe(0);
  });

  it('when the body throws while a validation error is pending, the body’s error wins and the stack still balances', async () => {
    const recorder = recordingDevice();
    recorder.device.pushErrorScope('validation'); // the caller's own scope
    recorder.failNextScope('something broke before the cancel');
    const stop = new Error('stop');
    const error = await withGpuValidation(recorder.device, 'x', async () => {
      throw stop;
    }).catch((e: unknown) => e);
    expect(error).toBe(stop);
    expect(recorder.scopeDepth()).toBe(1);
  });
});

/* ------------------------------------------------------------------ */
/* 3. The direct-light stage on a recording device                     */
/* ------------------------------------------------------------------ */

describe('runDirectLightStage — region-chunked dispatch loop (ADR-0009)', () => {
  const ATLAS: [number, number] = [1024, 300];
  const SLICES = 2;

  it('submits every region of every slice on its own, awaiting the GPU in between, with Godot’s push constant', async () => {
    const recorder = recordingDevice();
    const { gpu, gbuffer } = fakeGpuBake(recorder, ATLAS, SLICES);
    const regions = planRegions(ATLAS, 512); // (0,0,512,300) and (512,0,512,300)
    const progress: Array<[number, number]> = [];
    const out = await runDirectLightStage(gpu, {
      rayCount: 128,
      denoiserRange: 1,
      regions,
      gbuffer,
      onRegion: (count, total) => progress.push([count, total]),
    });

    // 2 slices × 2 regions, slices outer — one submit + one
    // onSubmittedWorkDone per region, the step callback after each.
    expect(trace(stageLog(recorder))).toEqual([...REGION_TRACE, ...REGION_TRACE, ...REGION_TRACE, ...REGION_TRACE]);
    expect(progress).toEqual([
      [1, 4],
      [2, 4],
      [3, 4],
      [4, 4],
    ]);

    const log = stageLog(recorder);
    const writes = log.filter((e) => e.t === 'write');
    const expected = { rayCount: 128, rayFrom: 0, rayTo: 0, probeCount: 0, denoiserRange: 1 };
    expect(writes.map((w) => decodeParams(w.head))).toEqual([
      { ...expected, atlasSlice: 0, regionOfs: [0, 0] },
      { ...expected, atlasSlice: 0, regionOfs: [512, 0] },
      { ...expected, atlasSlice: 1, regionOfs: [0, 0] },
      { ...expected, atlasSlice: 1, regionOfs: [512, 0] },
    ]);
    // Every dispatch binds group 2 at the dynamic offset of its own ring write.
    const group2 = log.filter((e) => e.t === 'bind' && e.group === 2);
    expect(group2.map((b) => (b.t === 'bind' ? b.dynamic : undefined))).toEqual(writes.map((w) => w.offset));
    // 512×300 region → 64 × division_round_up(300, 8) workgroups.
    const dispatches = log.filter((e) => e.t === 'dispatch');
    expect(dispatches.map((d) => (d.t === 'dispatch' ? [d.x, d.y] : []))).toEqual([
      [64, 38],
      [64, 38],
      [64, 38],
      [64, 38],
    ]);

    // Both light atlases come back per slice.
    expect(out.lightSource.map((i) => [i.width, i.height, i.data.length])).toEqual([
      [1024, 300, 1024 * 300 * 4],
      [1024, 300, 1024 * 300 * 4],
    ]);
    expect(out.lightmap.map((i) => i.data.length)).toEqual([1024 * 300 * 4, 1024 * 300 * 4]);
    expect(recorder.scopeDepth()).toBe(0);
  });

  it('builds the primary pipeline exactly as the kernel contract says (DESIGN §5, ADR-0005, ADR-0015)', async () => {
    const recorder = recordingDevice();
    const { gpu, gbuffer, registry } = fakeGpuBake(recorder, ATLAS, SLICES);
    await runDirectLightStage(gpu, {
      rayCount: 32,
      denoiserRange: 1,
      regions: planRegions(ATLAS, 512),
      gbuffer,
      onRegion: () => undefined,
    });

    const pipeline = recorder.pipelines.find((p) => p.label === 'lm_primary') as GPUComputePipelineDescriptor;
    expect(pipeline.compute.entryPoint).toBe('main');
    expect(pipeline.compute.constants).toEqual({ cluster_aabb_offset_u32: 40, USE_SH_LIGHTMAPS: 0, USE_SHADOWMASK: 0 });

    // Kernel I/O set: bindings 0, 2, 3, 4, 5 (upstream's "will be unused" 1 is not bound).
    const layout = recorder.bindGroupLayouts.find((l) => l.label === 'lm_primary-io')!;
    expect([...layout.entries].map((e) => e.binding)).toEqual([0, 2, 3, 4, 5]);
    const io = recorder.bindGroups.find((b) => b.label === 'lm_primary-io')!;
    const resource = (binding: number): FakeTexture =>
      ([...io.entries].find((e) => e.binding === binding)!.resource as unknown as { texture: FakeTexture }).texture;
    expect(resource(2)).toBe(gbuffer.position);
    expect(resource(3)).toBe(gbuffer.normal);
    const dest = resource(0);
    const accum = resource(4);
    expect(dest).not.toBe(accum);
    for (const tex of [dest, accum]) {
      expect(tex.descriptor.format).toBe('rgba16float');
      expect([tex.width, tex.height, (tex.descriptor.size as GPUExtent3DDict).depthOrArrayLayers]).toEqual([1024, 300, 2]);
    }
    // The shadowmask stand-in: binding 5 exists while the variant is off …
    const shadowmask = resource(5);
    expect(shadowmask.descriptor).toMatchObject({ format: 'rgba8unorm', size: { width: 1, height: 1, depthOrArrayLayers: 1 } });
    // … dies with the pass, while the light textures stay alive for readback
    // and are freed with the bake.
    expect(shadowmask.destroyed).toBe(1);
    expect([dest.destroyed, accum.destroyed]).toEqual([0, 0]);
    registry.destroyAll();
    expect([dest.destroyed, accum.destroyed]).toEqual([1, 1]);
  });

  it('stops at the region boundary when the step callback throws (cancellation), nothing read back', async () => {
    const recorder = recordingDevice();
    const { gpu, gbuffer } = fakeGpuBake(recorder, ATLAS, SLICES);
    const stop = new Error('aborted by onProgress');
    const error = await runDirectLightStage(gpu, {
      rayCount: 32,
      denoiserRange: 1,
      regions: planRegions(ATLAS, 512),
      gbuffer,
      onRegion: (count) => {
        if (count === 2) throw stop;
      },
    }).catch((e: unknown) => e);
    expect(error).toBe(stop);
    expect(trace(stageLog(recorder))).toEqual([...REGION_TRACE, ...REGION_TRACE]);
    expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(0);
    expect(recorder.scopeDepth()).toBe(0);
  });

  it('rejects with GpuValidationError on the first GPU error, even when raised mid-pass', async () => {
    const recorder = recordingDevice();
    const { gpu, gbuffer } = fakeGpuBake(recorder, ATLAS, SLICES);
    const error = await runDirectLightStage(gpu, {
      rayCount: 32,
      denoiserRange: 1,
      regions: planRegions(ATLAS, 512),
      gbuffer,
      onRegion: (count) => {
        if (count === 1) recorder.failNextScope('lm_primary: bind group is invalid');
      },
    }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuValidationError);
    expect((error as Error).message).toBe('Direct-light stage GPU validation error: lm_primary: bind group is invalid');
    expect(recorder.scopeDepth()).toBe(0);
  });
});

/* ------------------------------------------------------------------ */
/* 4. bakeDirectLight end to end (fake device + inline accel build)    */
/* ------------------------------------------------------------------ */

describe('bakeDirectLight — G-buffer → primary pass, resource contract', () => {
  it('bakes the fixture quad: Godot’s step sequence, both light atlases, no G-buffer readback', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: Array<[number, string]> = [];
      const result = await bakeDirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 32, // 4×4 regions on the 128² atlas
        onProgress: (fraction, message) => {
          messages.push([fraction, message]);
          return true;
        },
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;

      expect(result.atlasSize).toEqual(QUAD_ATLAS);
      expect(result.atlasSlices).toBe(1);
      expect(result.rayCount).toBe(128); // 'medium' default
      expect(result.meshRects).toHaveLength(1);
      expect(result.lightmap.map((i) => [i.width, i.height])).toEqual([QUAD_ATLAS]);
      expect(result.lightSource.map((i) => [i.width, i.height])).toEqual([QUAD_ATLAS]);

      // Exactly Godot's p_step_function calls, in order.
      expect(messages.map(([, message]) => message)).toEqual([
        'Determining optimal atlas size',
        'Blitting albedo and emission',
        'Plotting mesh into acceleration structure 1/1',
        'Preparing shaders',
        'Un-occluding geometry',
        'Plot direct lighting',
        ...REGION_STEPS,
      ]);
      const fractions = Object.fromEntries(messages.map(([f, m]) => [m, f]));
      expect(fractions['Determining optimal atlas size']).toBe(0.1);
      expect(fractions['Plot direct lighting']).toBe(0.5);
      expect(fractions['Plot direct lighting 6%']).toBeCloseTo(0.50625, 10);
      expect(fractions['Plot direct lighting 100%']).toBeCloseTo(0.6, 10);

      // 16 regions × 4×4 workgroups; only the two light textures are read
      // back (a G-buffer readback would add three copies per slice).
      expect(primarySubmits(recorder)).toBe(16);
      expect(
        recorder.log.filter((e) => e.t === 'dispatch' && e.encoder?.startsWith('lm_primary-s')).map((d) => (d.t === 'dispatch' ? [d.x, d.y] : [])),
      ).toEqual(Array.from({ length: 16 }, () => [4, 4]));
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(2);
      expect(recorder.scopeDepth()).toBe(0);

      // Every resource is alive until destroy(), then freed exactly once.
      expect(recorder.textures.filter((t) => t.destroyed !== 0).map((t) => t.descriptor.label)).toEqual([
        'lightmapper-position', // the raster sources die with the unocclude pass
        'lightmapper-unocclude',
        'lightmapper-shadowmask-dummy', // the stand-in dies with the primary pass
      ]);
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
      expect(recorder.deviceDestroyed()).toBe(0); // a caller's device is never touched
      expect(result.lightmap[0]!.data.length).toBe(128 * 128 * 4); // readbacks stay valid
    });
  });

  it('cancels at a region boundary: { aborted }, no readback, every resource freed, no scope left open', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      let regions = 0;
      const result = await bakeDirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 32,
        onProgress: (_fraction, message) => !(/^Plot direct lighting \d+%$/.test(message) && ++regions === 3),
      });
      expect(result).toEqual({ ok: false, error: 'aborted' });
      expect(regions).toBe(3);
      expect(primarySubmits(recorder)).toBe(3);
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(0);
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('a GPU validation error in the primary pass rejects and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const promise = bakeDirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 32,
        onProgress: (_fraction, message) => {
          if (message === 'Plot direct lighting 6%') recorder.failNextScope('lm_primary: invalid');
          return true;
        },
      });
      await expect(promise).rejects.toThrow('Direct-light stage GPU validation error: lm_primary: invalid');
      expect(recorder.scopeDepth()).toBe(0);
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('device lost during the primary pass resolves to { deviceLost } and frees every resource', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const result = await bakeDirectLight(quadScene(), {
        device: recorder.device,
        regionSize: 32,
        onProgress: (_fraction, message) => {
          if (message === 'Plot direct lighting 12%') recorder.loseDevice();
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

  it('destroys a device it created when cancelled inside the primary pass', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      let regions = 0;
      await withNavigatorGpu(
        recorder.device,
        async () => {
          expect(
            await bakeDirectLight(quadScene(), {
              regionSize: 32,
              onProgress: (_fraction, message) => !(/^Plot direct lighting \d+%$/.test(message) && ++regions === 2),
            }),
          ).toEqual({ ok: false, error: 'aborted' });
        },
      );
      expect(recorder.deviceDestroyed()).toBe(1);
    });
  });
});

describe('bakeGBuffer on the recording device (M2 behavior after the M3 refactor)', () => {
  it('still reads the three G-buffer atlases back and skips the primary pass', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const messages: string[] = [];
      const result = await bakeGBuffer(quadScene(), {
        device: recorder.device,
        onProgress: (_fraction, message) => (messages.push(message), true),
      });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.atlasSize).toEqual(QUAD_ATLAS);
      expect(result.position).toHaveLength(1);
      expect(result.unocclude).toHaveLength(1);
      expect(result.normal).toHaveLength(1);
      expect(result.position[0]!.data.length).toBe(128 * 128 * 4);
      expect(result.normal[0]!.data.length).toBe(128 * 128 * 4);
      expect(recorder.log.filter((e) => e.t === 'copy')).toHaveLength(3); // position, unocclude, normal
      expect(primarySubmits(recorder)).toBe(0);
      expect(messages.at(-1)).toBe('Un-occluding geometry');
      expect(recorder.scopeDepth()).toBe(0);
      result.destroy();
      expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
    });
  });

  it('a scene without lights still bakes (the empty-lights dummy buffer)', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const scene = new BakeScene();
      scene.addMesh({
        positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
        uv2: new Float32Array([0, 0, 1, 0, 0, 1]),
        lightmapSizeHint: [32, 32],
      });
      const result = await bakeDirectLight(scene, { device: recorder.device });
      expect(result.ok).toBe(true);
      if (!result.ok) return;
      expect(result.lightmap[0]!.data.length).toBe(result.atlasSize[0] * result.atlasSize[1] * 4);
      result.destroy();
    });
  });
});
