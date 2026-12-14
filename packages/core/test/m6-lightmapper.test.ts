import { describe, expect, it } from 'vitest';
import {
  BAKE_DEVICE_REQUIREMENTS,
  BakeScene,
  CORE_MAX_BUFFER_SIZE,
  CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  Lightmapper,
  bakeGBuffer,
  bakeLightmap,
  bakeNeeds,
  checkBakeNeeds,
  checkDeviceRequirements,
  describeLimitProblems,
  requiredLimitsFor,
} from '../src/index.js';
import { coreLimits, quadScene, recordingDevice, withFakeAccelWorker, withOwnedDevice, type FakeGpuRecorder } from './helpers/fake-gpu.js';

/**
 * M6 capability gates: the limits the driver relies on (pure functions over
 * a limits object), and the two places the bake consults them — before any
 * GPU allocation, with a typed failure that names the limit — plus the
 * `Lightmapper` class that fronts them (ADR-0020).
 */

const MiB = 1024 * 1024;

describe('requiredLimitsFor — a device request for big buffers', () => {
  const adapter = { maxStorageBufferBindingSize: 2 * 1024 * MiB, maxBufferSize: 4 * 1024 * MiB };

  it('asks for nothing within the core default, or without a request', () => {
    expect(requiredLimitsFor(adapter, undefined)).toEqual({});
    expect(requiredLimitsFor(adapter, 64 * MiB)).toEqual({});
    expect(requiredLimitsFor(adapter, CORE_MAX_STORAGE_BUFFER_BINDING_SIZE)).toEqual({});
  });

  it('raises the binding size and maxBufferSize in step', () => {
    expect(requiredLimitsFor(adapter, 256 * MiB)).toEqual({ maxStorageBufferBindingSize: 256 * MiB, maxBufferSize: 256 * MiB });
    // Above the default maxBufferSize, the pair moves together.
    expect(requiredLimitsFor(adapter, 512 * MiB)).toEqual({ maxStorageBufferBindingSize: 512 * MiB, maxBufferSize: 512 * MiB });
  });

  it('clamps to what the adapter supports', () => {
    const small = { maxStorageBufferBindingSize: 192 * MiB, maxBufferSize: 192 * MiB };
    expect(requiredLimitsFor(small, 1024 * MiB)).toEqual({ maxStorageBufferBindingSize: 192 * MiB, maxBufferSize: 192 * MiB });
  });

  it('rejects values that are no number of bytes', () => {
    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => requiredLimitsFor(adapter, bad), String(bad)).toThrow(RangeError);
    }
  });
});

describe('checkDeviceRequirements — gate 1, the device', () => {
  it("passes WebGPU's core defaults: every requirement is a core default", () => {
    expect(checkDeviceRequirements(coreLimits())).toEqual([]);
    const core = coreLimits();
    expect(BAKE_DEVICE_REQUIREMENTS.maxStorageBuffersPerShaderStage?.required).toBe(core.maxStorageBuffersPerShaderStage);
    expect(BAKE_DEVICE_REQUIREMENTS.maxColorAttachmentBytesPerSample?.required).toBe(core.maxColorAttachmentBytesPerSample);
    expect(BAKE_DEVICE_REQUIREMENTS.maxSampledTexturesPerShaderStage!.required).toBeLessThan(core.maxSampledTexturesPerShaderStage!);
    expect(BAKE_DEVICE_REQUIREMENTS.maxTextureDimension3D?.required).toBeLessThan(core.maxTextureDimension3D!);
  });

  it('names every limit that is short, with what it needs and why', () => {
    const problems = checkDeviceRequirements(coreLimits({ maxStorageBuffersPerShaderStage: 4, maxColorAttachmentBytesPerSample: 16 }));
    // In the requirements' own order.
    expect(problems.map((p) => p.limit)).toEqual(['maxColorAttachmentBytesPerSample', 'maxStorageBuffersPerShaderStage']);
    expect(problems[1]).toMatchObject({ limit: 'maxStorageBuffersPerShaderStage', required: 8, available: 4 });
    expect(problems[1]!.message).toBe(
      'maxStorageBuffersPerShaderStage is 4 on this device; the bake needs 8 — the base set binds seven storage buffers and the light-probe kernel an eighth (ADR-0005).',
    );
    expect(describeLimitProblems(problems).split('. ')).toHaveLength(2);
  });

  it('a missing limit counts as unmet, and says so', () => {
    const problems = checkDeviceRequirements({});
    expect(problems).toHaveLength(Object.keys(BAKE_DEVICE_REQUIREMENTS).length);
    expect(problems[0]!.message).toMatch(/^maxBindGroups is not reported on this device; the bake needs 3/);
    expect(Number.isNaN(problems[0]!.available)).toBe(true);
  });

  it('does not police the atlas size — the packer does, per bake', () => {
    expect(checkDeviceRequirements(coreLimits({ maxTextureDimension2D: 64 }))).toEqual([]);
  });
});

describe('checkBakeNeeds — gate 2, the scene', () => {
  const buffers = { vertices: 4096, triangles: 2048, triangleIndices: 768, lights: 256, seams: 32, probes: 0, clusterData: 512, probeSh: 144 };

  it('collects the atlas layers, the largest storage buffer and the widest readback', () => {
    // probes: none → WebGPU's 16-byte minimum; the readback of a 1024×512 rgba32f slice is 16384 B × 512 rows.
    expect(bakeNeeds([1024, 512], 2, buffers)).toEqual({ atlasLayers: 2, largestStorageBuffer: 4096, largestBuffer: 16384 * 512 });
    // Geometry that dwarfs its atlas.
    expect(bakeNeeds([64, 64], 1, { ...buffers, vertices: 300 * MiB }).largestBuffer).toBe(300 * MiB);
    // The probe accumulator counts too.
    expect(bakeNeeds([64, 64], 1, { ...buffers, probeSh: 8000 * 144 }).largestStorageBuffer).toBe(8000 * 144);
  });

  it('passes while the scene fits, and names each limit it does not', () => {
    expect(checkBakeNeeds(coreLimits(), bakeNeeds([1024, 512], 2, buffers))).toEqual([]);

    const layers = checkBakeNeeds(coreLimits({ maxTextureArrayLayers: 256 }), bakeNeeds([1024, 512], 1024, buffers));
    expect(layers).toHaveLength(1);
    expect(layers[0]).toMatchObject({ limit: 'maxTextureArrayLayers', required: 1024, available: 256 });
    expect(layers[0]!.message).toMatch(/four with SH lightmaps/);

    const storage = checkBakeNeeds(coreLimits({ maxStorageBufferBindingSize: 2048 }), bakeNeeds([64, 64], 1, buffers));
    expect(storage).toHaveLength(1);
    expect(storage[0]!.message).toMatch(/^maxStorageBufferBindingSize is 2 KiB on this device; the bake needs 4 KiB — /);
    expect(storage[0]!.message).toMatch(/Lightmapper\(\{ maxStorageBufferBindingSize \}\)/);
    // maxBufferSize still covers it: one problem, not two.
    expect(checkBakeNeeds(coreLimits({ maxStorageBufferBindingSize: 2048, maxBufferSize: 2048 }), bakeNeeds([64, 64], 1, buffers)).map((p) => p.limit)).toEqual([
      'maxStorageBufferBindingSize',
      'maxBufferSize',
    ]);

    // An 8192² atlas reads back through a 131072 B × 8192 = 1 GiB staging buffer.
    const size = checkBakeNeeds(coreLimits(), bakeNeeds([8192, 8192], 1, buffers));
    expect(size.map((p) => p.limit)).toEqual(['maxBufferSize']);
    expect(size[0]!.message).toMatch(/^maxBufferSize is 256 MiB on this device; the bake needs 1 GiB — /);
  });
});

/** Lower one limit of a fake device. */
function lower(recorder: FakeGpuRecorder, limit: string, value: number): void {
  (recorder.device.limits as unknown as Record<string, number>)[limit] = value;
}

describe('the bake consults the gates before any GPU allocation', () => {
  it('gate 1: a device below a limit fails with deviceLimitsTooLow and names it', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      lower(recorder, 'maxStorageBuffersPerShaderStage', 4);
      for (const bake of [bakeGBuffer, bakeLightmap]) {
        expect(await bake(quadScene(), { device: recorder.device })).toEqual({
          ok: false,
          error: 'deviceLimitsTooLow',
          message: expect.stringMatching(/^maxStorageBuffersPerShaderStage is 4 on this device; the bake needs 8/),
        });
      }
      // Nothing was allocated, the caller's device survived, the scope stack is balanced.
      expect(recorder.objects).toHaveLength(0);
      expect(recorder.deviceDestroyed()).toBe(0);
      expect(recorder.scopeDepth()).toBe(0);
    });
  });

  it("gate 1 on a device the bake created: freed with the failure (finishBake's rule)", async () => {
    await withFakeAccelWorker(async () => {
      await withOwnedDevice(
        async (owned) => {
          expect(await bakeGBuffer(quadScene())).toMatchObject({ ok: false, error: 'deviceLimitsTooLow' });
          expect(owned.destroyed).toBe(1);
        },
        { deviceLimits: { maxTextureDimension3D: 64 } },
      );
    });
  });

  it('gate 2: a scene that needs more than the device has fails with sceneExceedsDeviceLimits', async () => {
    await withFakeAccelWorker(async () => {
      // Two 64² quads with the denoiser padding need two 128² slices.
      const scene = quadScene();
      scene.addMesh({
        positions: new Float32Array([2, 0, 0, 3, 1, 0, 3, 0, 0, 3, 0, 0, 3, 1, 0, 2, 1, 0]),
        uv2: new Float32Array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1]),
        lightmapSizeHint: [64, 64],
      });
      const recorder = recordingDevice();
      lower(recorder, 'maxTextureArrayLayers', 1);
      const result = await bakeGBuffer(scene, { device: recorder.device });
      expect(result).toMatchObject({ ok: false, error: 'sceneExceedsDeviceLimits' });
      expect(result.ok ? '' : result.message).toMatch(/^maxTextureArrayLayers is 1 on this device; the bake needs 2/);
      expect(recorder.objects).toHaveLength(0);
      expect(recorder.scopeDepth()).toBe(0);
    });
  });

  it('gate 2 counts the four layers of SH lightmaps', async () => {
    await withFakeAccelWorker(async () => {
      const one = (): FakeGpuRecorder => {
        const recorder = recordingDevice();
        lower(recorder, 'maxTextureArrayLayers', 1);
        return recorder;
      };
      // One slice: fine without SH.
      expect((await bakeLightmap(quadScene(), { device: one().device })).ok).toBe(true);
      // With SH lightmaps the atlas arrays need four layers.
      const sh = await bakeLightmap(quadScene(), { device: one().device, bakeDirectionalSH: true });
      expect(sh).toMatchObject({ ok: false, error: 'sceneExceedsDeviceLimits' });
      expect(sh.ok ? '' : sh.message).toMatch(/^maxTextureArrayLayers is 1 on this device; the bake needs 4/);
    });
  });
});

/** A `navigator.gpu` that hands out a fresh recording device per request. */
async function withFreshDevices(run: () => Promise<void>, recorders: FakeGpuRecorder[]): Promise<void> {
  const nav = globalThis.navigator as unknown as { gpu?: unknown };
  if (nav === undefined || navigator.gpu !== undefined) return Promise.resolve();
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: {
      requestAdapter: async () => {
        const recorder = recordingDevice();
        recorders.push(recorder);
        return { requestDevice: async () => recorder.device, info: {}, features: new Set(), limits: coreLimits() };
      },
    },
  });
  return run().finally(() => {
    Object.defineProperty(navigator, 'gpu', { configurable: true, value: undefined });
  });
}

describe('Lightmapper — the front door (ADR-0020)', () => {
  it('rejects a maxStorageBufferBindingSize that is no number of bytes', () => {
    expect(() => new Lightmapper({ maxStorageBufferBindingSize: 0 })).toThrow(RangeError);
    expect(() => new Lightmapper({ maxStorageBufferBindingSize: 1.5 })).toThrow(RangeError);
    expect(() => new Lightmapper({ maxStorageBufferBindingSize: 256 * MiB })).not.toThrow();
  });

  it('bakes with a supplied device in the DESIGN §1 naming, and never destroys it', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const lightmapper = new Lightmapper({ device: recorder.device });
      expect(lightmapper.currentDevice).toBe(recorder.device);
      const result = await lightmapper.bake(quadScene());
      if (!result.ok) throw new Error(JSON.stringify(result));
      // The sketch's fields, and only them: no rawLightmap / directLight diagnostics.
      expect(Object.keys(result).sort()).toEqual(
        ['atlasSize', 'atlasSlices', 'bounds', 'destroy', 'lightmaps', 'meshRects', 'ok', 'probeRayCount', 'probes', 'rayCount', 'shadowmasks', 'warnings'].sort(),
      );
      expect(result.lightmaps).toHaveLength(result.atlasSlices);
      expect(result.meshRects).toHaveLength(1);
      // Godot's eight bounds-endpoint probes exist even with generation disabled.
      expect(result.probes?.positions.length).toBe(8 * 3);
      expect(result.shadowmasks).toBeNull();
      expect(result.warnings).toEqual([]);
      expect(typeof result.destroy).toBe('function');
      result.destroy();
      lightmapper.destroy();
      expect(recorder.deviceDestroyed()).toBe(0); // a supplied device is the caller's
      await expect(lightmapper.bake(quadScene())).rejects.toThrow(/after destroy\(\)/);
    });
  });

  it('creates its device once, reuses it across bakes, and frees it on destroy()', async () => {
    await withFakeAccelWorker(async () => {
      await withOwnedDevice(async (owned) => {
        const lightmapper = new Lightmapper();
        expect(lightmapper.currentDevice).toBeNull();
        const first = await lightmapper.bake(quadScene());
        const second = await lightmapper.bake(quadScene());
        if (!first.ok || !second.ok) throw new Error('bakes failed');
        expect(owned.requested).toEqual([{ requiredLimits: {} }]);
        expect(lightmapper.currentDevice).toBe(owned.device);
        // A bake's destroy() frees the bake, not the device.
        first.destroy();
        second.destroy();
        expect(owned.destroyed).toBe(0);
        lightmapper.destroy();
        expect(owned.destroyed).toBe(1);
        expect(lightmapper.currentDevice).toBeNull();
      });
    });
  });

  it('prepare() requests the device ahead of the first bake, once', async () => {
    await withOwnedDevice(async (owned) => {
      const lightmapper = new Lightmapper();
      const a = await lightmapper.prepare();
      const b = await lightmapper.prepare();
      expect(a.ok && b.ok && a.device === b.device).toBe(true);
      expect(owned.requested).toHaveLength(1);
    });
  });

  it('asks for the buffer size it was given, clamped to the adapter', async () => {
    await withFakeAccelWorker(async () => {
      await withOwnedDevice(
        async (owned) => {
          const lightmapper = new Lightmapper({ maxStorageBufferBindingSize: 1024 * MiB, powerPreference: 'low-power' });
          expect((await lightmapper.bake(quadScene())).ok).toBe(true);
          // 1 GiB asked, 2 GiB possible: the request itself, with maxBufferSize in step.
          expect(owned.requested).toEqual([{ requiredLimits: { maxStorageBufferBindingSize: 1024 * MiB, maxBufferSize: 1024 * MiB } }]);
        },
        { adapterLimits: { maxStorageBufferBindingSize: 2 * 1024 * MiB, maxBufferSize: 2 * 1024 * MiB } },
      );
    });
  });

  it('a lost device is dropped: the next bake gets a new one', async () => {
    await withFakeAccelWorker(async () => {
      const recorders: FakeGpuRecorder[] = [];
      await withFreshDevices(
        async () => {
          const lightmapper = new Lightmapper();
          const lost = await lightmapper.bake(quadScene(), {
            onProgress: () => {
              recorders[0]!.loseDevice();
              return true;
            },
          });
          expect(lost).toEqual({ ok: false, error: 'deviceLost' });
          await recorders[0]!.settle();
          expect(recorders[0]!.deviceDestroyed()).toBe(1);
          expect(lightmapper.currentDevice).toBeNull();
          const fresh = await lightmapper.bake(quadScene());
          expect(fresh.ok).toBe(true);
          expect(recorders).toHaveLength(2);
          fresh.ok && fresh.destroy();
          lightmapper.destroy();
        },
        recorders,
      );
    });
  });

  it('a device given per call wins over the lightmapper’s own, which stays untouched', async () => {
    await withFakeAccelWorker(async () => {
      await withOwnedDevice(async (owned) => {
        const lightmapper = new Lightmapper();
        expect((await lightmapper.bake(quadScene())).ok).toBe(true);
        const own = lightmapper.currentDevice;
        const recorder = recordingDevice();
        expect((await lightmapper.bake(quadScene(), { device: recorder.device })).ok).toBe(true);
        expect(owned.requested).toHaveLength(1); // no new private device
        expect(lightmapper.currentDevice).toBe(own);
        expect(recorder.deviceDestroyed()).toBe(0);
      });
    });
  });

  it('invalid options reject before a device is requested', async () => {
    await withOwnedDevice(async (owned) => {
      const lightmapper = new Lightmapper();
      await expect(lightmapper.bake(quadScene(), { bounces: -1 })).rejects.toThrow(RangeError);
      await expect(lightmapper.bake(quadScene(), { denoise: { strength: 0, range: 8 } })).rejects.toThrow(RangeError);
      expect(owned.requested).toHaveLength(0);
    });
  });

  it('is a thin wrapper: the typed failures of bakeLightmap pass through', async () => {
    await withFakeAccelWorker(async () => {
      const recorder = recordingDevice();
      const lightmapper = new Lightmapper({ device: recorder.device });
      expect(await lightmapper.bake(new BakeScene())).toEqual({ ok: false, error: 'noMeshes' });
      lower(recorder, 'maxComputeInvocationsPerWorkgroup', 32);
      expect(await lightmapper.bake(quadScene())).toMatchObject({ ok: false, error: 'deviceLimitsTooLow' });
    });
  });
});
