/**
 * `Lightmapper` — the front door of the package (M6, ADR-0020): one object
 * that owns a device and bakes scenes with `bake()`, returning the result
 * in the naming of DESIGN §1 (`lightmaps`, `meshRects`, `probes`,
 * `shadowmasks`, `warnings`).
 *
 * A thin wrapper by design: every bake is `bakeLightmap` (the complete
 * stage graph of M5) on the lightmapper's device. What the class adds is
 * the device's lifetime —
 *   - created on first use (or by `prepare()`), *reused* by every bake;
 *   - a bake's `destroy()` frees that bake's resources and nothing else;
 *   - `destroy()` frees the device — after it, `bake()` throws;
 *   - a device lost in a bake is dropped, and the next bake gets a new one.
 * A caller-supplied device is never destroyed, here or anywhere else
 * (ARCHITECTURE §6).
 *
 * Not a port: Godot's equivalent is `Lightmapper::create()` plus the local
 * rendering device RenderingServer hands out.
 */

import {
  bakeLightmap,
  resolveFinishingOptions,
  resolveIndirectOptions,
  type BakeFailure,
  type BakeLightmapOptions,
  type MeshRect,
} from './bake.js';
import { requestBakeDevice } from './device.js';
import type { ReadbackImage16F, ReadbackImageR8 } from './readback.js';
import type { BakedLightProbes } from './stages/light-probes.js';
import type { Aabb } from '../math/aabb.js';
import type { BakeScene } from '../scene/bake-scene.js';

export interface LightmapperOptions {
  /**
   * Bring your own GPUDevice (never destroyed by the lightmapper; its
   * limits are what the bakes get — the capability gates of `bake()` say
   * when they are not enough). Otherwise a private device is created on
   * first use and reused.
   */
  device?: GPUDevice;
  /** Which GPU to prefer when the private device is created. Default 'high-performance'. */
  powerPreference?: 'high-performance' | 'low-power';
  /**
   * Ask for a `maxStorageBufferBindingSize` of this many bytes for the
   * private device — for scenes whose geometry buffer exceeds WebGPU's
   * core default of 128 MiB. Clamped to what the adapter supports; ignored
   * with `device`. Default: the adapter's default.
   */
  maxStorageBufferBindingSize?: number;
}

export type LightmapperBakeResult =
  | {
      ok: true;
      atlasSize: [number, number];
      atlasSlices: number;
      /**
       * The finished lightmap per atlas layer (rgbah words): denoised,
       * dilated, seams blended — `bakeLightmap().lightmap`. One layer per
       * atlas slice. A texel is lit where its alpha ≥ 0.5 (DESIGN §6).
       */
      lightmaps: ReadbackImage16F[];
      /** Per addMesh, in insertion order: where its lightmap sits in the atlas. */
      meshRects: MeshRect[];
      /** The baked light probes, or null when the scene has none. */
      probes: BakedLightProbes | null;
      /** r8 per slice, or null unless `bakeShadowmask` found a dynamic directional light. */
      shadowmasks: ReadbackImageR8[] | null;
      /** Godot's `WARN_PRINT`s of the bake. */
      warnings: string[];
      rayCount: number;
      probeRayCount: number;
      bounds: Aabb;
      /** Free this bake's GPU resources (the readbacks stay valid). The lightmapper's device stays. */
      destroy: () => void;
    }
  | BakeFailure;

/** The outcome of `prepare()`: the device, or why none could be created. */
export type PrepareResult = { ok: true; device: GPUDevice } | { ok: false; error: 'noWebGPU' | 'noAdapter' | 'deviceRequestFailed' };

export class Lightmapper {
  private readonly options: LightmapperOptions;
  /** The device this lightmapper created (a supplied one is the caller's to keep). */
  private ownedDevice: GPUDevice | null = null;
  private destroyed = false;

  constructor(options: LightmapperOptions = {}) {
    if (
      options.maxStorageBufferBindingSize !== undefined &&
      (!Number.isSafeInteger(options.maxStorageBufferBindingSize) || options.maxStorageBufferBindingSize <= 0)
    ) {
      throw new RangeError(
        `Lightmapper: maxStorageBufferBindingSize ${options.maxStorageBufferBindingSize} is not a positive integer number of bytes`,
      );
    }
    this.options = { ...options };
  }

  /** The device bakes run on (null until `prepare()` or the first `bake()`). */
  get currentDevice(): GPUDevice | null {
    return this.options.device ?? this.ownedDevice;
  }

  /**
   * Request the private device now. The first `bake()` does this by
   * itself; calling it ahead of time moves the adapter request out of the
   * first bake. Resolves immediately when a device is there.
   */
  async prepare(): Promise<PrepareResult> {
    this.assertAlive();
    return this.ensureDevice();
  }

  /**
   * Bake `scene`: the complete stage graph — G-buffer, direct light,
   * bounces, light probes, then the finishing passes — and return the
   * finished lightmap, the probes and the shadowmasks. `options` are
   * `bakeLightmap`'s; a `device` given there overrides the lightmapper's
   * for this one bake. Same failure contract as the functions: typed
   * failures resolve, invalid options reject before any work is done.
   */
  async bake(scene: BakeScene, options: BakeLightmapOptions = {}): Promise<LightmapperBakeResult> {
    this.assertAlive();
    // Invalid options are programming errors: fail before a device exists.
    resolveIndirectOptions(options);
    resolveFinishingOptions(options);

    if (options.device === undefined) {
      const ready = await this.ensureDevice();
      if (!ready.ok) {
        return { ok: false, error: ready.error };
      }
      options = { ...options, device: ready.device };
    }
    const result = await bakeLightmap(scene, options);
    // A lost private device is of no use to the next bake; it would only lose again.
    if (!result.ok && result.error === 'deviceLost') {
      this.dropDevice();
    }
    return result.ok
      ? {
          ok: true,
          atlasSize: result.atlasSize,
          atlasSlices: result.atlasSlices,
          lightmaps: result.lightmap,
          meshRects: result.meshRects,
          probes: result.probes,
          shadowmasks: result.shadowmasks,
          warnings: result.warnings,
          rayCount: result.rayCount,
          probeRayCount: result.probeRayCount,
          bounds: result.bounds,
          destroy: result.destroy,
        }
      : result;
  }

  /** Free the private device. A supplied device is left alone. Inert afterwards. */
  destroy(): void {
    this.dropDevice();
    this.destroyed = true;
  }

  private assertAlive(): void {
    if (this.destroyed) {
      throw new Error('Lightmapper: used after destroy() — create a new one');
    }
  }

  /** The device to bake on: the supplied one, or the private one (created on first use). */
  private async ensureDevice(): Promise<PrepareResult> {
    if (this.options.device !== undefined) {
      return { ok: true, device: this.options.device };
    }
    if (this.ownedDevice !== null) {
      return { ok: true, device: this.ownedDevice };
    }
    const request = await requestBakeDevice({
      powerPreference: this.options.powerPreference,
      maxStorageBufferBindingSize: this.options.maxStorageBufferBindingSize,
    });
    if (!request.ok) {
      return { ok: false, error: request.error };
    }
    const device = request.device;
    this.ownedDevice = device;
    // Lost while idle: the next bake should not even try it.
    void device.lost.then(() => {
      if (this.ownedDevice === device) {
        this.dropDevice();
      }
    });
    return { ok: true, device };
  }

  /** Forget the private device (destroying it); never touches a supplied one. */
  private dropDevice(): void {
    const device = this.ownedDevice;
    this.ownedDevice = null;
    device?.destroy();
  }
}
