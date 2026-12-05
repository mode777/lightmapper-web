/**
 * The bake orchestrator — the M2/M3 subset of `LightmapperRD::bake`
 * (godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0). License: MIT (see NOTICE.md).
 *
 * Stages ported here (matching the C++ flow order):
 *   STEP 1  per-mesh lightmap image sizing + `bake_render_uv2` replacement
 *           (@lightmapper/gbuffer renders materials onto UV2) + atlas
 *           layout (`blitMeshesIntoAtlas`) + slice blitting;
 *   STEP 2  acceleration structures (worker, M1 port);
 *   then    BakeParameters/global buffer assembly and the GPU stages:
 *           the G-buffer (`runGBufferStage`: raster split passes +
 *           unocclude) and the PRIMARY direct-light pass
 *           (`runDirectLightStage`, region-chunked).
 *
 * Two entry points share everything up to the GPU stages:
 *   bakeGBuffer      stops after the G-buffer and returns its atlases (M2);
 *   bakeDirectLight  continues with the primary pass and returns the
 *                    direct-light lightmap (M3). Later milestones extend
 *                    this path (secondary, probes, denoise, …).
 *
 * Progress fractions copy Godot's `p_step_function` calls (0.1 atlas,
 * 0.2 blit, 0.3+0.1·i plotting, 0.47 shaders, 0.49 unocclude, 0.5 direct
 * light, then 0.5+0.1·count/total per region) — they define the UX.
 * Returning `false` from `onProgress` aborts (BAKE_ERROR_USER_ABORTED).
 *
 * Resource contract (ARCHITECTURE §6): every GPU resource of a bake is
 * tracked in one registry. A failed or cancelled bake frees all of it — also
 * on a caller-owned device — and destroys a device it created itself.
 */

import { blitMeshesIntoAtlas } from '../atlas/pack.js';
import { blitAtlasSlices, type MeshAtlasImages } from '../atlas/blit.js';
import { packClusterData, type AccelMesh, type AccelStructures, type ClusterData } from '../accel/accel.js';
import { AccelWorkerHost } from '../accel/accel-worker-client.js';
import { assembleLights, packLightsBuffer } from '../scene/lights.js';
import type { BakeScene } from '../scene/bake-scene.js';
import { GRID_SIZE } from '../accel/accel.js';
import { CULL_BACK, CULL_DISABLED, CULL_FRONT, type GpuBakeParameters } from '../layout/structs.js';
import { requestBakeDevice, raceDeviceLost } from './device.js';
import { GpuResourceRegistry } from './registry.js';
import { createGpuBake } from './gpu-bake.js';
import { runGBufferStage } from './stages/gbuffer.js';
import {
  DEFAULT_REGION_SIZE,
  QUALITY_RAY_COUNT,
  clampRayCount,
  directLightProgress,
  planRegions,
  runDirectLightStage,
  type BakeQuality,
} from './stages/direct-light.js';
import type { ReadbackImage16F, ReadbackImage32F } from './readback.js';
import type { Aabb } from '../math/aabb.js';

const fr = Math.fround;

/** Godot default when a mesh carries no lightmap size hint (lightmap_gi.cpp). */
export const DEFAULT_LIGHTMAP_SIZE: readonly [number, number] = [64, 64];

/** Fixed performance knob defaults (docs/DESIGN.md §2). */
export const MAX_TRANSPARENCY_RAYS = 8;

export interface BakeGBufferOptions {
  /** Bring your own GPUDevice; otherwise a private one is created. */
  device?: GPUDevice;
  powerPreference?: 'high-performance' | 'low-power';
  /** World-units ray bias (Godot `p_bias`). Default 0.01. */
  bias?: number;
  /** Max atlas dimension (Godot `p_max_texture_size`). Default 2048. */
  atlasMaxSize?: number;
  /** Supersampling factor (Godot `p_supersampling_factor`). Default 1. */
  supersampling?: number;
  /** JNLM denoiser settings; null disables (drives padding + unocclude range). Default { strength: 1, range: 8 }. */
  denoise?: { strength: number; range: number } | null;
  exposureNormalization?: number;
  bounces?: number;
  bounceIndirectEnergy?: number;
  /** Cooperative cancellation + progress (Godot BakeStepFunc). */
  onProgress?: (fraction: number, message: string) => boolean;
}

export interface BakeDirectLightOptions extends BakeGBufferOptions {
  /**
   * Godot `BakeQuality` preset → ray count of the pass (32/128/512/2048,
   * clamped to 16–8192 like Godot). Default 'medium' (LightmapGI's default).
   */
  quality?: BakeQuality;
  /** Godot `rendering/lightmapping/bake_performance/region_size` (rounded up to a power of two). Default 512. */
  regionSize?: number;
}

export type BakeGBufferError =
  | 'noWebGPU'
  | 'noAdapter'
  | 'deviceRequestFailed'
  | 'noMeshes'
  | 'meshMissingUv2'
  | 'lightmapTooSmall'
  | 'textureExceedsDeviceLimit'
  | 'textureExceedsMaxSize'
  | 'atlasTooSmall'
  | 'deviceLost'
  | 'aborted';

export type BakeError = BakeGBufferError;

/** One mesh's atlas rect in atlas-UV terms (DESIGN §6). */
export interface MeshRect {
  slice: number;
  /** Atlas-UV offset of the mesh's lightmap region. */
  offset: [number, number];
  /** Atlas-UV scale (lightmap size / atlas size). */
  scale: [number, number];
}

export type BakeGBufferResult =
  | {
      ok: true;
      atlasSize: [number, number];
      atlasSlices: number;
      /** Per addMesh, in insertion order. */
      meshRects: MeshRect[];
      position: ReadbackImage32F[];
      unocclude: ReadbackImage32F[];
      normal: ReadbackImage16F[];
      /** Grown scene bounds used for the grid (feeds previews). */
      bounds: Aabb;
      /** Destroy GPU resources held by this bake (readbacks stay valid). */
      destroy: () => void;
    }
  | { ok: false; error: BakeGBufferError };

export type BakeDirectLightResult =
  | {
      ok: true;
      atlasSize: [number, number];
      atlasSlices: number;
      /** Per addMesh, in insertion order. */
      meshRects: MeshRect[];
      /**
       * The direct-light lightmap per slice (rgbah words) — Godot's
       * `light_accum_tex` after the primary pass: the static lights'
       * contribution, `exposure_normalization` applied.
       */
      lightmap: ReadbackImage16F[];
      /**
       * Godot's `light_source_tex` (the `2_light_primary_*.exr` dump): every
       * light × `indirect_energy` — what the bounce and probe passes read.
       */
      lightSource: ReadbackImage16F[];
      /** Ray count the pass ran with (the preset, after Godot's 16–8192 clamp). */
      rayCount: number;
      /** Grown scene bounds used for the grid (feeds previews). */
      bounds: Aabb;
      /** Destroy GPU resources held by this bake (readbacks stay valid). */
      destroy: () => void;
    }
  | { ok: false; error: BakeError };

/** Render one mesh's albedo/emission-on-UV2 images (bake_render_uv2 replacement). */
type MaterialRenderer = (
  mesh: { positions: Float32Array; uv2: Float32Array; triangleCount: number },
  material: unknown,
  size: { width: number; height: number },
) => MeshAtlasImages;

/** Lazily load @lightmapper/gbuffer (keeps core↔gbuffer workspace circularity dynamic). */
async function loadMaterialRenderer(): Promise<MaterialRenderer> {
  const gbuffer = (await import('@lightmapper/gbuffer')) as {
    renderMaterialOnUv2: MaterialRenderer;
  };
  return gbuffer.renderMaterialOnUv2;
}

/**
 * Compute the per-mesh lightmap image size: Godot takes the mesh's
 * lightmap size hint (default 64×64) and multiplies by supersampling —
 * `Size2i(Size2(hint) * …) * factor`, where Vector2i×float truncates
 * per axis (same float→int quirk as the atlas padding). A zero axis is
 * Godot's `BAKE_ERROR_LIGHTMAP_TOO_SMALL` (`ERR_FAIL_COND_V` on
 * lightmap_size in lightmap_gi.cpp) — the caller fails the bake on it.
 * (Exported for unit tests; the bakes are the only callers.)
 */
export function lightmapImageSize(
  hint: readonly [number, number] | undefined,
  supersampling: number,
): { width: number; height: number } {
  const [hx, hy] = hint ?? DEFAULT_LIGHTMAP_SIZE;
  return {
    width: Math.trunc(hx * supersampling),
    height: Math.trunc(hy * supersampling),
  };
}

/**
 * Build the 12-float column-major mat3x4 env transform (BakeParameters
 * layout, docs/DESIGN.md §4.5). (Exported for unit tests.)
 */
export function envTransform12(rotation: number[] | undefined): number[] {
  const m = rotation ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
  // C++ fills columns: rows[0][0], rows[1][0], rows[2][0], 0, … — with our
  // column-major Mat3 (three column vectors) that is m[0..2], m[3..5], m[6..8].
  return [
    m[0], m[1], m[2], 0,
    m[3], m[4], m[5], 0,
    m[6], m[7], m[8], 0,
  ];
}

/** Signals thrown by the bake body; the wrapper maps them to typed results. */
class Aborted extends Error {
  constructor() {
    super('bake aborted by onProgress');
  }
}

class LightmapTooSmall extends Error {
  constructor() {
    super('a lightmap image size computed to zero');
  }
}

class DeviceLostError extends Error {
  constructor(info: GPUDeviceLostInfo) {
    super(`device lost: ${info.reason ?? 'unknown'} ${info.message}`);
  }
}

/** Who owns (and must destroy) a device created for this bake. */
interface BakeContext {
  ownedDevice: GPUDevice | null;
}

type Step = (fraction: number, message: string) => void;

/**
 * Bake the G-buffer stage (M2): atlas → accel → raster + unocclude →
 * position/normal/unocclude atlas readbacks.
 *
 * Cancellation is cooperative (Godot `BakeStepFunc`): `onProgress`
 * returning `false` aborts at the next step and resolves to
 * `{ ok: false, error: 'aborted' }` — resources created so far are freed.
 */
export async function bakeGBuffer(
  scene: BakeScene,
  options: BakeGBufferOptions = {},
): Promise<BakeGBufferResult> {
  const ctx: BakeContext = { ownedDevice: null };
  return finishBake(ctx, runBake(scene, options, ctx, false));
}

/**
 * Bake the direct-light stage (M3): the G-buffer stages followed by the
 * primary pass; returns the direct-light lightmap and the bounce source.
 * Same cancellation and failure contract as `bakeGBuffer`.
 */
export async function bakeDirectLight(
  scene: BakeScene,
  options: BakeDirectLightOptions = {},
): Promise<BakeDirectLightResult> {
  const ctx: BakeContext = { ownedDevice: null };
  return finishBake(ctx, runBake(scene, options, ctx, true));
}

/**
 * Map the bake body's outcome to the typed result: typed failures and
 * thrown signals free a device this bake created (a caller's device is
 * never touched); a successful result takes the device over.
 */
async function finishBake<T extends BakeGBufferResult | BakeDirectLightResult>(
  ctx: BakeContext,
  body: Promise<T>,
): Promise<T> {
  let result: T;
  try {
    result = await body;
  } catch (error) {
    ctx.ownedDevice?.destroy();
    if (error instanceof Aborted) return { ok: false, error: 'aborted' } as T;
    if (error instanceof LightmapTooSmall) return { ok: false, error: 'lightmapTooSmall' } as T;
    if (error instanceof DeviceLostError) return { ok: false, error: 'deviceLost' } as T;
    throw error;
  }
  // A typed failure after the device existed (`return` paths do not pass
  // through the catch above).
  if (!result.ok) ctx.ownedDevice?.destroy();
  return result;
}

async function runBake(scene: BakeScene, options: BakeDirectLightOptions, ctx: BakeContext, throughDirect: false): Promise<BakeGBufferResult>;
async function runBake(scene: BakeScene, options: BakeDirectLightOptions, ctx: BakeContext, throughDirect: true): Promise<BakeDirectLightResult>;
async function runBake(
  scene: BakeScene,
  options: BakeDirectLightOptions,
  ctx: BakeContext,
  throughDirect: boolean,
): Promise<BakeGBufferResult | BakeDirectLightResult> {
  const bias = options.bias ?? 0.01;
  const supersampling = options.supersampling ?? 1;
  const atlasMaxSize = options.atlasMaxSize ?? 2048;
  const denoise = options.denoise ?? { strength: 1, range: 8 };
  const onProgress = options.onProgress;

  const step: Step = (fraction, message) => {
    if (onProgress !== undefined && onProgress(fraction, message) === false) {
      throw new Aborted();
    }
  };

  if (scene.meshes.length === 0) {
    return { ok: false, error: 'noMeshes' };
  }

  // Reject mesh inputs the flow cannot handle yet (unwrap integration is
  // the demo's job for now; Godot always receives uv2 from bake_render_uv2).
  for (let i = 0; i < scene.meshes.length; i++) {
    if (scene.resolveMesh(i).uv2 === undefined) {
      return { ok: false, error: 'meshMissingUv2' };
    }
  }

  /* STEP 1: material images + atlas layout */

  const meshes = scene.resolveMeshes();
  const renderMaterial = await loadMaterialRenderer();
  const images: MeshAtlasImages[] = meshes.map((mesh) => {
    if (mesh.albedoOnUv2 !== undefined && mesh.emissionOnUv2 !== undefined) {
      return { albedo: mesh.albedoOnUv2, emission: mesh.emissionOnUv2 };
    }
    // bake_render_uv2 replacement (@lightmapper/gbuffer).
    const size = lightmapImageSize(mesh.lightmapSizeHint, supersampling);
    if (size.width === 0 || size.height === 0) {
      throw new LightmapTooSmall(); // Godot: BAKE_ERROR_LIGHTMAP_TOO_SMALL
    }
    return renderMaterial(
      { positions: mesh.positions, uv2: mesh.uv2!, triangleCount: mesh.triangleCount },
      mesh.material,
      size,
    );
  });

  // Godot passes the raw denoiser_range to the atlas sizing regardless of
  // whether the denoiser is on (padding always reserves it).
  const denoiserRange = denoise?.range ?? 8;

  const deviceRequest = await requestBakeDevice({
    device: options.device,
    powerPreference: options.powerPreference,
  });
  if (!deviceRequest.ok) {
    return { ok: false, error: deviceRequest.error };
  }
  const device = deviceRequest.device;
  ctx.ownedDevice = deviceRequest.owned ? device : null;

  step(0.1, 'Determining optimal atlas size');
  const layout = blitMeshesIntoAtlas(
    images.map((img) => ({ width: img.albedo.width, height: img.albedo.height })),
    {
      maxTextureSize: atlasMaxSize,
      deviceMaxTextureSize: device.limits.maxTextureDimension2D,
      denoiserRange,
      supersamplingFactor: supersampling,
    },
  );
  if (!layout.ok) {
    return { ok: false, error: layout.error };
  }

  step(0.2, 'Blitting albedo and emission');
  const slices = blitAtlasSlices(images, layout.slots, layout.atlasSize, layout.atlasSlices);

  /* STEP 2: acceleration structures (worker) */

  const probeGeneration = scene.resolveProbes();
  // Snapshot before the worker call — the worker build *transfers* the
  // typed array's buffer, detaching our copy.
  const probesBytes = new ArrayBuffer(probeGeneration.positions.byteLength);
  new Float32Array(probesBytes).set(probeGeneration.positions);
  const probePositions = probeGeneration.positions.length > 0
    ? new Float32Array(probeGeneration.positions) // transferable copy
    : null;
  const accelMeshes: AccelMesh[] = meshes.map((mesh, i) => ({
    positions: mesh.positions,
    normals: mesh.normals,
    uv2: mesh.uv2!,
    lightmapSize: [images[i].albedo.width, images[i].albedo.height],
    slice: layout.slots[i].slice,
    offset: layout.slots[i].offset,
    cullMode: cullModeValue(mesh.cullMode),
  }));

  // Godot reports one step per mesh while plotting (0.3 … 0.4).
  for (let i = 0; i < accelMeshes.length; i++) {
    const p = ((i + 1) / Math.max(1, accelMeshes.length)) * 0.1;
    step(0.3 + p, `Plotting mesh into acceleration structure ${i + 1}/${accelMeshes.length}`);
  }

  const worker = new AccelWorkerHost();
  let accel: AccelStructures;
  try {
    accel = await worker.build({
      meshes: accelMeshes,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      probePositions,
      gridSize: GRID_SIZE,
    });
  } finally {
    worker.dispose();
  }

  /* Global parameters (bake_parameters_buffer assembly) */

  const lights = assembleLights(scene.lights);
  const lightsBytes = packLightsBuffer(lights);

  const bounds = accel.bounds;
  const gridSize = accel.gridSize;
  const bakeParameters: GpuBakeParameters = {
    worldSize: [bounds.size[0], bounds.size[1], bounds.size[2]],
    bias,
    toCellOffset: [bounds.position[0], bounds.position[1], bounds.position[2]],
    gridSize,
    toCellSize: [
      fr((1.0 / bounds.size[0]) * gridSize),
      fr((1.0 / bounds.size[1]) * gridSize),
      fr((1.0 / bounds.size[2]) * gridSize),
    ],
    lightCount: lights.length,
    envTransform: envTransform12(scene.environment?.rotation),
    atlasSize: [layout.atlasSize[0], layout.atlasSize[1]],
    exposureNormalization: options.exposureNormalization ?? 1,
    bounces: options.bounces ?? 3,
    bounceIndirectEnergy: options.bounceIndirectEnergy ?? 1,
    shadowmaskLightIdx: -1,
    transparencyRays: MAX_TRANSPARENCY_RAYS,
    supersamplingFactor: supersampling,
  };

  const clusterData: ClusterData = packClusterData(accel.clusterIndices, accel.clusterAabbs);

  /* GPU stages */

  step(0.47, 'Preparing shaders');
  step(0.49, 'Un-occluding geometry');

  const registry = new GpuResourceRegistry(device);
  try {
    const deviceLost = raceDeviceLost(device).then<never>((info) => {
      throw new DeviceLostError(info);
    });
    // The loser of the race must not surface later as an unhandled rejection
    // (the device may be lost long after a successful bake).
    deviceLost.catch(() => undefined);

    const gpu = await Promise.race([
      createGpuBake(device, registry, {
        accel,
        clusterData,
        lightsBytes,
        probesBytes,
        bakeParameters,
        atlasSize: layout.atlasSize,
        atlasSlices: layout.atlasSlices,
        albedoSlices: slices.albedo,
        emissionSlices: slices.emission,
      }),
      deviceLost,
    ]);
    const gbuffer = await Promise.race([
      runGBufferStage(gpu, { denoiserRange, readback: !throughDirect }),
      deviceLost,
    ]);

    const meshRects: MeshRect[] = meshes.map((mesh, i) => ({
      slice: layout.slots[i].slice,
      offset: [
        layout.slots[i].offset[0] / layout.atlasSize[0],
        layout.slots[i].offset[1] / layout.atlasSize[1],
      ],
      scale: [
        images[i].albedo.width / layout.atlasSize[0],
        images[i].albedo.height / layout.atlasSize[1],
      ],
    }));

    // Hand the device over to the result — only on a success return, so a
    // cancellation in any later stage still reaches finishBake's cleanup.
    const takeDevice = (): (() => void) => {
      const ownedDevice = ctx.ownedDevice;
      ctx.ownedDevice = null;
      return () => {
        registry.destroyAll();
        ownedDevice?.destroy();
      };
    };

    if (!throughDirect) {
      return {
        ok: true,
        atlasSize: layout.atlasSize,
        atlasSlices: layout.atlasSlices,
        meshRects,
        position: gbuffer.position as ReadbackImage32F[],
        unocclude: gbuffer.unocclude as ReadbackImage32F[],
        normal: gbuffer.normal as ReadbackImage16F[],
        bounds,
        destroy: takeDevice(),
      };
    }

    /* PRIMARY (direct) LIGHT PASS */

    step(0.5, 'Plot direct lighting');
    // Set ray count to the quality used for direct light and bounces.
    const rayCount = clampRayCount(QUALITY_RAY_COUNT[options.quality ?? 'medium']);
    const direct = await Promise.race([
      runDirectLightStage(gpu, {
        rayCount,
        denoiserRange,
        regions: planRegions(layout.atlasSize, options.regionSize ?? DEFAULT_REGION_SIZE),
        gbuffer: gbuffer.textures,
        onRegion: (count, total) => {
          const progress = directLightProgress(count, total);
          step(progress.fraction, progress.message);
        },
      }),
      deviceLost,
    ]);

    return {
      ok: true,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      meshRects,
      lightmap: direct.lightmap,
      lightSource: direct.lightSource,
      rayCount,
      bounds,
      destroy: takeDevice(),
    };
  } catch (error) {
    registry.destroyAll();
    throw error;
  }
}

/** MeshInput.cullMode name → GPU value (CullMode enum). */
export function cullModeValue(mode: 'back' | 'front' | 'none'): number {
  switch (mode) {
    case 'none':
      return CULL_DISABLED;
    case 'front':
      return CULL_FRONT;
    case 'back':
      return CULL_BACK;
  }
}
