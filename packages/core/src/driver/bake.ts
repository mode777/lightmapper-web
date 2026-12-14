/**
 * The bake orchestrator — the port of `LightmapperRD::bake`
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
 *           unocclude), the PRIMARY direct-light pass
 *           (`runDirectLightStage`, region-chunked), the SECONDARY
 *           indirect-light pass (`runIndirectLightStage`, region- and
 *           ray-chunked), the LIGHTPROBES pass (`runLightProbesStage`,
 *           ray-chunked), — for SH lightmaps — `_pack_l1`
 *           (`runPackL1Stage`), then the finishing passes of M5: `_denoise`
 *           (`runDenoiseStage`, region-chunked), `_dilate` (`runDilateStage`)
 *           and BLEND SEAMS (`runBlendSeamsStage`).
 *
 * Four entry points share everything up to their last stage:
 *   bakeGBuffer       stops after the G-buffer and returns its atlases (M2);
 *   bakeDirectLight   continues with the primary pass and returns the
 *                     direct-light lightmap (M3);
 *   bakeIndirectLight continues through the secondary and probe passes and
 *                     returns the baked lightmap and the light probes (M4);
 *   bakeLightmap      runs the whole graph and returns the finished lightmap
 *                     (denoised, dilated, seams blended), the shadowmasks
 *                     and the probes (M5).
 * `Lightmapper` (driver/lightmapper.ts) is the class fronting the last one.
 *
 * Progress fractions copy Godot's `p_step_function` calls (0.1 atlas,
 * 0.2 blit, 0.3+0.1·i plotting, 0.47 shaders, 0.49 unocclude, 0.5 direct
 * light, then 0.5+0.1·count/total per region; 0.6 indirect light with
 * 0.6+0.1·count/total per ray chunk; 0.7 light probes with
 * 0.7+0.1·i/n per chunk; 0.8 denoising with 0.8+0.1·s/n per slice;
 * 0.9 "Retrieving textures") — they define the UX.
 * Returning `false` from `onProgress` aborts (BAKE_ERROR_USER_ABORTED).
 *
 * Capability gates (M6, driver/capabilities.ts): two typed failures are
 * decided before any GPU allocation — `deviceLimitsTooLow` (a limit the
 * driver relies on is below its required number) and
 * `sceneExceedsDeviceLimits` (this scene's atlas layers or buffer sizes do
 * not fit the device). Both carry a `message` that names the limit.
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
import {
  CULL_BACK,
  CULL_DISABLED,
  CULL_FRONT,
  LIGHT_TYPE_DIRECTIONAL,
  type GpuBakeParameters,
  type GpuLight,
} from '../layout/structs.js';
import { requestBakeDevice, raceDeviceLost } from './device.js';
import { bakeNeeds, checkBakeNeeds, checkDeviceRequirements, describeLimitProblems } from './capabilities.js';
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
import {
  DEFAULT_RAYS_PER_PASS,
  createEnvironmentTexture,
  indirectLightProgress,
  runIndirectLightStage,
  type EnvironmentTexture,
} from './stages/indirect-light.js';
import {
  DEFAULT_RAYS_PER_PROBE_PASS,
  PROBE_BUFFER_STRIDE,
  QUALITY_PROBE_RAY_COUNT,
  lightProbesProgress,
  runLightProbesStage,
  type BakedLightProbes,
} from './stages/light-probes.js';
import { runPackL1Stage } from './stages/pack-l1.js';
import { denoiseProgress, planDenoiseRegions, runDenoiseStage } from './stages/denoise.js';
import { runDilateStage } from './stages/dilate.js';
import { runBlendSeamsStage } from './stages/blendseams.js';
import {
  rgba8ToR8,
  readbackSlice,
  type ReadbackImage16F,
  type ReadbackImage32F,
  type ReadbackImage8,
  type ReadbackImageR8,
} from './readback.js';
import { withGpuValidation } from './error-scope.js';
import type { GpuBake } from './gpu-bake.js';
import type { Aabb } from '../math/aabb.js';

const fr = Math.fround;

/** Godot default when a mesh carries no lightmap size hint (lightmap_gi.cpp). */
export const DEFAULT_LIGHTMAP_SIZE: readonly [number, number] = [64, 64];

/** Godot `LightmapGI.bounces` default (lightmap_gi.h); the node clamps to 0..16 (`set_bounces`). */
export const DEFAULT_BOUNCES = 3;
export const MAX_BOUNCES = 16;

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
  /**
   * Godot `LightmapGI.use_denoiser` / `denoiser_strength` / `denoiser_range`
   * (JNLM). `null` disables the denoiser. The range always sizes the atlas
   * padding ("padding always reserves it"); it is also the un-occlusion
   * reach — with the denoiser off Godot passes 1 there
   * (`push_constant.denoiser_range = p_use_denoiser ? p_denoiser_range : 1.0`).
   * Only `bakeLightmap` runs the denoiser itself (M5). Default
   * `{ strength: 1, range: 8 }`.
   */
  denoise?: { strength: number; range: number } | null;
  exposureNormalization?: number;
  /** Godot `bounces`. Uploaded in `BakeParameters` by every bake; consumed from `bakeIndirectLight` on. Default 3. */
  bounces?: number;
  /** Godot `bounce_indirect_energy`. Uploaded by every bake; consumed from `bakeIndirectLight` on. Default 1. */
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

export interface BakeIndirectLightOptions extends BakeDirectLightOptions {
  /**
   * Godot `LightmapGI.bounces` — how many bounces the lightmap's paths may
   * take. 0 skips the secondary pass (the direct lightmap is returned as
   * is); light probes still trace one bounce ("the lower limit considers the
   * case where the lightmapper might have bounces disabled but light probes
   * are requested"). Integer 0..16 like `LightmapGI.set_bounces`. Default 3.
   */
  bounces?: number;
  /** Godot `LightmapGI.bounce_indirect_energy` — multiplier of the direct light gathered at a bounce. Default 1. */
  bounceIndirectEnergy?: number;
  /**
   * Godot `LightmapGI.use_texture_for_bounces` (`USE_LIGHT_TEXTURE_FOR_BOUNCES`):
   * read the primary pass's `light_source` at a hit instead of tracing the
   * lights again — cheaper, and the default. Default true.
   */
  textureForBounces?: boolean;
  /**
   * Godot `rendering/lightmapping/bake_performance/max_rays_per_pass` —
   * rays per secondary dispatch. Positive integer; default 4. Raising it
   * means fewer dispatches on the same result (the chunks accumulate).
   */
  raysPerPass?: number;
  /**
   * Ray-count preset of the light-probe pass (64/256/512/2048, clamped to
   * 16–8192 like Godot). Default: the same preset as `quality`.
   */
  probeQuality?: BakeQuality;
  /**
   * Godot `LightmapGI.directional` (`USE_SH_LIGHTMAPS`): L1 spherical
   * harmonics lightmaps — four layers per atlas slice (L0, L1n1, L1n0, L1p1),
   * packed by `lm_pack_l1.wgsl` after the bounce pass. Default false.
   */
  bakeDirectionalSH?: boolean;
}

export interface BakeLightmapOptions extends BakeIndirectLightOptions {
  /**
   * Godot `LightmapGI.shadowmask_mode != NONE` (`p_bake_shadowmask`, M5):
   * bake a shadowmask — the shadow of the first *dynamic* directional light
   * (`static: false`) as an r8 atlas per slice, denoised and dilated like
   * the lightmap. Godot disables it with a warning when the scene has no
   * dynamic directional light: the bake then returns `shadowmasks: null` and
   * lists the warning. Default false.
   */
  bakeShadowmask?: boolean;
  /**
   * Upstream's `debug` flag of the seam-blend pass: the seam lines paint
   * yellow instead of blending, which shows where the seams are. The
   * triangle pass shows too — magenta over every chart texel the lines did
   * not reach (its debug output has alpha 1, which overrides its blend
   * factor of 0) — so the mask is visible as well. Default false.
   */
  blendSeamsDebug?: boolean;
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
  | 'aborted'
  /** M6 capability gates: the device is below a limit the driver relies on (`message` says which). */
  | 'deviceLimitsTooLow'
  /** M6 capability gates: this scene needs more than the device allows — atlas layers or buffer bytes (`message` says which). */
  | 'sceneExceedsDeviceLimits';

export type BakeError = BakeGBufferError;

/**
 * A typed failure. `message` explains the errors whose cause is specific
 * (the capability gates name the limit); the others are self-descriptive.
 */
export interface BakeFailure {
  ok: false;
  error: BakeError;
  message?: string;
}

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
  | BakeFailure;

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
  | BakeFailure;

export type BakeIndirectLightResult =
  | {
      ok: true;
      atlasSize: [number, number];
      atlasSlices: number;
      /** Per addMesh, in insertion order. */
      meshRects: MeshRect[];
      /**
       * The baked lightmap per slice (rgbah words) — Godot's
       * `light_accum_tex` after the secondary pass: direct + indirect light.
       * With `bakeDirectionalSH`: four entries per atlas slice (L0, L1n1,
       * L1n0, L1p1), after `lm_pack_l1.wgsl` (L1 as 0.5-centered ratios).
       */
      lightmap: ReadbackImage16F[];
      /**
       * `light_accum_tex` right after the primary pass: the direct light
       * only (one entry per slice; with SH lightmaps four, raw and unpacked).
       * `lightmap − directLight` is the indirect contribution.
       */
      directLight: ReadbackImage16F[];
      /**
       * Godot's `light_source_tex` (the `2_light_primary_*.exr` dump): every
       * light × `indirect_energy` — what the bounce and probe passes read.
       */
      lightSource: ReadbackImage16F[];
      /** Ray count the lightmap passes ran with (the preset, after Godot's 16–8192 clamp). */
      rayCount: number;
      /** Ray count of the probe pass (the probe preset, after the same clamp). */
      probeRayCount: number;
      /** The baked light probes, or null when the scene has none. */
      probes: BakedLightProbes | null;
      /** Grown scene bounds used for the grid (feeds previews). */
      bounds: Aabb;
      /** Destroy GPU resources held by this bake (readbacks stay valid). */
      destroy: () => void;
    }
  | BakeFailure;

export type BakeLightmapResult =
  | {
      ok: true;
      atlasSize: [number, number];
      atlasSlices: number;
      /** Per addMesh, in insertion order. */
      meshRects: MeshRect[];
      /**
       * The finished lightmap per atlas layer (rgbah words) — Godot's
       * `light_accum_tex` at the end of `bake()`: after the JNLM denoiser,
       * the dilate and the seam blend. Four entries per atlas slice with SH
       * lightmaps (L0, L1n1, L1n0, L1p1). Alpha is 1 where a texel is lit
       * and 0 in the empty atlas (Godot drops it: its textures are RGBH).
       */
      lightmap: ReadbackImage16F[];
      /**
       * The lightmap before the finishing passes (rgbah words) — what
       * `bakeIndirectLight` returns as its `lightmap`; the denoise / dilate
       * / blend-seams input. `lightmap` is derived from it.
       */
      rawLightmap: ReadbackImage16F[];
      /**
       * `light_accum_tex` right after the primary pass: the direct light
       * only (one entry per slice; with SH lightmaps four, raw and unpacked).
       */
      directLight: ReadbackImage16F[];
      /**
       * Godot's `light_source_tex` (the `2_light_primary_*.exr` dump): every
       * light × `indirect_energy` — what the bounce and probe passes read.
       */
      lightSource: ReadbackImage16F[];
      /**
       * The shadowmask per slice (r8: 0 = the dynamic light is fully
       * shadowed there, 255 = fully lit), after the same denoise and dilate
       * as the lightmap; null unless `bakeShadowmask` was requested and a
       * dynamic directional light exists.
       */
      shadowmasks: ReadbackImageR8[] | null;
      /** Godot's `WARN_PRINT`s of this bake, verbatim in meaning (e.g. a shadowmask request without a dynamic directional light). */
      warnings: string[];
      /** Ray count the lightmap passes ran with (the preset, after Godot's 16–8192 clamp). */
      rayCount: number;
      /** Ray count of the probe pass (the probe preset, after the same clamp). */
      probeRayCount: number;
      /** The baked light probes, or null when the scene has none. */
      probes: BakedLightProbes | null;
      /** Grown scene bounds used for the grid (feeds previews). */
      bounds: Aabb;
      /** Destroy GPU resources held by this bake (readbacks stay valid). */
      destroy: () => void;
    }
  | BakeFailure;

/** Render one mesh's albedo/emission-on-UV2 images (bake_render_uv2 replacement). */
type MaterialRenderer = (
  mesh: { positions: Float32Array; uv2: Float32Array; uv?: Float32Array; triangleCount: number },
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
  return finishBake(ctx, runBake(scene, options, ctx, 'gbuffer'));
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
  return finishBake(ctx, runBake(scene, options, ctx, 'direct'));
}

/**
 * Bake indirect light and light probes (M4): the M3 stages followed by the
 * secondary pass (path-traced bounces, region- and ray-chunked) and the
 * light-probe pass; returns the baked lightmap, the direct-only lightmap it
 * was accumulated from, and the probes' SH coefficients.
 *
 * Godot's flow from `LightmapperRD::bake`: the secondary pass runs when
 * `bounces > 0`; the probe pass runs whenever the scene has probes — also
 * with bounces disabled, since each probe path takes at least one bounce;
 * SH lightmaps are packed after the probes (`_pack_l1`). The scene's
 * environment panorama (if any) is the light a path gathers on a miss.
 * Same cancellation and failure contract as `bakeGBuffer`.
 */
export async function bakeIndirectLight(
  scene: BakeScene,
  options: BakeIndirectLightOptions = {},
): Promise<BakeIndirectLightResult> {
  const ctx: BakeContext = { ownedDevice: null };
  // Invalid options are programming errors: fail before any work is done.
  resolveIndirectOptions(options);
  return finishBake(ctx, runBake(scene, options, ctx, 'indirect'));
}

/**
 * Bake the whole stage graph (M5): everything `bakeIndirectLight` runs,
 * followed by the finishing passes of `LightmapperRD::bake` — the JNLM
 * denoiser (unless `denoise` is null), the dilate and the seam blend — and,
 * on request, a shadowmask. Returns the finished lightmap, the un-finished
 * one it was derived from, the shadowmasks and the probes.
 *
 * With the stage graph complete this is the `bake()` of DESIGN §1; the
 * `Lightmapper` class that sketch wraps it in fronts it since M6
 * (ADR-0020). `rawLightmap` is the port's own addition — the demo shows
 * the two side by side, and the analytic self-check reads it as the
 * finishing passes' input.
 * Same cancellation and failure contract as `bakeGBuffer`.
 */
export async function bakeLightmap(
  scene: BakeScene,
  options: BakeLightmapOptions = {},
): Promise<BakeLightmapResult> {
  const ctx: BakeContext = { ownedDevice: null };
  // Invalid options are programming errors: fail before any work is done.
  resolveIndirectOptions(options);
  resolveFinishingOptions(options);
  return finishBake(ctx, runBake(scene, options, ctx, 'finish'));
}

/** How far `runBake` goes — one stop per public entry point. */
type BakeDepth = 'gbuffer' | 'direct' | 'indirect' | 'finish';

/** The M4 options after defaults and validation (Godot's node-level rules). */
export interface IndirectOptions {
  bounces: number;
  bounceIndirectEnergy: number;
  textureForBounces: boolean;
  raysPerPass: number;
  /** The probe preset, falling back to the lightmap preset. */
  probeQuality: BakeQuality;
  bakeDirectionalSH: boolean;
}

/**
 * Apply the Godot defaults to the M4 options and validate them the way the
 * `LightmapGI` node does. (Exported for unit tests.)
 */
export function resolveIndirectOptions(options: BakeIndirectLightOptions): IndirectOptions {
  const bounces = options.bounces ?? DEFAULT_BOUNCES;
  // LightmapGI::set_bounces: ERR_FAIL_COND(p_bounces < 0 || p_bounces > 16)
  if (!Number.isInteger(bounces) || bounces < 0 || bounces > MAX_BOUNCES) {
    throw new RangeError(`bounces: ${bounces} is not an integer in 0..${MAX_BOUNCES} (Godot: LightmapGI.set_bounces)`);
  }
  const bounceIndirectEnergy = options.bounceIndirectEnergy ?? 1;
  if (!Number.isFinite(bounceIndirectEnergy) || bounceIndirectEnergy < 0) {
    throw new RangeError(`bounceIndirectEnergy: ${bounceIndirectEnergy} is not a finite non-negative number`);
  }
  const raysPerPass = options.raysPerPass ?? DEFAULT_RAYS_PER_PASS;
  if (!Number.isInteger(raysPerPass) || raysPerPass < 1) {
    throw new RangeError(`raysPerPass: ${raysPerPass} is not a positive integer`);
  }
  return {
    bounces,
    bounceIndirectEnergy,
    textureForBounces: options.textureForBounces ?? true,
    raysPerPass,
    probeQuality: options.probeQuality ?? options.quality ?? 'medium',
    bakeDirectionalSH: options.bakeDirectionalSH ?? false,
  };
}

/** The M5 options after defaults and validation. */
export interface FinishingOptions {
  /** The JNLM settings, or null when the denoiser is off. */
  denoise: { strength: number; range: number } | null;
  bakeShadowmask: boolean;
  blendSeamsDebug: boolean;
}

/**
 * Apply the defaults to the M5 options and validate them where Godot's node
 * would not. (Exported for unit tests.)
 */
export function resolveFinishingOptions(options: BakeLightmapOptions): FinishingOptions {
  // Godot: LightmapGI.use_denoiser defaults to true.
  const denoise = options.denoise === undefined ? { strength: 1, range: 8 } : options.denoise;
  if (denoise !== null) {
    // The property hints of LightmapGI: denoiser_strength ≥ 0.001 (a zero
    // light bandwidth makes the kernel's patch distance divide by zero),
    // denoiser_range 1…20 (a search window of nothing is not a filter).
    if (!Number.isFinite(denoise.strength) || denoise.strength <= 0) {
      throw new RangeError(`denoise.strength: ${denoise.strength} is not a finite positive number (Godot: LightmapGI.denoiser_strength)`);
    }
    if (!Number.isInteger(denoise.range) || denoise.range < 1) {
      throw new RangeError(`denoise.range: ${denoise.range} is not an integer ≥ 1 (Godot: LightmapGI.denoiser_range)`);
    }
  }
  return {
    denoise,
    bakeShadowmask: options.bakeShadowmask ?? false,
    blendSeamsDebug: options.blendSeamsDebug ?? false,
  };
}

/**
 * Map the bake body's outcome to the typed result: typed failures and
 * thrown signals free a device this bake created (a caller's device is
 * never touched); a successful result takes the device over.
 */
async function finishBake<T extends BakeGBufferResult | BakeDirectLightResult | BakeIndirectLightResult | BakeLightmapResult>(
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

async function runBake(scene: BakeScene, options: BakeDirectLightOptions, ctx: BakeContext, depth: 'gbuffer'): Promise<BakeGBufferResult>;
async function runBake(scene: BakeScene, options: BakeDirectLightOptions, ctx: BakeContext, depth: 'direct'): Promise<BakeDirectLightResult>;
async function runBake(scene: BakeScene, options: BakeIndirectLightOptions, ctx: BakeContext, depth: 'indirect'): Promise<BakeIndirectLightResult>;
async function runBake(scene: BakeScene, options: BakeLightmapOptions, ctx: BakeContext, depth: 'finish'): Promise<BakeLightmapResult>;
async function runBake(
  scene: BakeScene,
  options: BakeLightmapOptions,
  ctx: BakeContext,
  depth: BakeDepth,
): Promise<BakeGBufferResult | BakeDirectLightResult | BakeIndirectLightResult | BakeLightmapResult> {
  const bias = options.bias ?? 0.01;
  const supersampling = options.supersampling ?? 1;
  const atlasMaxSize = options.atlasMaxSize ?? 2048;
  // The M5 options, validated (bakeLightmap resolved them before any work;
  // the earlier entry points only read the denoiser settings).
  const finishing = resolveFinishingOptions(options);
  const denoise = finishing.denoise;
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
      { positions: mesh.positions, uv2: mesh.uv2!, uv: mesh.uv, triangleCount: mesh.triangleCount },
      mesh.material,
      size,
    );
  });

  const lights = assembleLights(scene.lights);
  const lightsBytes = packLightsBuffer(lights);

  // Godot passes the raw denoiser_range to the atlas sizing regardless of
  // whether the denoiser is on (padding always reserves it) …
  const paddingRange = denoise?.range ?? 8;
  // … but the push constant carries 1 when the denoiser is off
  // (`push_constant.denoiser_range = p_use_denoiser ? p_denoiser_range : 1.0`):
  // the un-occlusion kernel pushes a texel out by denoiser_range texels only
  // when a filter of that width follows.
  const denoiserRange = denoise?.range ?? 1;

  const deviceRequest = await requestBakeDevice({
    device: options.device,
    powerPreference: options.powerPreference,
  });
  if (!deviceRequest.ok) {
    return { ok: false, error: deviceRequest.error };
  }
  const device = deviceRequest.device;
  ctx.ownedDevice = deviceRequest.owned ? device : null;

  // Capability gate 1 (M6): before any GPU allocation, is this device up to
  // what every kernel needs? A conformant device always is; one created
  // with lowered `requiredLimits` may not be, and WebGPU would only report
  // that as validation errors on the pipelines (silent no-ops, §5.10).
  const deviceProblems = checkDeviceRequirements(device.limits);
  if (deviceProblems.length > 0) {
    return { ok: false, error: 'deviceLimitsTooLow', message: describeLimitProblems(deviceProblems) };
  }

  step(0.1, 'Determining optimal atlas size');
  const layout = blitMeshesIntoAtlas(
    images.map((img) => ({ width: img.albedo.width, height: img.albedo.height })),
    {
      maxTextureSize: atlasMaxSize,
      deviceMaxTextureSize: device.limits.maxTextureDimension2D,
      denoiserRange: paddingRange,
      supersamplingFactor: supersampling,
    },
  );
  if (!layout.ok) {
    return { ok: false, error: layout.error };
  }

  // Find any directional light suitable for shadowmasking — a directional
  // light whose bake mode is dynamic. Godot checks after the atlas layout
  // and disables the shadowmask with a warning when there is none.
  const warnings: string[] = [];
  const shadowmaskRequested = depth === 'finish' && finishing.bakeShadowmask;
  const dynamicDirectional = shadowmaskLightIndices(lights);
  const bakeShadowmask = shadowmaskRequested && dynamicDirectional.length > 0;
  if (shadowmaskRequested && !bakeShadowmask) {
    warnings.push('Shadowmask disabled: no directional light with their bake mode set to dynamic exists.');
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
    bounces: options.bounces ?? DEFAULT_BOUNCES,
    bounceIndirectEnergy: options.bounceIndirectEnergy ?? 1,
    // "Find the directional light index in the sorted lights array": the
    // first dynamic directional light of the type-sorted list.
    shadowmaskLightIdx: bakeShadowmask ? dynamicDirectional[0]! : -1,
    transparencyRays: MAX_TRANSPARENCY_RAYS,
    supersamplingFactor: supersampling,
  };

  const clusterData: ClusterData = packClusterData(accel.clusterIndices, accel.clusterAabbs);
  if (bakeShadowmask && dynamicDirectional.length > 1) {
    warnings.push(
      `${dynamicDirectional.length} directional lights detected for shadowmask baking. Only the first one will be used.`,
    );
  }

  /* GPU stages */

  step(0.47, 'Preparing shaders');
  step(0.49, 'Un-occluding geometry');

  // Capability gate 2 (M6): this scene's atlas layers and buffer sizes
  // against the device's limits — same reasoning as gate 1, one level up.
  // SH lightmaps quadruple the atlas arrays from the indirect entry point on.
  const shLayers =
    (depth === 'indirect' || depth === 'finish') && resolveIndirectOptions(options).bakeDirectionalSH ? 4 : 1;
  const sceneProblems = checkBakeNeeds(
    device.limits,
    bakeNeeds(layout.atlasSize, layout.atlasSlices * shLayers, {
      vertices: accel.vertices.byteLength,
      triangles: accel.triangles.byteLength,
      triangleIndices: accel.triangleIndices.byteLength,
      lights: lightsBytes.byteLength,
      seams: accel.seams.byteLength,
      probes: probesBytes.byteLength,
      clusterData: clusterData.buffer.byteLength,
      probeSh: (probesBytes.byteLength / 16) * PROBE_BUFFER_STRIDE,
    }),
  );
  if (sceneProblems.length > 0) {
    return { ok: false, error: 'sceneExceedsDeviceLimits', message: describeLimitProblems(sceneProblems) };
  }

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
      runGBufferStage(gpu, { denoiserRange, readback: depth === 'gbuffer' }),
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

    if (depth === 'gbuffer') {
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

    // The M4 options, validated (bakeIndirectLight / bakeLightmap resolved
    // them before any work; the earlier entry points only upload the two
    // scalar fields).
    const indirect = depth === 'direct' ? null : resolveIndirectOptions(options); // 'gbuffer' returned above

    step(0.5, 'Plot direct lighting');
    // Set ray count to the quality used for direct light and bounces.
    const rayCount = clampRayCount(QUALITY_RAY_COUNT[options.quality ?? 'medium']);
    const direct = await Promise.race([
      runDirectLightStage(gpu, {
        rayCount,
        denoiserRange,
        regions: planRegions(layout.atlasSize, options.regionSize ?? DEFAULT_REGION_SIZE),
        gbuffer: gbuffer.textures,
        shLightmaps: indirect?.bakeDirectionalSH ?? false,
        shadowmask: bakeShadowmask,
        onRegion: (count, total) => {
          const progress = directLightProgress(count, total);
          step(progress.fraction, progress.message);
        },
      }),
      deviceLost,
    ]);

    // (Only the 'indirect' depth gets past this return.)
    if (depth === 'direct' || indirect === null) {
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
    }

    /* SECONDARY (indirect) LIGHT PASS(ES) */

    // Godot creates the panorama texture with all the others; here it is
    // created when the first pass that can miss the scene needs it.
    let environment: EnvironmentTexture | undefined;
    const environmentFor = (): EnvironmentTexture => {
      environment ??= createEnvironmentTexture(gpu, scene.environment?.panorama);
      return environment;
    };

    // light_accum_tex: the texture the lightmap lives in;
    // light_accum_tex2: its swap partner (the stale half of the ping-pong
    // pair after the secondary pass) — the finishing passes swap between them.
    let lightmapTex = direct.textures.lightAccum;
    let staleTex = direct.textures.lightDest;
    if (indirect.bounces > 0) {
      step(0.6, 'Integrate indirect lighting');
      const secondary = await Promise.race([
        runIndirectLightStage(gpu, {
          rayCount,
          denoiserRange,
          regions: planRegions(layout.atlasSize, options.regionSize ?? DEFAULT_REGION_SIZE),
          raysPerPass: indirect.raysPerPass,
          gbuffer: gbuffer.textures,
          lightSource: direct.textures.lightSource,
          accumPair: [direct.textures.lightAccum, direct.textures.lightDest],
          environment: environmentFor(),
          textureForBounces: indirect.textureForBounces,
          shLightmaps: indirect.bakeDirectionalSH,
          onDispatch: (count, total) => {
            const progress = indirectLightProgress(count, total);
            step(progress.fraction, progress.message);
          },
        }),
        deviceLost,
      ]);
      lightmapTex = secondary.accum;
      staleTex = secondary.stale;
      if (!indirect.bakeDirectionalSH && depth !== 'finish') {
        // Nothing reads the stale half of the ping-pong pair any more (the
        // finishing passes of M5 swap it back in).
        registry.destroyTexture(secondary.stale);
      }
    }

    /* LIGHTPROBES */

    // Godot: "if (probe_positions.size())" — probe positions include the
    // endpoint probes it always creates, so this rarely skips.
    const probePositions = new Float32Array(probesBytes);
    const probeRayCount = clampRayCount(QUALITY_PROBE_RAY_COUNT[indirect.probeQuality]);
    let probes: BakedLightProbes | null = null;
    if (probePositions.length > 0) {
      const env = environmentFor();
      step(0.7, 'Baking light probes');
      probes = await Promise.race([
        runLightProbesStage(gpu, {
          probePositions,
          probeRayCount,
          raysPerPass: DEFAULT_RAYS_PER_PROBE_PASS,
          denoiserRange,
          lightSource: direct.textures.lightSource,
          environment: env,
          textureForBounces: indirect.textureForBounces,
          onDispatch: (i, rayIterations) => {
            const progress = lightProbesProgress(i, rayIterations);
            step(progress.fraction, progress.message);
          },
        }),
        deviceLost,
      ]);
    }
    // The indirect passes were the last readers of the panorama and of
    // light_source_tex (its readback was taken by the primary stage).
    if (environment !== undefined) {
      registry.destroyTexture(environment.texture);
    }
    registry.destroyTexture(direct.textures.lightSource);

    /* PACK L1 COEFFICIENTS (SH lightmaps) */

    if (indirect.bakeDirectionalSH) {
      // SWAP(light_accum_tex, light_accum_tex2); _pack_l1(source, dest)
      const packed = staleTex;
      await Promise.race([
        runPackL1Stage(gpu, { source: lightmapTex, dest: packed, denoiserRange }),
        deviceLost,
      ]);
      staleTex = lightmapTex;
      lightmapTex = packed;
    }

    const shLayers = indirect.bakeDirectionalSH ? 4 : 1;
    const layers = layout.atlasSlices * shLayers;
    const readLightAtlas = (texture: GPUTexture): Promise<ReadbackImage16F[]> =>
      withGpuValidation(device, 'Lightmap readback', async () => {
        const out: ReadbackImage16F[] = [];
        for (let i = 0; i < layers; i++) {
          out.push((await readbackSlice(device, texture, 'rgba16float', i)) as ReadbackImage16F);
        }
        return out;
      });

    if (depth !== 'finish') {
      /* readback (DEBUG_TEXTURES `4_light_secondary_*`) */

      step(0.9, 'Retrieving textures');
      const lightmap = await readLightAtlas(lightmapTex);

      return {
        ok: true,
        atlasSize: layout.atlasSize,
        atlasSlices: layout.atlasSlices,
        meshRects,
        lightmap,
        directLight: direct.lightmap,
        lightSource: direct.lightSource,
        rayCount,
        probeRayCount,
        probes,
        bounds,
        destroy: takeDevice(),
      };
    }

    /* FINISHING PASSES (M5): denoise → dilate → blend seams */

    // Godot's two light textures after the SWAPs so far: [0] is
    // light_accum_tex (the lightmap), [1] light_accum_tex2; every pass
    // starts with SWAP(light_accum_tex, light_accum_tex2) and reads [1]
    // into [0]. Same for the shadowmask pair.
    const lightPair: [GPUTexture, GPUTexture] = [lightmapTex, staleTex];
    const swap = (pair: [GPUTexture, GPUTexture]): void => {
      const first = pair[0];
      pair[0] = pair[1]!;
      pair[1] = first!;
    };
    const shadowmaskPair: [GPUTexture, GPUTexture] | null =
      direct.textures.shadowmask === null ? null : [direct.textures.shadowmask[0], direct.textures.shadowmask[1]];

    // Not a Godot step: the un-finished lightmap is read back here for the
    // demo and the analytic self-check (what `bakeIndirectLight` returns).
    const rawLightmap = await readLightAtlas(lightmapTex);

    const regionSize = options.regionSize ?? DEFAULT_REGION_SIZE;
    if (denoise !== null) {
      step(0.8, 'Denoising');
      const onSlice = (s: number, atlasSlices: number): void => {
        const progress = denoiseProgress(s, atlasSlices);
        step(progress.fraction, progress.message);
      };
      // SWAP(light_accum_tex, light_accum_tex2);
      // _denoise(light_accum_tex2, normal_tex, light_accum_tex, unocclude_tex, …)
      swap(lightPair);
      await Promise.race([
        runDenoiseStage(gpu, {
          source: lightPair[1],
          dest: lightPair[0],
          normal: gbuffer.textures.normal,
          unocclude: gbuffer.textures.unocclude,
          strength: denoise.strength,
          range: denoise.range,
          regions: planDenoiseRegions(layout.atlasSize, regionSize, indirect.bakeDirectionalSH),
          shLightmaps: indirect.bakeDirectionalSH,
          variant: 'lightmap',
          denoiserRange,
          onSlice,
        }),
        deviceLost,
      ]);
      if (shadowmaskPair !== null) {
        // SWAP(shadowmask_tex, shadowmask_tex2); the same denoise over the
        // shadowmasks (never SH: slice_count 1).
        swap(shadowmaskPair);
        await Promise.race([
          runDenoiseStage(gpu, {
            source: shadowmaskPair[1],
            dest: shadowmaskPair[0],
            normal: gbuffer.textures.normal,
            unocclude: gbuffer.textures.unocclude,
            strength: denoise.strength,
            range: denoise.range,
            regions: planDenoiseRegions(layout.atlasSize, regionSize, false),
            shLightmaps: false,
            variant: 'shadowmask',
            denoiserRange,
            onSlice,
          }),
          deviceLost,
        ]);
      }
    }
    // The denoiser was the G-buffer's last consumer (not a Godot step: it
    // frees everything at the end of bake()).
    registry.destroyTexture(gbuffer.textures.position);
    registry.destroyTexture(gbuffer.textures.normal);
    registry.destroyTexture(gbuffer.textures.unocclude);

    /* DILATE */
    {
      // SWAP(light_accum_tex, light_accum_tex2);
      // _dilate(light_accum_tex2, light_accum_tex, atlas_slices * (p_bake_sh ? 4 : 1))
      swap(lightPair);
      await Promise.race([
        runDilateStage(gpu, { source: lightPair[1], dest: lightPair[0], layers, denoiserRange, variant: 'lightmap' }),
        deviceLost,
      ]);
      if (shadowmaskPair !== null) {
        // SWAP(shadowmask_tex, shadowmask_tex2); _dilate(shadowmask_tex2, shadowmask_tex, atlas_slices)
        swap(shadowmaskPair);
        await Promise.race([
          runDilateStage(gpu, {
            source: shadowmaskPair[1],
            dest: shadowmaskPair[0],
            layers: layout.atlasSlices,
            denoiserRange,
            variant: 'shadowmask',
          }),
          deviceLost,
        ]);
      }
    }

    /* BLEND SEAMS */
    await Promise.race([
      runBlendSeamsStage(gpu, {
        accum: lightPair[0],
        copyTarget: lightPair[1],
        depth: gbuffer.textures.depth,
        layers,
        subslices: shLayers,
        debug: finishing.blendSeamsDebug,
      }),
      deviceLost,
    ]);

    // The seam blend was the depth buffer's last consumer (not a Godot
    // step: it frees the raster resources at the end of bake()).
    registry.destroyTexture(gbuffer.textures.depth);

    step(0.9, 'Retrieving textures');
    // BLEND SEAMS renders into light_accum_tex — the pair's [0] again.
    const lightmap = await readLightAtlas(lightPair[0]);
    let shadowmasks: ReadbackImageR8[] | null = null;
    if (shadowmaskPair !== null) {
      shadowmasks = [];
      for (let i = 0; i < layout.atlasSlices; i++) {
        // "img->convert(Image::FORMAT_R8)": the red channel of the rgba8 atlas.
        shadowmasks.push(rgba8ToR8((await readbackSlice(device, shadowmaskPair[0], 'rgba8unorm', i)) as ReadbackImage8));
      }
    }

    return {
      ok: true,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      meshRects,
      lightmap,
      rawLightmap,
      directLight: direct.lightmap,
      lightSource: direct.lightSource,
      shadowmasks,
      warnings,
      rayCount,
      probeRayCount,
      probes,
      bounds,
      destroy: takeDevice(),
    };
  } catch (error) {
    registry.destroyAll();
    throw error;
  }
}

/**
 * The directional lights a shadowmask can be baked from — Godot's "Find any
 * directional light suitable for shadowmasking": `lights[i].type ==
 * LIGHT_TYPE_DIRECTIONAL && !lights[i].static_bake`. Their indices in the
 * type-sorted light list, in order; the first is the one the primary kernel
 * stores (`shadowmask_light_idx`, "Only %s will be used"). (Exported for
 * unit tests.)
 */
export function shadowmaskLightIndices(lights: readonly GpuLight[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < lights.length; i++) {
    if (lights[i]!.type === LIGHT_TYPE_DIRECTIONAL && lights[i]!.staticBake === 0) {
      out.push(i);
    }
  }
  return out;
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
