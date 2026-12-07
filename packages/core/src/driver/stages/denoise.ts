/**
 * Port of `LightmapperRD::_denoise` — the JNLM denoiser pass over a light
 * atlas: the region-chunked dispatch loop of the `denoise` kernel
 * (lm_denoise.wgsl for the lightmaps, lm_denoise_shadowmask.wgsl for the
 * shadowmasks — one filter, two storage formats).
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — the `DenoiseParams` defaults,
 * `dilate_or_denoise_common_uniforms` + bindings 2–4, the region size
 * ("We denoise in fixed size regions and synchronize execution to avoid GPU
 * timeouts. We use a region with 1/4 the amount of pixels if we're denoising
 * SH lightmaps, as all four of them are denoised in the shader in one
 * dispatch"), the loop (per slice / region: push constant, compute list,
 * `submit()` + `sync()`, step function) and the buffer's lifetime.
 * License: MIT (Godot Engine contributors; the JNLM attribution block is in
 * packages/shaders/wgsl/lm_denoise_inc.wgsl; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - Progress fractions and messages copy Godot's `p_step_function` calls:
 *    0.8 "Denoising" before the pass, then 0.8 + s/atlas_slices·0.1
 *    "Denoising N%" after every SLICE — where, as upstream, the fraction
 *    counts the 0-based slice and the percent the 1-based one (the last slice
 *    reports 100 % at 0.8 + 0.1·(n−1)/n). With shadowmasks the pass runs a
 *    second time over them and the same messages are reported again.
 *    Returning `false` from `onSlice` aborts at the next slice boundary.
 *  - ADR-0009: one submit per region + `await device.queue.onSubmittedWorkDone()`.
 *  - The push constant's `ray_count` / `ray_from` / `ray_to` / `probe_count`
 *    are leftovers of the lightmap passes upstream and unread by this
 *    kernel — they are written as zero. `atlas_slice` selects the slice,
 *    `region_ofs` the region.
 *  - PORT (formats): see the kernel headers — the shadowmask run binds an
 *    rgba8unorm `dest_light` where upstream declares rgba16f over an rgba8
 *    image.
 *
 * The stage rejects on the first GPU validation error (driver/error-scope.ts)
 * and on cancellation; the orchestrator frees the bake's resources.
 */

import { lmDenoise, lmDenoiseShadowmask } from '@lightmapper/shaders';
import { divisionRoundUp, nearestPowerOf2 } from '../../math/bits.js';
import { BUFFER_USAGE, SHADER_STAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import {
  STRUCT_SIZES,
  writeDenoiseParams,
  writeParams,
  type GpuDenoiseParams,
  type GpuParams,
} from '../../layout/structs.js';
import type { AtlasRegion } from './direct-light.js';

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/**
 * Godot's constants of `_denoise` (the rest of `DenoiseParams` is the user's
 * `denoiser_strength` / `denoiser_range` and the SH flag).
 */
export const DENOISE_SPATIAL_BANDWIDTH = 5;
export const DENOISE_ALBEDO_BANDWIDTH = 1;
export const DENOISE_NORMAL_BANDWIDTH = 0.1;
export const DENOISE_FILTER_STRENGTH = 10;

/** Which atlas the pass denoises — the storage format of `dest_light`. */
export type DenoiseVariant = 'lightmap' | 'shadowmask';

/**
 * `DenoiseParams` as `_denoise` fills it: `spatial_bandwidth = 5.0f`,
 * `light_bandwidth = p_denoiser_strength`, `albedo_bandwidth = 1.0f`,
 * `normal_bandwidth = 0.1f`, `filter_strength = 10.0f`,
 * `half_search_window = p_denoiser_range`,
 * `slice_count = p_bake_sh ? 4 : 1`.
 */
export function denoiseParams(strength: number, range: number, shLightmaps: boolean): GpuDenoiseParams {
  return {
    spatialBandwidth: DENOISE_SPATIAL_BANDWIDTH,
    lightBandwidth: strength,
    albedoBandwidth: DENOISE_ALBEDO_BANDWIDTH,
    normalBandwidth: DENOISE_NORMAL_BANDWIDTH,
    halfSearchWindow: range,
    filterStrength: DENOISE_FILTER_STRENGTH,
    sliceCount: shLightmaps ? 4 : 1,
    pad: 0,
  };
}

/**
 * `max_region_size` of `_denoise`:
 * `const int user_region_size = nearest_power_of_2_templated(int(region_size));
 * const int max_region_size = p_bake_sh ? user_region_size / 2 : user_region_size;`
 * — integer division. (Exported for unit tests.)
 */
export function denoiseRegionSize(regionSize: number, shLightmaps: boolean): number {
  const userRegionSize = nearestPowerOf2(Math.trunc(regionSize));
  return shLightmaps ? Math.trunc(userRegionSize / 2) : userRegionSize;
}

/**
 * Tile the atlas for the denoise pass: Godot's region loop over
 * `max_region_size` (x outer, y inner), the last region per axis clipped to
 * the atlas. With SH lightmaps the regions are a quarter the area — one
 * dispatch denoises all four layers of a slice.
 */
export function planDenoiseRegions(
  atlasSize: readonly [number, number],
  regionSize: number,
  shLightmaps: boolean,
): AtlasRegion[] {
  const maxRegionSize = denoiseRegionSize(regionSize, shLightmaps);
  if (!(maxRegionSize >= 1)) {
    // Upstream divides by zero here (`division_round_up(w, 0)`).
    throw new RangeError(
      `planDenoiseRegions: a region size of ${regionSize} halves to ${maxRegionSize} for SH lightmaps — ` +
        'the denoise regions must be at least 1 texel wide',
    );
  }
  const xRegions = divisionRoundUp(atlasSize[0], maxRegionSize);
  const yRegions = divisionRoundUp(atlasSize[1], maxRegionSize);
  const regions: AtlasRegion[] = [];
  for (let i = 0; i < xRegions; i++) {
    for (let j = 0; j < yRegions; j++) {
      const x = i * maxRegionSize;
      const y = j * maxRegionSize;
      const w = Math.min((i + 1) * maxRegionSize, atlasSize[0]) - x;
      const h = Math.min((j + 1) * maxRegionSize, atlasSize[1]) - y;
      regions.push({ x, y, w, h, groupsX: divisionRoundUp(w, 8), groupsY: divisionRoundUp(h, 8) });
    }
  }
  return regions;
}

/** One compute dispatch of the denoise pass: a slice/region pair and its push constant. */
export interface DenoiseDispatch {
  atlasSlice: number;
  region: AtlasRegion;
  params: GpuParams;
}

/**
 * The full dispatch schedule of the denoise pass: every region of every
 * slice, slices outer. Only `atlas_slice` and `region_ofs` are read by the
 * kernel.
 */
export function planDenoiseDispatches(
  atlasSlices: number,
  regions: readonly AtlasRegion[],
  denoiserRange: number,
): DenoiseDispatch[] {
  const dispatches: DenoiseDispatch[] = [];
  for (let slice = 0; slice < atlasSlices; slice++) {
    for (const region of regions) {
      dispatches.push({
        atlasSlice: slice,
        region,
        params: {
          atlasSlice: slice,
          rayCount: 0,
          rayFrom: 0,
          rayTo: 0,
          regionOfs: [region.x, region.y],
          probeCount: 0,
          denoiserRange,
        },
      });
    }
  }
  return dispatches;
}

/**
 * Godot's step after slice `s` (0-based) of `atlasSlices`:
 * `percent = (s + 1) * 100 / p_atlas_slices` (integer division) and
 * `p = float(s) / p_atlas_slices * 0.1` on top of the 0.8 base fraction.
 */
export function denoiseProgress(s: number, atlasSlices: number): { fraction: number; message: string } {
  return {
    fraction: 0.8 + (s / atlasSlices) * 0.1,
    message: `Denoising ${Math.trunc(((s + 1) * 100) / atlasSlices)}%`,
  };
}

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface DenoiseStageOptions {
  /** The atlas before this pass — `light_accum_tex2` (after the SWAP) or `shadowmask_tex2`. */
  source: GPUTexture;
  /** The atlas after this pass — `light_accum_tex` or `shadowmask_tex`. Must differ from `source`. */
  dest: GPUTexture;
  /** `normal_tex` — the G-buffer normal atlas (rgba16float). */
  normal: GPUTexture;
  /** `unocclude_tex` — the post-unocclusion G-buffer atlas (rgba32float). */
  unocclude: GPUTexture;
  /** Godot `p_denoiser_strength` → `DenoiseParams.light_bandwidth`. */
  strength: number;
  /** Godot `p_denoiser_range` → `DenoiseParams.half_search_window`. */
  range: number;
  /** Region tiling (`planDenoiseRegions`). */
  regions: readonly AtlasRegion[];
  /** `p_bake_sh`: four layers per slice, denoised in one dispatch. */
  shLightmaps: boolean;
  /** The lightmaps (rgba16float) or the shadowmasks (rgba8unorm). */
  variant: DenoiseVariant;
  /** `push_constant.denoiser_range`, carried along (unread by this kernel). */
  denoiserRange: number;
  /**
   * Called after every dispatched SLICE with (s, atlasSlices) — progress and
   * cancellation (Godot's step function). Throwing aborts the stage at that
   * slice boundary.
   */
  onSlice: (s: number, atlasSlices: number) => void;
}

/** How many compute dispatches / submits the pass ran. */
export interface DenoiseStageOutput {
  dispatches: number;
}

/**
 * Denoise `source` into `dest`. Rejects with `GpuValidationError` on the
 * first GPU validation error, with whatever `onSlice` threw on cancellation.
 */
export function runDenoiseStage(gpu: GpuBake, options: DenoiseStageOptions): Promise<DenoiseStageOutput> {
  return withGpuValidation(gpu.device, 'Denoise stage', () => denoiseStageBody(gpu, options));
}

async function denoiseStageBody(gpu: GpuBake, options: DenoiseStageOptions): Promise<DenoiseStageOutput> {
  const { device, registry } = gpu;

  /* --- DenoiseParams uniform (Godot: uniform_buffer_create + buffer_update) --- */

  const dBytes = new ArrayBuffer(STRUCT_SIZES.denoiseParams);
  writeDenoiseParams(new DataView(dBytes), 0, denoiseParams(options.strength, options.range, options.shLightmaps));
  const denoiseParamsBuffer = registry.bufferWithData(
    { label: 'lightmapper-denoise-params', size: STRUCT_SIZES.denoiseParams, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST },
    dBytes,
  );

  /* --- denoise uniform set (set 1) + pipeline -------------------------- */

  const compute = SHADER_STAGE.COMPUTE;
  const destFormat = options.variant === 'shadowmask' ? 'rgba8unorm' : 'rgba16float';
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_denoise-io',
    entries: [
      // dilate_or_denoise_common_uniforms
      { binding: 0, visibility: compute, storageTexture: { access: 'write-only', format: destFormat, viewDimension: '2d-array' } }, // dest_light
      { binding: 1, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_light
      { binding: 2, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_normal
      // rgba32float is only sampleable (never filterable) in core WebGPU.
      { binding: 3, visibility: compute, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } }, // unocclude_mask
      { binding: 4, visibility: compute, buffer: { type: 'uniform', minBindingSize: STRUCT_SIZES.denoiseParams } }, // denoise_params
    ],
  });
  const asArray = (texture: GPUTexture) => texture.createView({ dimension: '2d-array' });
  const bindGroup1 = device.createBindGroup({
    label: 'lm_denoise-io',
    layout: group1Layout,
    entries: [
      { binding: 0, resource: asArray(options.dest) },
      { binding: 1, resource: asArray(options.source) },
      { binding: 2, resource: asArray(options.normal) },
      { binding: 3, resource: asArray(options.unocclude) },
      { binding: 4, resource: { buffer: denoiseParamsBuffer } },
    ],
  });
  const pipeline = device.createComputePipeline({
    label: options.variant === 'shadowmask' ? 'lm_denoise_shadowmask' : 'lm_denoise',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({
        label: options.variant === 'shadowmask' ? 'lm_denoise_shadowmask' : 'lm_denoise',
        code: options.variant === 'shadowmask' ? lmDenoiseShadowmask : lmDenoise,
      }),
      entryPoint: 'main',
      // No override constant: nothing this kernel reaches uses the shared
      // include's cluster offset (playbook §5.21) — naming it would silently
      // invalidate the pipeline.
    },
  });

  /* --- DENOISE: one submit per region, a step after each slice -------- */

  const atlasSlices = gpu.atlasSlices;
  const dispatches = planDenoiseDispatches(atlasSlices, options.regions, options.denoiserRange);

  try {
    for (let index = 0; index < dispatches.length; index++) {
      const { region, params } = dispatches[index]!;
      const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
      writeParams(new DataView(pBytes), 0, params);

      const encoder = device.createCommandEncoder({ label: `lm_denoise-s${params.atlasSlice}-${region.x}-${region.y}` });
      const pass = encoder.beginComputePass({ label: 'lm_denoise' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, gpu.baseBindGroup);
      pass.setBindGroup(1, bindGroup1);
      pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
      pass.dispatchWorkgroups(region.groupsX, region.groupsY);
      pass.end();

      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone(); // rd->sync()
      gpu.ring.markSynced();

      // The step function runs after a slice's LAST region — aborting there
      // skips every later slice, as upstream returns BAKE_ERROR_USER_ABORTED.
      const next = dispatches[index + 1];
      if (next === undefined || next.atlasSlice !== params.atlasSlice) {
        options.onSlice(params.atlasSlice, atlasSlices);
      }
    }
  } finally {
    // Godot frees the params buffer with the pass, on every path.
    registry.destroyBuffer(denoiseParamsBuffer);
  }

  return { dispatches: dispatches.length };
}
