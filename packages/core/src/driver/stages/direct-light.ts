/**
 * Port of the PRIMARY (direct) LIGHT PASS of `LightmapperRD::bake` — the
 * region-chunked dispatch loop of the `primary` kernel (lm_primary.wgsl)
 * and the two light textures it writes:
 *   light_source_tex  ← dest_light  (light_for_bounces)  — `2_light_primary_*.exr`
 *   light_accum_tex   ← accum_light (light_for_texture)  — the lightmap
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — the ray-count selection +
 * `CLAMP`, `max_region_size = nearest_power_of_2(region_size)`, the region
 * loop (per region: push constant, compute list, `submit()` + `sync()`,
 * step function), the PRIMARY uniform set, and the quality presets of
 * register_types.cpp (`*_quality_ray_count`).
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - Progress fractions and messages copy Godot's `p_step_function` calls:
 *    0.5 "Plot direct lighting" before the loop, then 0.5 + count/total·0.1
 *    "Plot direct lighting N%" after every region. Returning `false` from
 *    `onProgress` aborts at the next region boundary (BAKE_ERROR_USER_ABORTED).
 *  - ADR-0009: Godot submits and syncs per ≤ region_size² block to avoid GPU
 *    watchdog resets. Here every region is its own submit followed by
 *    `await device.queue.onSubmittedWorkDone()` — the non-blocking
 *    equivalent, which yields to the event loop between regions.
 *  - ADR-0015: the kernel's USE_SH_LIGHTMAPS / USE_SHADOWMASK variants are
 *    pipeline override constants. USE_SH_LIGHTMAPS is an option (M4): with it
 *    on, accum_light has 4 × atlas_slices layers (L0, L1n1, L1n0, L1p1 per
 *    slice). `shadowmask` (M5) is Godot `p_bake_shadowmask`: the primary
 *    kernel then stores the shadow of `bake_params.shadowmask_light_idx`
 *    into a rgba8unorm atlas — two of them exist, `shadowmask_tex` and
 *    `shadowmask_tex2`, the pair the denoise and dilate passes swap. Binding
 *    5 stays in every pipeline's interface, so a 1×1×1 dummy stands in
 *    while the variant is off (and is freed with the pass, as before).
 *  - PORT: Godot also creates and clears `light_dest_tex` and binds it to
 *    the primary pass as "will be unused". The kernel declares no binding 1
 *    (see lm_primary.wgsl), so nothing is bound there — but the texture
 *    still exists: it is `light_accum_tex2`, the partner the secondary
 *    pass ping-pongs its accumulation into (stages/indirect-light.ts).
 *    WebGPU zeroes it on creation, which is what Godot's explicit clear does.
 *  - PORT: Godot clears the light textures to (0,0,0,0) after creating
 *    them. WebGPU textures are zero-initialized on creation, which is what
 *    empty texels keep: the kernel returns early for them.
 *
 * The stage rejects on the first GPU validation error (driver/error-scope.ts)
 * and on cancellation; the orchestrator frees the bake's resources.
 */

import { lmPrimary } from '@lightmapper/shaders';
import { SHADER_STAGE, TEXTURE_USAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { readbackSlice, type ReadbackImage16F } from '../readback.js';
import { divisionRoundUp, nearestPowerOf2 } from '../../math/bits.js';
import { STRUCT_SIZES, writeParams, type GpuParams } from '../../layout/structs.js';
import type { GBufferTextures } from './gbuffer.js';

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/** Godot `BakeQuality` → `*_quality_ray_count` (register_types.cpp defaults, docs/DESIGN.md §2). */
export const QUALITY_RAY_COUNT = {
  low: 32,
  medium: 128,
  high: 512,
  ultra: 2048,
} as const;

export type BakeQuality = keyof typeof QUALITY_RAY_COUNT;

/** `push_constant.ray_count = CLAMP(ray_count, 16u, 8192u)`. */
export const RAY_COUNT_MIN = 16;
export const RAY_COUNT_MAX = 8192;

/** Godot `rendering/lightmapping/bake_performance/region_size` default. */
export const DEFAULT_REGION_SIZE = 512;

/**
 * `CLAMP(push_constant.ray_count, 16u, 8192u)` on the uint32 push constant.
 *
 * NOTE (upstream quirk, lm_direct_light_inc.wgsl): below 32 rays the
 * soft-shadow loop of lights with `size > 0` divides 0 by 0, so the lightmap
 * picks up NaNs — Godot behaves the same; its presets never go below 32.
 */
export function clampRayCount(rayCount: number): number {
  return Math.min(Math.max(Math.trunc(rayCount), RAY_COUNT_MIN), RAY_COUNT_MAX);
}

/** One ≤ region_size² block of one atlas slice (Godot's innermost loop body). */
export interface AtlasRegion {
  /** Texel offset (`push_constant.region_ofs`). */
  x: number;
  y: number;
  /** Texel extent; the last region per axis is clipped to the atlas. */
  w: number;
  h: number;
  /** Workgroup counts — `division_round_up(w|8, 8)` for the 8×8 kernel. */
  groupsX: number;
  groupsY: number;
}

/**
 * Tile the atlas the way the primary / secondary / denoise passes do:
 * `max_region_size = nearest_power_of_2(region_size)`, regions in Godot's
 * loop order (x outer, y inner).
 */
export function planRegions(atlasSize: readonly [number, number], regionSize: number = DEFAULT_REGION_SIZE): AtlasRegion[] {
  const maxRegionSize = nearestPowerOf2(Math.trunc(regionSize));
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

/** One compute dispatch of the pass: a slice/region pair and its push constant. */
export interface DirectLightDispatch {
  atlasSlice: number;
  region: AtlasRegion;
  params: GpuParams;
}

/**
 * The full dispatch schedule of the primary pass: every region of every
 * slice, slices outer. `ray_from`/`ray_to`/`probe_count` stay at the
 * zero-initialized push constant's values.
 */
export function planDirectLightDispatches(
  atlasSlices: number,
  regions: readonly AtlasRegion[],
  rayCount: number,
  denoiserRange: number,
): DirectLightDispatch[] {
  const dispatches: DirectLightDispatch[] = [];
  for (let slice = 0; slice < atlasSlices; slice++) {
    for (const region of regions) {
      dispatches.push({
        atlasSlice: slice,
        region,
        params: {
          atlasSlice: slice,
          rayCount,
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
 * Godot's step after each submitted region:
 * `percent = count * 100 / total` (integer division) and
 * `p = float(count) / total * 0.1` on top of the 0.5 base fraction.
 */
export function directLightProgress(count: number, total: number): { fraction: number; message: string } {
  return {
    fraction: 0.5 + (count / total) * 0.1,
    message: `Plot direct lighting ${Math.trunc((count * 100) / total)}%`,
  };
}

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface DirectLightStageOptions {
  /** `push_constant.ray_count` for the pass (clamp with `clampRayCount` like Godot). */
  rayCount: number;
  /** `push_constant.denoiser_range`, carried over from the unocclude pass unchanged. */
  denoiserRange: number;
  /** Region tiling (`planRegions`). */
  regions: readonly AtlasRegion[];
  /** The post-unocclusion G-buffer this pass samples. */
  gbuffer: GBufferTextures;
  /**
   * ADR-0015 `USE_SH_LIGHTMAPS`: accumulate the static lights as L0/L1 SH
   * coefficients into 4 layers per slice (Godot `p_bake_sh`). Default false.
   */
  shLightmaps?: boolean;
  /**
   * Godot `p_bake_shadowmask` → `USE_SHADOWMASK` (ADR-0015): store the shadow
   * of the directional light `bake_params.shadowmask_light_idx` names into
   * a rgba8unorm atlas (rgb = shadow, a = 1 on covered texels). The caller
   * decides whether one exists — Godot disables shadowmasks when no
   * dynamic directional light does. Default false.
   */
  shadowmask?: boolean;
  /**
   * Called after every submitted region with (count, total) — progress and
   * cancellation (Godot's step function). Throwing aborts the stage at that
   * region boundary.
   */
  onRegion: (count: number, total: number) => void;
}

/** The live light textures after the primary pass (Godot's three light textures). */
export interface LightTextures {
  /** `light_source_tex` — every light × indirect_energy × exposure: the bounce and probe passes' input. */
  lightSource: GPUTexture;
  /** `light_accum_tex` — the direct lightmap (4 layers per slice with SH lightmaps). */
  lightAccum: GPUTexture;
  /**
   * `light_dest_tex` (== `light_accum_tex2`): zero-initialized, unused by
   * the primary pass — the secondary pass's first ping-pong destination.
   */
  lightDest: GPUTexture;
  /**
   * `shadowmask_tex` and `shadowmask_tex2` ("shadowmask" block,
   * DATA_FORMAT_R8G8B8A8_UNORM, each cleared to (0,0,0,0)): only when
   * shadowmasks are baked; the denoise and dilate passes swap the pair.
   */
  shadowmask: readonly [GPUTexture, GPUTexture] | null;
}

export interface DirectLightStageOutputs {
  /** `light_source_tex` per slice (rgbah words): light × indirect_energy × exposure_normalization. */
  lightSource: ReadbackImage16F[];
  /** `light_accum_tex` per slice (rgbah words): the direct-light lightmap. */
  lightmap: ReadbackImage16F[];
  /** Live textures for the later stages (secondary pass, probes). */
  textures: LightTextures;
}

/**
 * Run the primary pass and read both light textures back.
 * Rejects with `GpuValidationError` on the first GPU validation error, with
 * whatever `onRegion` threw on cancellation.
 */
export function runDirectLightStage(gpu: GpuBake, options: DirectLightStageOptions): Promise<DirectLightStageOutputs> {
  return withGpuValidation(gpu.device, 'Direct-light stage', () => directLightStageBody(gpu, options));
}

async function directLightStageBody(gpu: GpuBake, options: DirectLightStageOptions): Promise<DirectLightStageOutputs> {
  const { device, registry } = gpu;
  const [width, height] = gpu.atlasSize;
  const slices = gpu.atlasSlices;

  /* --- lightmap textures (Godot: "lightmap" block, R16G16B16A16_SFLOAT) --- */

  // COLOR_ATTACHMENT | SAMPLING | STORAGE | CAN_COPY_FROM | CAN_COPY_TO | CAN_UPDATE
  const lightUsage =
    TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.STORAGE_BINDING |
    TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST;
  const lightSize = { width, height, depthOrArrayLayers: slices };
  // "if (p_bake_sh) { tf.array_layers *= 4; }"
  const shLightmaps = options.shLightmaps === true;
  const accumLayers = shLightmaps ? slices * 4 : slices;
  const lightSourceTex = registry.texture({ label: 'lightmapper-light-source', size: lightSize, format: 'rgba16float', usage: lightUsage });
  const lightAccumTex = registry.texture({
    label: 'lightmapper-light-accum',
    size: { width, height, depthOrArrayLayers: accumLayers },
    format: 'rgba16float',
    usage: lightUsage,
  });
  // light_dest_tex (light_accum_tex2): cleared to (0,0,0,0) by Godot and
  // bound to the primary pass as "will be unused" — the secondary pass's
  // first ping-pong destination here.
  const lightDestTex = registry.texture({
    label: 'lightmapper-light-dest',
    size: { width, height, depthOrArrayLayers: accumLayers },
    format: 'rgba16float',
    usage: lightUsage,
  });

  // shadowmask (Godot: "if (p_bake_shadowmask) { … R8G8B8A8_UNORM … }",
  // "COLOR_ATTACHMENT | SAMPLING | STORAGE | CAN_COPY_FROM | CAN_COPY_TO |
  // CAN_UPDATE"; each cleared to (0,0,0,0), which is WebGPU's zero init).
  const shadowmask = options.shadowmask === true;
  const shadowmaskUsage =
    TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.STORAGE_BINDING |
    TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.COPY_DST;
  const shadowmaskPair: readonly [GPUTexture, GPUTexture] | null = shadowmask
    ? [
        registry.texture({ label: 'lightmapper-shadowmask', size: lightSize, format: 'rgba8unorm', usage: shadowmaskUsage }),
        registry.texture({ label: 'lightmapper-shadowmask-2', size: lightSize, format: 'rgba8unorm', usage: shadowmaskUsage }),
      ]
    : null;
  // Binding 5 exists in every lm_primary layout (ADR-0015); with the
  // shadowmask variant off it gets a 1×1×1 stand-in.
  const shadowmaskDummy = shadowmask
    ? null
    : registry.texture({
        label: 'lightmapper-shadowmask-dummy',
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: TEXTURE_USAGE.STORAGE_BINDING,
      });
  const shadowmaskBinding = (shadowmaskPair ?? [shadowmaskDummy!])[0]!;

  /* --- PRIMARY uniform set (set 1) + pipeline -------------------------- */

  const compute = SHADER_STAGE.COMPUTE;
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_primary-io',
    entries: [
      { binding: 0, visibility: compute, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } }, // dest_light
      // rgba32float is only sampleable (never filterable) in core WebGPU.
      { binding: 2, visibility: compute, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } }, // source_position
      { binding: 3, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_normal
      { binding: 4, visibility: compute, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } }, // accum_light
      { binding: 5, visibility: compute, storageTexture: { access: 'write-only', format: 'rgba8unorm', viewDimension: '2d-array' } }, // shadowmask
    ],
  });
  const bindGroup1 = device.createBindGroup({
    label: 'lm_primary-io',
    layout: group1Layout,
    entries: [
      { binding: 0, resource: lightSourceTex.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: options.gbuffer.position.createView({ dimension: '2d-array' }) },
      { binding: 3, resource: options.gbuffer.normal.createView({ dimension: '2d-array' }) },
      { binding: 4, resource: lightAccumTex.createView({ dimension: '2d-array' }) },
      { binding: 5, resource: shadowmaskBinding.createView({ dimension: '2d-array' }) },
    ],
  });
  const pipeline = device.createComputePipeline({
    label: 'lm_primary',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({ label: 'lm_primary', code: lmPrimary }),
      entryPoint: 'main',
      constants: {
        cluster_aabb_offset_u32: gpu.clusterAabbOffsetU32,
        USE_SH_LIGHTMAPS: shLightmaps ? 1 : 0,
        USE_SHADOWMASK: shadowmask ? 1 : 0,
      },
    },
  });

  /* --- PRIMARY (direct) LIGHT PASS: one submit per region ---------------- */

  const dispatches = planDirectLightDispatches(slices, options.regions, options.rayCount, options.denoiserRange);
  const total = dispatches.length;

  for (let count = 1; count <= total; count++) {
    const { region, params } = dispatches[count - 1]!;
    const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
    writeParams(new DataView(pBytes), 0, params);

    const encoder = device.createCommandEncoder({ label: `lm_primary-s${params.atlasSlice}-${region.x}-${region.y}` });
    const pass = encoder.beginComputePass({ label: 'lm_primary' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, gpu.baseBindGroup);
    pass.setBindGroup(1, bindGroup1);
    pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
    pass.dispatchWorkgroups(region.groupsX, region.groupsY);
    pass.end();

    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone(); // rd->sync()
    gpu.ring.markSynced();

    options.onRegion(count, total);
  }

  // The stand-in only ever backs an unused binding.
  if (shadowmaskDummy !== null) {
    registry.destroyTexture(shadowmaskDummy);
  }

  /* --- readback (DEBUG_TEXTURES `2_light_primary_*` + the lightmap) ----- */

  const lightSource: ReadbackImage16F[] = [];
  const lightmap: ReadbackImage16F[] = [];
  for (let i = 0; i < slices; i++) {
    lightSource.push((await readbackSlice(device, lightSourceTex, 'rgba16float', i)) as ReadbackImage16F);
  }
  // With SH lightmaps the accumulator holds 4 layers per slice (L0 + L1).
  for (let i = 0; i < accumLayers; i++) {
    lightmap.push((await readbackSlice(device, lightAccumTex, 'rgba16float', i)) as ReadbackImage16F);
  }

  return {
    lightSource,
    lightmap,
    textures: { lightSource: lightSourceTex, lightAccum: lightAccumTex, lightDest: lightDestTex, shadowmask: shadowmaskPair },
  };
}
