/**
 * Port of the LIGHTPROBES block of `LightmapperRD::bake` — the ray-chunked
 * dispatch loop of the `light_probes` kernel (lm_light_probes.wgsl) and the
 * buffer readback that yields the probes' SH coefficients.
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — `storage_buffer_create(sizeof(float)
 * * 4 * 9 * probe_positions.size())`, the `*_quality_probe_ray_count`
 * presets + `CLAMP`, `max_rays_per_probe_pass`, the loop (per chunk: push
 * constant, compute list, `submit()` + `sync()`, step function), the
 * light-probe uniform set and the final `buffer_get_data`.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - Progress fractions and messages copy Godot's `p_step_function` calls:
 *    0.7 "Baking light probes" before the loop, then 0.7 + i/n·0.1
 *    "Integrating light probes N%" after each chunk — where, as upstream,
 *    both are computed from the chunk index `i` (0-based): the first chunk
 *    reports 0 % and the last one never reaches 100 %.
 *  - ADR-0009: one submit per chunk + `await device.queue.onSubmittedWorkDone()`.
 *    The kernel adds each chunk's sum to what the previous chunks left in
 *    the buffer, so the ordering is load-bearing.
 *  - `push_constant.probe_count = probe_positions.size()`; the push
 *    constant's other fields (atlas_slice, region_ofs) are leftovers of the
 *    lightmap passes upstream and unread here — they are written as zero.
 *  - The probe buffer is zero-initialized (WebGPU does it on creation, which
 *    is what Godot relies on with `storage_buffer_create`), read back, and
 *    freed right after — as soon as its last consumer has run.
 *
 * The stage rejects on the first GPU validation error (driver/error-scope.ts)
 * and on cancellation; the orchestrator frees the bake's resources.
 */

import { lmLightProbes } from '@lightmapper/shaders';
import { divisionRoundUp } from '../../math/bits.js';
import { BUFFER_USAGE, SHADER_STAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { readbackBuffer } from '../readback.js';
import { STRUCT_SIZES, writeParams, type GpuParams } from '../../layout/structs.js';
import { rayChunks, type EnvironmentTexture } from './indirect-light.js';

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/** Godot `BakeQuality` → `*_quality_probe_ray_count` (register_types.cpp defaults, docs/DESIGN.md §2). */
export const QUALITY_PROBE_RAY_COUNT = {
  low: 64,
  medium: 256,
  high: 512,
  ultra: 2048,
} as const;

/** Godot `rendering/lightmapping/bake_performance/max_rays_per_probe_pass` default. */
export const DEFAULT_RAYS_PER_PROBE_PASS = 64;

/** The kernel's `local_size_x` (lm_light_probes.wgsl): one invocation per probe. */
export const LIGHT_PROBE_WORKGROUP_SIZE = 64;

/** SH coefficients per probe (L0 + 3 × L1 + 5 × L2). */
export const SH_COEFFICIENTS = 9;

/** Bytes of one probe's result in the GPU buffer: 9 × vec4<f32>. */
export const PROBE_BUFFER_STRIDE = SH_COEFFICIENTS * 16;

/**
 * The full dispatch schedule of the probe pass — one dispatch per ray
 * chunk, in order:
 * `push_constant.ray_from = i * max_rays; ray_to = MIN((i + 1) * max_rays, ray_count)`.
 */
export function planLightProbeDispatches(
  probeCount: number,
  probeRayCount: number,
  denoiserRange: number,
  raysPerPass: number = DEFAULT_RAYS_PER_PROBE_PASS,
): GpuParams[] {
  return rayChunks(probeRayCount, raysPerPass).map(({ rayFrom, rayTo }) => ({
    atlasSlice: 0,
    rayCount: probeRayCount,
    rayFrom,
    rayTo,
    regionOfs: [0, 0],
    probeCount,
    denoiserRange,
  }));
}

/**
 * Godot's step after chunk `i` (0-based) of `rayIterations`:
 * `percent = i * 100 / ray_iterations` (integer division) and
 * `p = float(i) / ray_iterations * 0.1` on top of the 0.7 base fraction.
 */
export function lightProbesProgress(i: number, rayIterations: number): { fraction: number; message: string } {
  return {
    fraction: 0.7 + (i / rayIterations) * 0.1,
    message: `Integrating light probes ${Math.trunc((i * 100) / rayIterations)}%`,
  };
}

/** A bake's light probes: positions and SH coefficients, in probe order. */
export interface BakedLightProbes {
  /** xyz per probe (the first three components of each GPU `vec4` position). */
  positions: Float32Array;
  /**
   * 9 SH coefficients × rgb per probe (27 floats each), in Godot's order:
   * L0, L1n1 (y), L1n0 (z), L1p1 (x), L2n2, L2n1, L20, L2p1, L2p2.
   * Already scaled by the kernel's `4 / ray_count`.
   */
  sh9: Float32Array;
}

/**
 * Decode the probe buffer (Godot: `memcpy(probe_values.ptrw(), probe_data.ptr(), …)`
 * into `Vector<Color>`): 9 × rgba per probe → 9 × rgb. The alpha channel is
 * never written by the kernel and is dropped. (Exported for unit tests.)
 */
export function decodeProbeSh(raw: ArrayBuffer | ArrayLike<number>, probeCount: number): Float32Array {
  const view = raw instanceof ArrayBuffer ? new Float32Array(raw) : Float32Array.from(raw);
  const expected = probeCount * PROBE_BUFFER_STRIDE / 4;
  if (view.length < expected) {
    throw new RangeError(`decodeProbeSh: ${view.length} floats for ${probeCount} probes — expected ${expected}`);
  }
  const out = new Float32Array(probeCount * SH_COEFFICIENTS * 3);
  for (let probe = 0; probe < probeCount; probe++) {
    for (let c = 0; c < SH_COEFFICIENTS; c++) {
      const src = probe * 36 + c * 4;
      const dst = probe * 27 + c * 3;
      out[dst] = view[src]!;
      out[dst + 1] = view[src + 1]!;
      out[dst + 2] = view[src + 2]!;
    }
  }
  return out;
}

/** Probe positions (xyzw per probe) → the `positions` of a `BakedLightProbes`. */
export function probePositionsXyz(positionsXyzw: Float32Array): Float32Array {
  const count = positionsXyzw.length / 4;
  const out = new Float32Array(count * 3);
  for (let probe = 0; probe < count; probe++) {
    out[probe * 3] = positionsXyzw[probe * 4]!;
    out[probe * 3 + 1] = positionsXyzw[probe * 4 + 1]!;
    out[probe * 3 + 2] = positionsXyzw[probe * 4 + 2]!;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface LightProbesStageOptions {
  /** Packed vec4 probe positions (xyzw per probe) — `scene.resolveProbes().positions`. */
  probePositions: Float32Array;
  /** `push_constant.ray_count` of the probe pass (the probe preset, clamped like Godot). */
  probeRayCount: number;
  /** Godot `max_rays_per_probe_pass`. */
  raysPerPass: number;
  /** `push_constant.denoiser_range`, carried along unchanged. */
  denoiserRange: number;
  /** `light_source_tex` — read at every bounce (`USE_LIGHT_TEXTURE_FOR_BOUNCES`). */
  lightSource: GPUTexture;
  /** The panorama sampled when a path misses the scene. */
  environment: EnvironmentTexture;
  /** Godot `p_texture_for_bounces` → `USE_LIGHT_TEXTURE_FOR_BOUNCES`. */
  textureForBounces: boolean;
  /**
   * Called after every submitted chunk with (i, rayIterations) — progress
   * and cancellation (Godot's step function). Throwing aborts the stage at
   * that chunk boundary.
   */
  onDispatch: (i: number, rayIterations: number) => void;
}

/**
 * Run the light-probe pass and read the SH coefficients back. Resolves to
 * `null` when the scene has no probes (upstream skips the block).
 * Rejects with `GpuValidationError` on the first GPU validation error, with
 * whatever `onDispatch` threw on cancellation.
 */
export function runLightProbesStage(gpu: GpuBake, options: LightProbesStageOptions): Promise<BakedLightProbes | null> {
  return withGpuValidation(gpu.device, 'Light-probes stage', () => lightProbesStageBody(gpu, options));
}

async function lightProbesStageBody(gpu: GpuBake, options: LightProbesStageOptions): Promise<BakedLightProbes | null> {
  const { device, registry } = gpu;

  const probeCount = options.probePositions.length / 4;
  if (probeCount === 0) {
    return null;
  }

  /* --- probe buffer + LIGHT-PROBE uniform set (set 1) + pipeline -------- */

  // "sizeof(float) * 4 * 9 * probe_positions.size()"
  const byteSize = probeCount * PROBE_BUFFER_STRIDE;
  const probeBuffer = registry.buffer({
    label: 'lightmapper-light-probes',
    size: byteSize,
    usage: BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_SRC,
  });

  const compute = SHADER_STAGE.COMPUTE;
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_light_probes-io',
    entries: [
      { binding: 0, visibility: compute, buffer: { type: 'storage' } }, // light_probes (read_write)
      { binding: 1, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_light
      // rgba32float panoramas only exist where they are filterable (ADR-0006).
      { binding: 2, visibility: compute, texture: { sampleType: 'float' } }, // environment
    ],
  });
  const bindGroup1 = device.createBindGroup({
    label: 'lm_light_probes-io',
    layout: group1Layout,
    entries: [
      { binding: 0, resource: { buffer: probeBuffer } },
      { binding: 1, resource: options.lightSource.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: options.environment.texture.createView() },
    ],
  });
  const pipeline = device.createComputePipeline({
    label: 'lm_light_probes',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({ label: 'lm_light_probes', code: lmLightProbes }),
      entryPoint: 'main',
      constants: {
        cluster_aabb_offset_u32: gpu.clusterAabbOffsetU32,
        USE_LIGHT_TEXTURE_FOR_BOUNCES: options.textureForBounces ? 1 : 0,
      },
    },
  });

  /* --- LIGHTPROBES: one submit per ray chunk --------------------------- */

  const dispatches = planLightProbeDispatches(probeCount, options.probeRayCount, options.denoiserRange, options.raysPerPass);
  const rayIterations = dispatches.length;
  const groups = divisionRoundUp(probeCount, LIGHT_PROBE_WORKGROUP_SIZE);

  for (let i = 0; i < rayIterations; i++) {
    const params = dispatches[i]!;
    const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
    writeParams(new DataView(pBytes), 0, params);

    const encoder = device.createCommandEncoder({ label: `lm_light_probes-r${params.rayFrom}` });
    const pass = encoder.beginComputePass({ label: 'lm_light_probes' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, gpu.baseBindGroup);
    pass.setBindGroup(1, bindGroup1);
    pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
    pass.dispatchWorkgroups(groups, 1);
    pass.end();

    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone(); // rd->sync()
    gpu.ring.markSynced();

    options.onDispatch(i, rayIterations);
  }

  /* --- readback (`buffer_get_data(light_probe_buffer)`) ---------------- */

  const raw = await readbackBuffer(device, probeBuffer, byteSize, 'lightmapper-light-probes');
  registry.destroyBuffer(probeBuffer);

  return {
    positions: probePositionsXyz(options.probePositions),
    sh9: decodeProbeSh(raw, probeCount),
  };
}
