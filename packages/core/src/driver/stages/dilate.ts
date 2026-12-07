/**
 * Port of `LightmapperRD::_dilate` — the single compute list of the
 * `dilate` kernel (lm_dilate.wgsl for the lightmaps,
 * lm_dilate_shadowmask.wgsl for the shadowmasks): one dispatch per atlas
 * layer over the whole atlas, no barriers between them.
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — `_dilate` (the
 * `dilate_or_denoise_common_uniforms` set, `push_constant.region_ofs = 0`,
 * `group_size = division_round_up(atlas_size, 8)` "restore group size", one
 * dispatch per layer "no barrier, let them run all together") and its two
 * call sites in `bake()` (the lightmaps with
 * `atlas_slices * (p_bake_sh ? 4 : 1)` layers, then the shadowmasks with
 * `atlas_slices`).
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - No step function calls: this is one short submit.
 *  - `push_constant.region_ofs = 0` and the atlas-wide group size are set
 *    here, as in `_dilate`. The push constant's other fields are leftovers
 *    of the lightmap passes upstream and unread by this kernel — they are
 *    written as zero.
 *  - Every dispatch reads and writes only its own layer, so one compute list
 *    without barriers is safe. WebGPU's pass ordering barriers the dispatches
 *    anyway; the result is the same.
 *  - PORT: the layers go into ONE submit as upstream, unless the Params ring
 *    cannot hold that many writes (it is sized for one submit; ADR-0003) —
 *    then they are batched by ring capacity with an await in between. Each
 *    dispatch is independent, so batching cannot change the result; with the
 *    ring `createGpuBake` provides it never happens below 65 SH slices.
 *  - PORT (formats): the shadowmask run binds an rgba8unorm `dest_light`
 *    where upstream declares rgba16f over an rgba8 image (see the kernel).
 *
 * Rejects with `GpuValidationError` on the first GPU validation error.
 */

import { lmDilate, lmDilateShadowmask } from '@lightmapper/shaders';
import { divisionRoundUp } from '../../math/bits.js';
import { SHADER_STAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { STRUCT_SIZES, writeParams, type GpuParams } from '../../layout/structs.js';

/** Which atlas the pass dilates — the storage format of `dest_light`. */
export type DilateVariant = 'lightmap' | 'shadowmask';

/**
 * One dispatch per layer over the whole atlas (`region_ofs = 0`): the
 * `atlas_slice` push constant goes 0 … layers−1 — with SH lightmaps the
 * layers are `slice * 4 + k`.
 */
export function planDilateDispatches(layers: number, denoiserRange: number): GpuParams[] {
  const dispatches: GpuParams[] = [];
  for (let layer = 0; layer < layers; layer++) {
    dispatches.push({
      atlasSlice: layer,
      rayCount: 0,
      rayFrom: 0,
      rayTo: 0,
      regionOfs: [0, 0],
      probeCount: 0,
      denoiserRange,
    });
  }
  return dispatches;
}

export interface DilateStageOptions {
  /** The atlas before this pass — `light_accum_tex2` / `shadowmask_tex2` (after the SWAP). */
  source: GPUTexture;
  /** The atlas after this pass — `light_accum_tex` / `shadowmask_tex`. Must differ from `source`. */
  dest: GPUTexture;
  /** Dispatch count: `atlas_slices * (p_bake_sh ? 4 : 1)` for the lightmaps, `atlas_slices` for the shadowmasks. */
  layers: number;
  /** `push_constant.denoiser_range`, carried along (unread by this kernel). */
  denoiserRange: number;
  /** The lightmaps (rgba16float) or the shadowmasks (rgba8unorm). */
  variant: DilateVariant;
}

export interface DilateStageOutput {
  /** Dispatches run — one per layer. */
  dispatches: number;
  /** Submits it took (one, unless the Params ring had to be recycled). */
  submits: number;
}

/**
 * Dilate `source` into `dest`, one dispatch per layer. Rejects with
 * `GpuValidationError` on the first GPU validation error.
 */
export function runDilateStage(gpu: GpuBake, options: DilateStageOptions): Promise<DilateStageOutput> {
  return withGpuValidation(gpu.device, 'Dilate stage', () => dilateStageBody(gpu, options));
}

async function dilateStageBody(gpu: GpuBake, options: DilateStageOptions): Promise<DilateStageOutput> {
  const { device } = gpu;
  const [width, height] = gpu.atlasSize;

  /* --- dilate uniform set (set 1) + pipeline --------------------------- */

  const compute = SHADER_STAGE.COMPUTE;
  const destFormat = options.variant === 'shadowmask' ? 'rgba8unorm' : 'rgba16float';
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_dilate-io',
    entries: [
      { binding: 0, visibility: compute, storageTexture: { access: 'write-only', format: destFormat, viewDimension: '2d-array' } }, // dest_light
      { binding: 1, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_light
    ],
  });
  const asArray = (texture: GPUTexture) => texture.createView({ dimension: '2d-array' });
  const bindGroup1 = device.createBindGroup({
    label: 'lm_dilate-io',
    layout: group1Layout,
    entries: [
      { binding: 0, resource: asArray(options.dest) },
      { binding: 1, resource: asArray(options.source) },
    ],
  });
  const moduleLabel = options.variant === 'shadowmask' ? 'lm_dilate_shadowmask' : 'lm_dilate';
  const pipeline = device.createComputePipeline({
    label: moduleLabel,
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({ label: moduleLabel, code: options.variant === 'shadowmask' ? lmDilateShadowmask : lmDilate }),
      entryPoint: 'main',
      // No override constant (playbook §5.21): this kernel never traces.
    },
  });

  // "Vector3i group_size(division_round_up(atlas_size.x, 8), division_round_up(atlas_size.y, 8), 1); //restore group size"
  const groupsX = divisionRoundUp(width, 8);
  const groupsY = divisionRoundUp(height, 8);

  /* --- one compute list, a dispatch per layer -------------------------- */

  const dispatches = planDilateDispatches(options.layers, options.denoiserRange);
  let submits = 0;
  for (let start = 0; start < dispatches.length; start += gpu.ring.capacity) {
    const encoder = device.createCommandEncoder({ label: 'lm_dilate' });
    const pass = encoder.beginComputePass({ label: 'lm_dilate' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, gpu.baseBindGroup);
    pass.setBindGroup(1, bindGroup1);
    // One Params write per layer, all consumed by the submit below —
    // at most the ring holds (ADR-0003).
    for (const params of dispatches.slice(start, start + gpu.ring.capacity)) {
      const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
      writeParams(new DataView(pBytes), 0, params);
      pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
      pass.dispatchWorkgroups(groupsX, groupsY);
      //no barrier, let them run all together
    }
    pass.end();

    device.queue.submit([encoder.finish()]);
    submits++;
    await device.queue.onSubmittedWorkDone(); // rd->sync()
    gpu.ring.markSynced();
  }

  return { dispatches: dispatches.length, submits };
}
