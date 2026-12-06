/**
 * Port of `LightmapperRD::_pack_l1` — the single compute list of the
 * `pack_coeffs` kernel (lm_pack_l1.wgsl), run when SH lightmaps are baked:
 * the four accumulated layers of each slice (L0 + L1) become the packed
 * texture the renderer samples.
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — `_pack_l1` (the
 * `dilate_or_denoise_common_uniforms` set, `region_ofs = 0`, one dispatch
 * per slice in one compute list) and its call site after the probe pass
 * (`SWAP(light_accum_tex, light_accum_tex2)`).
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - No step function calls: this is one short submit.
 *  - `push_constant.region_ofs = 0` and the atlas-wide group size are set
 *    here, as in `_pack_l1`. The push constant's other fields are leftovers
 *    of the lightmap passes upstream and unread by this kernel — they are
 *    written as zero.
 *  - Every dispatch reads and writes only its own slice's four layers, so
 *    one compute list without barriers is safe (upstream: "no barrier, let
 *    them run all together").
 *
 * Rejects with `GpuValidationError` on the first GPU validation error.
 */

import { lmPackL1 } from '@lightmapper/shaders';
import { divisionRoundUp } from '../../math/bits.js';
import { SHADER_STAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { STRUCT_SIZES, writeParams, type GpuParams } from '../../layout/structs.js';

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/** One dispatch per slice over the whole atlas, `region_ofs = 0`. */
export function planPackL1Dispatches(atlasSlices: number, denoiserRange: number): GpuParams[] {
  const dispatches: GpuParams[] = [];
  for (let slice = 0; slice < atlasSlices; slice++) {
    dispatches.push({
      atlasSlice: slice,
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

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface PackL1StageOptions {
  /** The accumulated SH lightmaps (4 layers per slice) — the live accumulator after the secondary pass. */
  source: GPUTexture;
  /** The packed result (a different texture: the stale one of the ping-pong pair). */
  dest: GPUTexture;
  /** `push_constant.denoiser_range`, carried along (unread by this kernel). */
  denoiserRange: number;
}

/** Pack the SH lightmaps from `source` into `dest`. */
export function runPackL1Stage(gpu: GpuBake, options: PackL1StageOptions): Promise<void> {
  return withGpuValidation(gpu.device, 'Pack-L1 stage', () => packL1StageBody(gpu, options));
}

async function packL1StageBody(gpu: GpuBake, options: PackL1StageOptions): Promise<void> {
  const { device } = gpu;
  const [width, height] = gpu.atlasSize;

  const compute = SHADER_STAGE.COMPUTE;
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_pack_l1-io',
    entries: [
      { binding: 0, visibility: compute, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } }, // dest_light
      { binding: 1, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_light
    ],
  });
  const bindGroup1 = device.createBindGroup({
    label: 'lm_pack_l1-io',
    layout: group1Layout,
    entries: [
      { binding: 0, resource: options.dest.createView({ dimension: '2d-array' }) },
      { binding: 1, resource: options.source.createView({ dimension: '2d-array' }) },
    ],
  });
  const pipeline = device.createComputePipeline({
    label: 'lm_pack_l1',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({ label: 'lm_pack_l1', code: lmPackL1 }),
      entryPoint: 'main',
      // No override constants. `cluster_aabb_offset_u32` is declared by the
      // shared include, but this kernel never traces a ray, so nothing
      // reachable from `main` uses it — and WebGPU drops an override that
      // nothing uses from the module's interface. Naming it here is a
      // validation error ("Pipeline overridable constant … not found") that
      // silently invalidates the pipeline. (The first SH bake on a real
      // device found this; the recording fake now applies the same rule.)
    },
  });

  // "Vector3i group_size(division_round_up(atlas_size.x, 8), division_round_up(atlas_size.y, 8), 1); //restore group size"
  const groupsX = divisionRoundUp(width, 8);
  const groupsY = divisionRoundUp(height, 8);

  const encoder = device.createCommandEncoder({ label: 'lm_pack_l1' });
  const pass = encoder.beginComputePass({ label: 'lm_pack_l1' });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, gpu.baseBindGroup);
  pass.setBindGroup(1, bindGroup1);
  // One Params write per slice, all consumed by the single submit below —
  // within the ring's budget of 2 × slices slots (createGpuBake).
  for (const params of planPackL1Dispatches(gpu.atlasSlices, options.denoiserRange)) {
    const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
    writeParams(new DataView(pBytes), 0, params);
    pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
    pass.dispatchWorkgroups(groupsX, groupsY);
    //no barrier, let them run all together
  }
  pass.end();

  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone(); // rd->sync()
  gpu.ring.markSynced();
}
