/**
 * Port of the SECONDARY (indirect) LIGHT PASS of `LightmapperRD::bake` —
 * the ray-chunked dispatch loop of the `secondary` kernel
 * (lm_secondary.wgsl) — and of the environment-panorama texture both
 * indirect passes sample when a path misses the scene.
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — the "env" texture block,
 * `max_rays_per_pass`, `ray_iterations`, the loop (per slice / region / ray
 * chunk: push constant, compute list, `submit()` + `sync()`, step function)
 * and the SECONDARY uniform set.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - Progress fractions and messages copy Godot's `p_step_function` calls:
 *    0.6 "Integrate indirect lighting" before the loop, then 0.6 +
 *    count/total·0.1 "Integrate indirect lighting N%" after every dispatched
 *    chunk. Returning `false` from `onDispatch` aborts at the next chunk
 *    boundary (BAKE_ERROR_USER_ABORTED).
 *  - ADR-0009: Godot submits and syncs per chunk to keep each GPU burst
 *    short. Here every chunk is its own submit followed by
 *    `await device.queue.onSubmittedWorkDone()` — and that await is also
 *    what makes the accumulation safe: a chunk reads what the previous
 *    chunk wrote.
 *  - PORT (ping-pong accumulation): upstream's accum_light is a read_write
 *    rgba16f image (imageLoad + imageStore in one dispatch). Core WebGPU
 *    guarantees read-write storage textures for r32uint / r32sint / r32float
 *    only — Dawn rejects rgba16float ReadWrite — so the kernel reads one
 *    texture and writes the other of a pair: light_accum_tex (holding the
 *    direct lightmap) and light_dest_tex (upstream's binding 0, commented
 *    "Unused"). Per slice, the running sum starts in light_accum_tex and
 *    each chunk reads the texture that holds it and writes the other. The
 *    f16 texel arithmetic is the same as the read-modify-write — only which
 *    texture holds the running sum differs.
 *
 *    The parity is PER SLICE, and it has to be: a chunk rewrites only its
 *    own slice's texels. Counting chunks across slices (the first version
 *    of this loop did) makes the second slice's first chunk read a texture
 *    that is still empty where it looks — its sum is lost, alpha 0 — and
 *    the readback then comes from the texture where the first slice's
 *    light was never written. Upstream's single read-modify-write texture
 *    has no such coupling; `secondaryChunkParity` and the two-slice test
 *    in test/m4-driver.test.ts pin it.
 *  - ADR-0006: the panorama is rgba16float — rgba32float (Godot's format)
 *    only where the device has `float32-filterable`. Without a panorama,
 *    Godot binds an 8×8 black image; here an 8×8 texture straight from
 *    WebGPU's zero initialization (alpha differs, and is never read).
 *
 * The stage rejects on the first GPU validation error (driver/error-scope.ts)
 * and on cancellation; the orchestrator frees the bake's resources.
 */

import { lmSecondary } from '@lightmapper/shaders';
import type { EnvironmentPanorama } from '../../scene/types.js';
import { f32ToF16 } from '../../math/float16.js';
import { divisionRoundUp } from '../../math/bits.js';
import { SHADER_STAGE, TEXTURE_USAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { align256 } from '../readback.js';
import { STRUCT_SIZES, writeParams, type GpuParams } from '../../layout/structs.js';
import type { AtlasRegion } from './direct-light.js';
import type { GBufferTextures } from './gbuffer.js';

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/** Godot `rendering/lightmapping/bake_performance/max_rays_per_pass` default. */
export const DEFAULT_RAYS_PER_PASS = 4;

/** One ray chunk of a dispatch: the push constant's `ray_from` / `ray_to`. */
export interface RayChunk {
  rayFrom: number;
  rayTo: number;
}

/**
 * `ray_iterations = division_round_up(ray_count, max_rays)`; chunk k covers
 * `[k · max_rays, min((k + 1) · max_rays, ray_count))`. The chunking of
 * both indirect passes (secondary here, probes with `max_rays_per_probe_pass`).
 */
export function rayChunks(rayCount: number, raysPerPass: number = DEFAULT_RAYS_PER_PASS): RayChunk[] {
  if (!Number.isInteger(rayCount) || rayCount < 0) {
    throw new RangeError(`rayChunks: rayCount ${rayCount} is not a non-negative integer`);
  }
  if (!Number.isInteger(raysPerPass) || raysPerPass < 1) {
    throw new RangeError(`rayChunks: raysPerPass ${raysPerPass} is not a positive integer`);
  }
  const iterations = divisionRoundUp(rayCount, raysPerPass);
  const chunks: RayChunk[] = [];
  for (let k = 0; k < iterations; k++) {
    chunks.push({ rayFrom: k * raysPerPass, rayTo: Math.min((k + 1) * raysPerPass, rayCount) });
  }
  return chunks;
}

/** One compute dispatch of the secondary pass: a slice/region/ray-chunk triple and its push constant. */
export interface IndirectLightDispatch {
  atlasSlice: number;
  region: AtlasRegion;
  params: GpuParams;
}

/**
 * The full dispatch schedule of the secondary pass in Godot's loop order —
 * slices outer, regions (x outer, y inner), ray chunks innermost:
 * `push_constant.ray_from = k * max_rays; ray_to = MIN((k + 1) * max_rays, ray_count)`.
 * `probe_count` stays at the zero-initialized push constant's value.
 */
export function planIndirectLightDispatches(
  atlasSlices: number,
  regions: readonly AtlasRegion[],
  rayCount: number,
  denoiserRange: number,
  raysPerPass: number = DEFAULT_RAYS_PER_PASS,
): IndirectLightDispatch[] {
  const chunks = rayChunks(rayCount, raysPerPass);
  const dispatches: IndirectLightDispatch[] = [];
  for (let slice = 0; slice < atlasSlices; slice++) {
    for (const region of regions) {
      for (const { rayFrom, rayTo } of chunks) {
        dispatches.push({
          atlasSlice: slice,
          region,
          params: {
            atlasSlice: slice,
            rayCount,
            rayFrom,
            rayTo,
            regionOfs: [region.x, region.y],
            probeCount: 0,
            denoiserRange,
          },
        });
      }
    }
  }
  return dispatches;
}

/**
 * Per slice, whether the secondary pass leaves the running sum in the
 * ping-pong DESTINATION (light_dest_tex) rather than where it started
 * (light_accum_tex): odd chunk count → `true`. A slice's chunk count is
 * its entries in the dispatch plan (Godot: x_regions · y_regions ·
 * ray_iterations, the same for every slice).
 */
export function secondaryChunkParity(dispatches: readonly IndirectLightDispatch[], atlasSlices: number): boolean[] {
  const counts = new Array<number>(atlasSlices).fill(0);
  for (const dispatch of dispatches) {
    counts[dispatch.atlasSlice]!++;
  }
  return counts.map((count) => count % 2 === 1);
}

/**
 * Gather slices whose running sum ended in the destination back into the
 * accumulator, so that ONE texture holds the lightmap of every slice — the
 * invariant upstream has after its pass (and after every SWAP): later
 * stages read light_accum_tex and ping-pong against light_accum_tex2.
 * Only needed when the slices disagree, which Godot's uniform loop never
 * produces; kept for plans that do.
 */
export async function gatherLiveSlices(
  device: GPUDevice,
  accumPair: readonly [GPUTexture, GPUTexture],
  endsInDest: readonly boolean[],
  size: { width: number; height: number },
): Promise<void> {
  const [accum, dest] = accumPair;
  const encoder = device.createCommandEncoder({ label: 'lm_secondary-gather' });
  for (let slice = 0; slice < endsInDest.length; slice++) {
    if (!endsInDest[slice]) continue;
    encoder.copyTextureToTexture(
      { texture: dest, origin: { x: 0, y: 0, z: slice } },
      { texture: accum, origin: { x: 0, y: 0, z: slice } },
      { width: size.width, height: size.height, depthOrArrayLayers: 1 },
    );
  }
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
}

/**
 * Godot's step after each submitted chunk:
 * `percent = count * 100 / total` (integer division) and
 * `p = float(count) / total * 0.1` on top of the 0.6 base fraction.
 */
export function indirectLightProgress(count: number, total: number): { fraction: number; message: string } {
  return {
    fraction: 0.6 + (count / total) * 0.1,
    message: `Integrate indirect lighting ${Math.trunc((count * 100) / total)}%`,
  };
}

/* ------------------------------------------------------------------ */
/* Environment panorama (Godot's "env" texture block)                  */
/* ------------------------------------------------------------------ */

export type EnvironmentTextureFormat = 'rgba16float' | 'rgba32float';

/** The equirect panorama as uploaded: `texture_2d<f32>`, sampled by `trace_environment_color`. */
export interface EnvironmentTexture {
  texture: GPUTexture;
  format: EnvironmentTextureFormat;
  width: number;
  height: number;
}

/** Godot's fallback panorama: `initialize_data(8, 8, false, FORMAT_RGBAF)`, filled black. */
export const ENVIRONMENT_FALLBACK_SIZE: readonly [number, number] = [8, 8];

/**
 * ADR-0006: Godot uploads the panorama as rgba32f and filters it; WebGPU
 * core cannot filter rgba32float, so that format is kept only on a device
 * that enabled `float32-filterable`. Everything else gets rgba16float —
 * the precision of the lightmap accumulator anyway.
 */
export function environmentTextureFormat(device: Pick<GPUDevice, 'features'>): EnvironmentTextureFormat {
  return device.features.has('float32-filterable') ? 'rgba32float' : 'rgba16float';
}

/** The float-data form of `Environment.panorama` (linear rgb or rgba per pixel). */
export interface FloatPanorama {
  width: number;
  height: number;
  data: Float32Array;
}

/** A packed image whose rows are padded to WebGPU's 256 B copy alignment. */
export interface PackedRows<T extends Uint16Array<ArrayBuffer> | Float32Array<ArrayBuffer>> {
  data: T;
  bytesPerRow: number;
}

function panoramaComponentsPerPixel(panorama: FloatPanorama): 3 | 4 {
  if (!Number.isInteger(panorama.width) || !Number.isInteger(panorama.height) || panorama.width < 1 || panorama.height < 1) {
    throw new TypeError(`environment panorama: ${panorama.width}×${panorama.height} is not a positive integer size`);
  }
  const texels = panorama.width * panorama.height;
  if (panorama.data.length === texels * 4) return 4;
  if (panorama.data.length === texels * 3) return 3;
  throw new TypeError(
    `environment panorama: ${panorama.data.length} floats for ${texels} texels — expected rgb (3) or rgba (4) per pixel`,
  );
}

function forEachPanoramaTexel(panorama: FloatPanorama, fn: (index: number, r: number, g: number, b: number, a: number) => void): void {
  const components = panoramaComponentsPerPixel(panorama);
  const texels = panorama.width * panorama.height;
  const data = panorama.data;
  for (let i = 0; i < texels; i++) {
    const o = i * components;
    fn(i, data[o]!, data[o + 1]!, data[o + 2]!, components === 4 ? data[o + 3]! : 1);
  }
}

/**
 * Pack a float panorama into rgba16float texels (rgbah words), rows padded
 * to 256 B — what `queue.writeTexture` uploads. (Exported for unit tests.)
 */
export function packEnvironmentRgba16F(panorama: FloatPanorama): PackedRows<Uint16Array<ArrayBuffer>> {
  const wordsPerRow = align256(panorama.width * 8) / 2;
  const out = new Uint16Array(wordsPerRow * panorama.height);
  forEachPanoramaTexel(panorama, (i, r, g, b, a) => {
    const o = Math.floor(i / panorama.width) * wordsPerRow + (i % panorama.width) * 4;
    out[o] = f32ToF16(r);
    out[o + 1] = f32ToF16(g);
    out[o + 2] = f32ToF16(b);
    out[o + 3] = f32ToF16(a);
  });
  return { data: out, bytesPerRow: wordsPerRow * 2 };
}

/** The rgba32float form of the same upload (float32-filterable devices). */
export function packEnvironmentRgba32F(panorama: FloatPanorama): PackedRows<Float32Array<ArrayBuffer>> {
  const wordsPerRow = align256(panorama.width * 16) / 4;
  const out = new Float32Array(wordsPerRow * panorama.height);
  forEachPanoramaTexel(panorama, (i, r, g, b, a) => {
    const o = Math.floor(i / panorama.width) * wordsPerRow + (i % panorama.width) * 4;
    out[o] = r;
    out[o + 1] = g;
    out[o + 2] = b;
    out[o + 3] = a;
  });
  return { data: out, bytesPerRow: wordsPerRow * 4 };
}

function isFloatPanorama(panorama: EnvironmentPanorama): panorama is FloatPanorama {
  return typeof panorama === 'object' && panorama !== null && 'data' in panorama;
}

/**
 * Create and upload the panorama texture of a bake (Godot's `tfp` block:
 * "SAMPLING_BIT | CAN_UPDATE_BIT").
 *
 *  - `undefined` → the 8×8 black fallback, straight from zero initialization.
 *  - float data → converted to the upload format (ADR-0006), rows 256 B aligned.
 *  - `ImageBitmap` → `copyExternalImageToTexture`: the browser decodes it and
 *    converts from its sRGB color space to the linear float target.
 *
 * The texture is tracked by the bake's registry (freed by the orchestrator).
 */
export function createEnvironmentTexture(gpu: GpuBake, panorama: EnvironmentPanorama | undefined): EnvironmentTexture {
  const { device, registry } = gpu;
  const format = environmentTextureFormat(device);
  // "SAMPLING_BIT | CAN_UPDATE_BIT"
  const usage = TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST;

  if (panorama === undefined) {
    const [width, height] = ENVIRONMENT_FALLBACK_SIZE;
    const texture = registry.texture({
      label: 'lightmapper-environment',
      size: { width, height, depthOrArrayLayers: 1 },
      format,
      usage,
    });
    return { texture, format, width, height };
  }

  if (isFloatPanorama(panorama)) {
    const packed = format === 'rgba32float' ? packEnvironmentRgba32F(panorama) : packEnvironmentRgba16F(panorama);
    const { width, height } = panorama;
    const texture = registry.texture({
      label: 'lightmapper-environment',
      size: { width, height, depthOrArrayLayers: 1 },
      format,
      usage,
    });
    device.queue.writeTexture(
      { texture },
      packed.data,
      { bytesPerRow: packed.bytesPerRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    return { texture, format, width, height };
  }

  const { width, height } = panorama;
  const texture = registry.texture({
    label: 'lightmapper-environment',
    size: { width, height, depthOrArrayLayers: 1 },
    format,
    // copyExternalImageToTexture writes as a render attachment would.
    usage: usage | TEXTURE_USAGE.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: panorama }, { texture }, { width, height, depthOrArrayLayers: 1 });
  return { texture, format, width, height };
}

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface IndirectLightStageOptions {
  /** `push_constant.ray_count` — the same (clamped) preset the primary pass ran with. */
  rayCount: number;
  /** `push_constant.denoiser_range`, carried along unchanged. */
  denoiserRange: number;
  /** Region tiling (`planRegions`) — the same regions as the primary pass. */
  regions: readonly AtlasRegion[];
  /** Godot `max_rays_per_pass`. */
  raysPerPass: number;
  /** The post-unocclusion G-buffer this pass samples (position, normal). */
  gbuffer: Pick<GBufferTextures, 'position' | 'normal'>;
  /** `light_source_tex` — read at every bounce (`USE_LIGHT_TEXTURE_FOR_BOUNCES`). */
  lightSource: GPUTexture;
  /**
   * The ping-pong pair `[light_accum_tex, light_dest_tex]`: the first holds
   * the primary pass's lightmap, the second is zero-initialized. Chunk 1
   * reads the first and writes the second; see the header.
   */
  accumPair: readonly [GPUTexture, GPUTexture];
  /** The panorama sampled when a path misses the scene. */
  environment: EnvironmentTexture;
  /** Godot `p_texture_for_bounces` → `USE_LIGHT_TEXTURE_FOR_BOUNCES`. */
  textureForBounces: boolean;
  /** Must match the primary pass: `USE_SH_LIGHTMAPS` (the pair then has 4 layers per slice). */
  shLightmaps: boolean;
  /**
   * Called after every submitted chunk with (count, total) — progress and
   * cancellation (Godot's step function). Throwing aborts the stage at that
   * chunk boundary.
   */
  onDispatch: (count: number, total: number) => void;
}

export interface IndirectLightStageOutputs {
  /** `light_accum_tex` after the pass: the texture the LAST chunk wrote (direct + indirect light). */
  accum: GPUTexture;
  /**
   * The other texture of the pair — one chunk behind. Upstream keeps it as
   * `light_accum_tex2` for the denoise / dilate / pack ping-pong.
   */
  stale: GPUTexture;
  /** How many chunks were dispatched (slices × regions × ray_iterations). */
  dispatches: number;
}

/**
 * Run the secondary pass. Rejects with `GpuValidationError` on the first GPU
 * validation error, with whatever `onDispatch` threw on cancellation.
 */
export function runIndirectLightStage(gpu: GpuBake, options: IndirectLightStageOptions): Promise<IndirectLightStageOutputs> {
  return withGpuValidation(gpu.device, 'Indirect-light stage', () => indirectLightStageBody(gpu, options));
}

async function indirectLightStageBody(gpu: GpuBake, options: IndirectLightStageOptions): Promise<IndirectLightStageOutputs> {
  const { device } = gpu;
  const [width, height] = gpu.atlasSize;
  const slices = gpu.atlasSlices;

  /* --- SECONDARY uniform set (set 1) + pipeline ------------------------ */

  const compute = SHADER_STAGE.COMPUTE;
  const group1Layout = device.createBindGroupLayout({
    label: 'lm_secondary-io',
    entries: [
      { binding: 0, visibility: compute, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' } }, // dest_light
      { binding: 1, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_light
      // rgba32float is only sampleable (never filterable) in core WebGPU.
      { binding: 2, visibility: compute, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } }, // source_position
      { binding: 3, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // source_normal
      // PORT: the ping-pong SOURCE (upstream: a read_write rgba16f image).
      { binding: 4, visibility: compute, texture: { sampleType: 'float', viewDimension: '2d-array' } }, // accum_light
      // rgba32float panoramas only exist where they are filterable (ADR-0006).
      { binding: 5, visibility: compute, texture: { sampleType: 'float' } }, // environment
    ],
  });
  const asArray = (texture: GPUTexture) => texture.createView({ dimension: '2d-array' });
  const shared = { source: options.lightSource, position: options.gbuffer.position, normal: options.gbuffer.normal, environment: options.environment.texture };
  const makeIo = (accum: GPUTexture, dest: GPUTexture): GPUBindGroup =>
    device.createBindGroup({
      label: 'lm_secondary-io',
      layout: group1Layout,
      entries: [
        { binding: 0, resource: asArray(dest) },
        { binding: 1, resource: asArray(shared.source) },
        { binding: 2, resource: asArray(shared.position) },
        { binding: 3, resource: asArray(shared.normal) },
        { binding: 4, resource: asArray(accum) },
        { binding: 5, resource: shared.environment.createView() },
      ],
    });
  const [accumA, accumB] = options.accumPair;
  // Chunk 1 (forward) reads light_accum and writes light_dest; chunk 2 swaps.
  const forward = makeIo(accumA, accumB);
  const backward = makeIo(accumB, accumA);

  const pipeline = device.createComputePipeline({
    label: 'lm_secondary',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, group1Layout, gpu.paramsLayout] }),
    compute: {
      module: device.createShaderModule({ label: 'lm_secondary', code: lmSecondary }),
      entryPoint: 'main',
      constants: {
        cluster_aabb_offset_u32: gpu.clusterAabbOffsetU32,
        USE_SH_LIGHTMAPS: options.shLightmaps ? 1 : 0,
        USE_LIGHT_TEXTURE_FOR_BOUNCES: options.textureForBounces ? 1 : 0,
      },
    },
  });

  /* --- SECONDARY (indirect) LIGHT PASS: one submit per ray chunk -------- */

  const dispatches = planIndirectLightDispatches(
    slices,
    options.regions,
    options.rayCount,
    options.denoiserRange,
    options.raysPerPass,
  );
  const total = dispatches.length;
  const endsInDest = secondaryChunkParity(dispatches, slices);

  // Per slice, chunk 1 reads light_accum (the direct lightmap) and writes
  // light_dest; the next one swaps. Every slice counts its own chunks, in
  // whatever order the plan lists them (Godot's: slices outer) — the same
  // count `endsInDest` is derived from.
  const chunkInSlice = new Array<number>(slices).fill(0);

  for (let count = 1; count <= total; count++) {
    const { region, params } = dispatches[count - 1]!;
    const chunk = ++chunkInSlice[params.atlasSlice]!;
    const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
    writeParams(new DataView(pBytes), 0, params);

    const encoder = device.createCommandEncoder({
      label: `lm_secondary-s${params.atlasSlice}-${region.x}-${region.y}-r${params.rayFrom}`,
    });
    const pass = encoder.beginComputePass({ label: 'lm_secondary' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, gpu.baseBindGroup);
    pass.setBindGroup(1, chunk % 2 === 1 ? forward : backward);
    pass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(pBytes)]);
    pass.dispatchWorkgroups(region.groupsX, region.groupsY);
    pass.end();

    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone(); // rd->sync()
    gpu.ring.markSynced();

    options.onDispatch(count, total);
  }

  // Where the running sum ended. Godot's loop gives every slice the same
  // chunk count, so they agree; should a plan ever disagree, gather the
  // odd ones so that one texture holds the whole lightmap.
  const someInDest = endsInDest.some((inDest) => inDest);
  const someInAccum = endsInDest.some((inDest) => !inDest);
  if (someInDest && someInAccum) {
    await gatherLiveSlices(device, options.accumPair, endsInDest, { width, height });
    return { accum: accumA, stale: accumB, dispatches: total };
  }
  // An odd chunk count per slice leaves every slice's sum in light_dest.
  const accum = someInDest ? accumB : accumA;
  const stale = someInDest ? accumA : accumB;
  return { accum, stale, dispatches: total };
}
