/**
 * Port of the M2 GPU stages of `LightmapperRD::bake`:
 *   STEP 3  `_raster_geometry` — raster the scene to UV2 atlas coords
 *           (position/unocclude/normal G-buffer) and
 *   the UNOCCLUDE compute dispatch (`lm_compute.glsl` version `unocclude`).
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — `_raster_geometry`
 * (pipeline/draw-list flow, per-slice push constants), unocclude pipeline +
 * dispatch loop. Textures, buffers and the base set come from the shared
 * per-bake state (driver/gpu-bake.ts).
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes (deltas are ADR'd):
 *  - ADR-0004: upstream's single 3-target raster pass (48 B/sample) is two
 *    passes A {position, unocclude} / B {normal}; each pass clears depth to
 *    1.0 exactly like the single upstream pass (identical geometry ⇒
 *    identical depth outcomes across the split).
 *  - ADR-0007: the wireframe re-draw is an edge-expanded draw (second
 *    vertex entry point of lm_raster.wgsl); the constant gl_Position.z
 *    keeps it out of already-filled texels under depth-compare LESS.
 *  - ADR-0005: cluster buffers are merged into one binding-12 buffer; the
 *    AABB region offset goes to the kernel as a pipeline override constant.
 *  - ADR-0003: raster/unocclude push constants live in the group-2 Params
 *    ring buffer (dynamic offsets) instead of API push constants.
 *  - PORT: unocclude is a ping-pong (sampled sources → write-only
 *    destinations) instead of upstream's read_write rgba32f images, which
 *    not every implementation supports; the destination textures become
 *    the canonical post-unocclude textures (no copies needed).
 *  - Ordering: Godot ends the draw list, then begins the compute list —
 *    "no barrier, let them run all together" per slice. WebGPU's automatic
 *    pass-ordering handles the render→compute dependency in one submit.
 *
 * WebGPU validation errors do NOT throw — invalid commands become silent
 * no-ops — so the whole stage runs inside a validation error scope and the
 * first GPU error rejects (driver/error-scope.ts). Resources are tracked by
 * the bake's registry; the orchestrator frees them.
 */

import { lmRaster, lmUnocclude } from '@lightmapper/shaders';
import { SHADER_STAGE, TEXTURE_USAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { readbackSlice, type ReadbackImage16F, type ReadbackImage32F } from '../readback.js';
import { STRUCT_SIZES, writeParams, writeRasterPushConstant } from '../../layout/structs.js';

export interface GBufferStageOptions {
  /** `push_constant.denoiser_range` value (Godot: `useDenoiser ? range : 1`). */
  denoiserRange: number;
  /**
   * Read the G-buffer atlases back (`DEBUG_TEXTURES` `1_position_*`,
   * `1_normal_*`, `1_unocclude_*`). Later stages only need the textures, so
   * a full bake skips the readbacks.
   */
  readback: boolean;
}

/** The canonical post-unocclude G-buffer textures (sampled by the primary pass). */
export interface GBufferTextures {
  /** rgba32float: xyz = world position, w = coverage (1 = filled). */
  position: GPUTexture;
  /** rgba16float: xyz = interpolated vertex normal, w = 1. */
  normal: GPUTexture;
  /** rgba32float: r = un-occlusion mask (1 = the position was pushed out). */
  unocclude: GPUTexture;
  /**
   * `raster_depth_buffer` (depth32float) — lives as long as the bake: the
   * seam-blend pass of M5 renders under it again (same texture, cleared per
   * layer), exactly as in Godot where it is freed with the raster resources
   * at the very end.
   */
  depth: GPUTexture;
}

export interface GBufferStageOutputs {
  /** Position atlas per slice (rgba32f; alpha = coverage, 1 = filled); null unless `readback`. */
  position: ReadbackImage32F[] | null;
  /** Unocclude mask per slice (rgba32f; r = mask after the kernel); null unless `readback`. */
  unocclude: ReadbackImage32F[] | null;
  /** Normal atlas per slice (rgbah words — Godot's `1_normal_*.exr` form); null unless `readback`. */
  normal: ReadbackImage16F[] | null;
  /** Live G-buffer textures for the later stages (the primary pass samples them). */
  textures: GBufferTextures;
}

/**
 * Run the M2 G-buffer stages (raster split A/B + edge expansion + unocclude).
 * Rejects on the first GPU validation error; the orchestrator frees the
 * bake's resources.
 */
export function runGBufferStage(gpu: GpuBake, options: GBufferStageOptions): Promise<GBufferStageOutputs> {
  return withGpuValidation(gpu.device, 'G-buffer stage', () => gbufferStageBody(gpu, options));
}

async function gbufferStageBody(gpu: GpuBake, options: GBufferStageOptions): Promise<GBufferStageOutputs> {
  const { device, registry } = gpu;
  const [width, height] = gpu.atlasSize;
  const slices = gpu.atlasSlices;

  /* --- raster targets -------------------------------------------------- */

  // "this will be rastered to" — usage mirrors Godot's texture block.
  const rasterUsage =
    TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.STORAGE_BINDING |
    TEXTURE_USAGE.COPY_SRC | TEXTURE_USAGE.TEXTURE_BINDING;
  const positionTex = registry.texture({
    label: 'lightmapper-position',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba32float',
    usage: rasterUsage,
  });
  const unoccludeTex = registry.texture({
    label: 'lightmapper-unocclude',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba32float',
    usage: rasterUsage,
  });
  const normalTex = registry.texture({
    label: 'lightmapper-normal',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba16float',
    usage: rasterUsage,
  });
  const depthTex = registry.texture({
    label: 'lightmapper-depth',
    size: { width, height, depthOrArrayLayers: 1 },
    format: 'depth32float',
    usage: TEXTURE_USAGE.RENDER_ATTACHMENT,
  });

  /* --- pipelines -------------------------------------------------------- */

  const rasterModule = device.createShaderModule({ label: 'lm_raster', code: lmRaster });
  const depthStencil: GPUDepthStencilState = {
    format: 'depth32float',
    depthWriteEnabled: true,
    depthCompare: 'less', // "so it does render same pixel twice"
  };
  // Pipeline-layout array index == @group() index. The raster kernel uses
  // groups 0 and 2 (canonical map, DESIGN §5), so group 1 gets an empty
  // placeholder layout — otherwise the pipelines fail validation and
  // WebGPU silently drops every draw (validation errors don't throw).
  const emptyLayout = device.createBindGroupLayout({ label: 'lightmapper-empty-g1', entries: [] });
  const emptyBindGroup = device.createBindGroup({ label: 'lightmapper-empty-g1', layout: emptyLayout, entries: [] });
  const rasterLayout = device.createPipelineLayout({
    bindGroupLayouts: [gpu.baseLayout, emptyLayout, gpu.paramsLayout],
  });
  const makeRasterPipeline = (
    vertexEntry: 'vs_main' | 'vs_edges_main',
    fragmentEntry: 'fa_main' | 'fb_main',
    targets: GPUColorTargetState[],
  ): GPURenderPipeline =>
    device.createRenderPipeline({
      label: `lm_raster-${vertexEntry}-${fragmentEntry}`,
      layout: rasterLayout,
      vertex: { module: rasterModule, entryPoint: vertexEntry },
      fragment: { module: rasterModule, entryPoint: fragmentEntry, targets },
      // RD::PipelineRasterizationState defaults: no culling (both sides of
      // every surface are rasterized), so frontFace is irrelevant here.
      // NOTE for future culling passes: Godot's default is
      // POLYGON_FRONT_FACE_CLOCKWISE in framebuffer space, but the Y flip
      // in lm_raster.wgsl mirrors the winding — use frontFace 'ccw' then.
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil,
    });

  // ADR-0004: pass A {position rgba32f + unocclude rgba32f} = 32 B/sample.
  const targetsA: GPUColorTargetState[] = [
    { format: 'rgba32float' },
    { format: 'rgba32float' },
  ];
  // Pass B {normal rgba16f}.
  const targetsB: GPUColorTargetState[] = [{ format: 'rgba16float' }];

  const fillA = makeRasterPipeline('vs_main', 'fa_main', targetsA);
  const fillB = makeRasterPipeline('vs_main', 'fb_main', targetsB);
  const wireA = makeRasterPipeline('vs_edges_main', 'fa_main', targetsA);
  const wireB = makeRasterPipeline('vs_edges_main', 'fb_main', targetsB);

  // Unocclude pipeline (ADR-0005: pass the merged-buffer AABB offset).
  // PORT: ping-pong instead of upstream's read_write rgba32f images — the
  // kernel samples the raster outputs and stores into fresh destinations
  // (see lm_unocclude.wgsl header). The destinations become the canonical
  // post-unocclude textures handed to later stages.
  const unoccludeModule = device.createShaderModule({ label: 'lm_unocclude', code: lmUnocclude });
  const positionOutTex = registry.texture({
    label: 'lightmapper-position-out',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba32float',
    usage: rasterUsage,
  });
  const unoccludeOutTex = registry.texture({
    label: 'lightmapper-unocclude-out',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba32float',
    usage: rasterUsage,
  });
  const unoccludeGroup1Layout = device.createBindGroupLayout({
    label: 'lm_unocclude-io',
    entries: [
      // rgba32float is only sampleable (never filterable) in core WebGPU.
      { binding: 0, visibility: SHADER_STAGE.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      { binding: 1, visibility: SHADER_STAGE.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      { binding: 2, visibility: SHADER_STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32float', viewDimension: '2d-array' } },
      { binding: 3, visibility: SHADER_STAGE.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32float', viewDimension: '2d-array' } },
    ],
  });
  const unoccludeBindGroup1 = device.createBindGroup({
    label: 'lm_unocclude-io',
    layout: unoccludeGroup1Layout,
    entries: [
      { binding: 0, resource: positionTex.createView({ dimension: '2d-array' }) },
      { binding: 1, resource: unoccludeTex.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: positionOutTex.createView({ dimension: '2d-array' }) },
      { binding: 3, resource: unoccludeOutTex.createView({ dimension: '2d-array' }) },
    ],
  });
  const unoccludePipeline = device.createComputePipeline({
    label: 'lm_unocclude',
    layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, unoccludeGroup1Layout, gpu.paramsLayout] }),
    compute: {
      module: unoccludeModule,
      entryPoint: 'main',
      constants: { cluster_aabb_offset_u32: gpu.clusterAabbOffsetU32 },
    },
  });

  /* --- STEP 3: raster geometry (split passes, per slice) ---------------- */

  const encoder = device.createCommandEncoder({ label: 'lightmapper-gbuffer' });

  const clearValue = { r: 0, g: 0, b: 0, a: 0 };
  const groupX = Math.ceil(width / 8);
  const groupY = Math.ceil(height / 8);
  let triangleOffset = 0;
  const sliceParamOffsets: number[] = [];

  for (let i = 0; i < slices; i++) {
    // RasterPushConstant per slice (Godot writes it once per draw list;
    // the same bytes serve all four draws of the slice).
    const rpBytes = new ArrayBuffer(STRUCT_SIZES.rasterPushConstant);
    const rp = new DataView(rpBytes);
    writeRasterPushConstant(rp, 0, {
      atlasSize: [width, height],
      // GODOT-QUIRK: the half-pixel shift is applied to every vertex —
      // "Half pixel offset is required so the rasterizer doesn't output face
      // edges directly aligned into pixels. This fixes artifacts where the
      // pixel would be traced from the edge of a face, causing half the rays
      // to be outside of the boundaries of the geometry."
      // (godotengine/godot#69126). A texel therefore samples uv = (n + 1)/N.
      uvOffset: [-0.5 / width, -0.5 / height],
      toCellSize: gpu.bakeParameters.toCellSize,
      baseTriangle: triangleOffset,
      toCellOffset: gpu.bakeParameters.toCellOffset,
      bias: gpu.bakeParameters.bias,
      gridSize: [
        gpu.bakeParameters.gridSize,
        gpu.bakeParameters.gridSize,
        gpu.bakeParameters.gridSize,
      ],
      pad2: 0,
    });
    const rasterOffset = gpu.ring.next(rpBytes);

    const positionView = positionTex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 });
    const unoccludeView = unoccludeTex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 });
    const normalView = normalTex.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 });
    const depthView = depthTex.createView();
    const vertexCount = gpu.accel.sliceTriangleCount[i] * 3;

    const drawInto = (pass: GPURenderPassEncoder, fill: GPURenderPipeline, wire: GPURenderPipeline): void => {
      //draw opaque
      pass.setPipeline(fill);
      pass.setBindGroup(0, gpu.baseBindGroup);
      pass.setBindGroup(1, emptyBindGroup); // placeholder: this kernel has no group 1
      pass.setBindGroup(2, gpu.paramsBindGroup, [rasterOffset]);
      pass.draw(vertexCount);
      //draw wire (ADR-0007: edge-expanded emulation)
      pass.setPipeline(wire);
      pass.setBindGroup(0, gpu.baseBindGroup);
      pass.setBindGroup(1, emptyBindGroup);
      pass.setBindGroup(2, gpu.paramsBindGroup, [rasterOffset]);
      pass.draw(vertexCount);
    };

    // Pass A — {position, unocclude} + depth (cleared per pass like the
    // single upstream pass; identical geometry yields identical depth).
    const passA = encoder.beginRenderPass({
      label: `lm_raster-A-${i}`,
      colorAttachments: [
        { view: positionView, clearValue, loadOp: 'clear', storeOp: 'store' },
        { view: unoccludeView, clearValue, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    drawInto(passA, fillA, wireA);
    passA.end();

    // Pass B — {normal} + depth.
    const passB = encoder.beginRenderPass({
      label: `lm_raster-B-${i}`,
      colorAttachments: [{ view: normalView, clearValue, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    drawInto(passB, fillB, wireB);
    passB.end();

    /* --- UNOCCLUDE (same command buffer; per-slice dispatches) --------- */

    const pBytes = new ArrayBuffer(STRUCT_SIZES.params);
    writeParams(new DataView(pBytes), 0, {
      atlasSlice: i,
      rayCount: 0,
      rayFrom: 0,
      rayTo: 0,
      regionOfs: [0, 0],
      probeCount: 0,
      denoiserRange: options.denoiserRange,
    });
    sliceParamOffsets.push(gpu.ring.next(pBytes));

    triangleOffset += gpu.accel.sliceTriangleCount[i];
  }

  const computePass = encoder.beginComputePass({ label: 'lm_unocclude' });
  computePass.setPipeline(unoccludePipeline);
  computePass.setBindGroup(0, gpu.baseBindGroup);
  computePass.setBindGroup(1, unoccludeBindGroup1);
  for (let i = 0; i < slices; i++) {
    computePass.setBindGroup(2, gpu.paramsBindGroup, [sliceParamOffsets[i]]);
    computePass.dispatchWorkgroups(groupX, groupY);
    //no barrier, let them run all together
  }
  computePass.end();

  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  gpu.ring.markSynced();

  // The raster-stage sources are dead once unocclude has run — free them
  // now (ARCHITECTURE §5: destroy targets at their last consumer).
  registry.destroyTexture(positionTex);
  registry.destroyTexture(unoccludeTex);

  const textures: GBufferTextures = { position: positionOutTex, normal: normalTex, unocclude: unoccludeOutTex, depth: depthTex };
  if (!options.readback) {
    return { position: null, unocclude: null, normal: null, textures };
  }

  /* --- readback (DEBUG_TEXTURES equivalents) --------------------------- */

  const position: ReadbackImage32F[] = [];
  const unocclude: ReadbackImage32F[] = [];
  const normal: ReadbackImage16F[] = [];
  for (let i = 0; i < slices; i++) {
    position.push((await readbackSlice(device, positionOutTex, 'rgba32float', i)) as ReadbackImage32F);
    unocclude.push((await readbackSlice(device, unoccludeOutTex, 'rgba32float', i)) as ReadbackImage32F);
    normal.push((await readbackSlice(device, normalTex, 'rgba16float', i)) as ReadbackImage16F);
  }

  return { position, unocclude, normal, textures };
}
