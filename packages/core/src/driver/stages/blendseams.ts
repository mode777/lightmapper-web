/**
 * Port of the BLEND SEAMS block of `LightmapperRD::bake` — the seam-blending
 * render passes of `lm_blendseams.glsl` (lm_blendseams_lines.wgsl /
 * lm_blendseams_triangles.wgsl) over the light atlases: the pre-pass copy,
 * the per-layer draw lists (lines, triangle depth mask, eight shifted line
 * draws) and their push constants.
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0 — the "pre copy" loop, the
 * framebuffers, the `blendseams_raster_uniform` set, `create_blend` with
 * the alpha factors overridden, the depth-stencil state, the two pipelines,
 * the `uv_offsets[9]` schedule and the per-slice loop with its
 * `seam_offset` / `triangle_offset`.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * Faithfulness notes:
 *  - No step function calls: nothing between the dilate and the readback.
 *  - The pass runs for every layer (atlas slice, or with SH lightmaps its
 *    four sublayers) whose slice has seams; a slice without seams is
 *    skipped ("if (slice_seam_count[i] == 0) continue;") while its
 *    `seam_offset` / `triangle_offset` still advance.
 *  - GODOT-QUIRK (the push constant is reused): `RasterSeamsPushConstant` is
 *    declared once per layer and mutated step by step, so the triangle
 *    pass INHERITS the half-pixel `uv_offset` of the first line draw — which
 *    is what makes its depth mask the exact fill coverage of the G-buffer —
 *    and the eight shifted line draws take their `blend` from
 *    `uv_offsets[0].z` (0.5), never from their own `uv_offsets[j].z` (0.2,
 *    0.1). `planSeamBlendPasses` reproduces the mutations field for field.
 *  - Blend state (playbook §5.6): color = src-alpha / one-minus-src-alpha,
 *    alpha = zero / one (the destination alpha is kept). Depth: test LESS,
 *    write enabled, cleared to 1.0 per layer — "so it does not render same
 *    pixel twice, this avoids wrong blending": every line sits at the same
 *    clip z as the triangles, so the second line pass only lands where
 *    neither the first one nor a chart interior has been.
 *  - Pipelines take RD's default rasterization state: no culling.
 *  - PORT: the layers go into shared submits; the Params ring (ADR-0003) is
 *    recycled whenever the next layer's writes would not fit — each layer
 *    is independent, so batching cannot change the result. With the ring
 *    `createGpuBake` provides it is one submit.
 *
 * `debug` is upstream's own push-constant flag: the lines paint yellow
 * instead of blending, which shows exactly where the seams are. The
 * triangle pass becomes visible as well: its debug output is (1, 0, 1, 1),
 * and an alpha of 1 overrides its blend factor of 0, so every chart texel
 * the step-1 lines did not reach turns magenta — the depth mask, drawn.
 *
 * Rejects with `GpuValidationError` on the first GPU validation error.
 */

import { lmBlendSeamsLines, lmBlendSeamsTriangles } from '@lightmapper/shaders';
import { SHADER_STAGE } from '../gpu-constants.js';
import type { GpuBake } from '../gpu-bake.js';
import { withGpuValidation } from '../error-scope.js';
import { STRUCT_SIZES, writeRasterSeamsPushConstant, type GpuRasterSeamsPushConstant } from '../../layout/structs.js';

const fr = Math.fround;

/* ------------------------------------------------------------------ */
/* Pure planning (no device needed)                                    */
/* ------------------------------------------------------------------ */

/**
 * Godot's `uv_offsets[uv_offset_count]`: x/y are a shift in texels (the
 * driver subtracts the half pixel), z the blend factor. Entry 0 is the seam
 * line itself; 1–8 the shifts around it.
 */
export const BLEND_SEAMS_UV_OFFSETS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0.5], //using zbuffer, so go inwards-outwards
  [0, 1, 0.2],
  [0, -1, 0.2],
  [1, 0, 0.2],
  [-1, 0, 0.2],
  [-1, -1, 0.1],
  [1, -1, 0.1],
  [1, 1, 0.1],
  [-1, 1, 0.1],
];

/**
 * `seams_push_constant.uv_offset = (uv_offsets[j].xy - 0.5f) / float(atlas_size)`
 * — computed in binary32 like the C++ floats (float32 discipline).
 */
export function seamBlendUvOffset(
  offset: readonly [number, number],
  atlasSize: readonly [number, number],
): [number, number] {
  return [fr(fr(offset[0] - 0.5) / fr(atlasSize[0])), fr(fr(offset[1] - 0.5) / fr(atlasSize[1]))];
}

export type SeamBlendDrawKind = 'lines' | 'triangles';

export interface SeamBlendDraw {
  kind: SeamBlendDrawKind;
  /** `slice_seam_count[i] * 4` — a line list: two vertices per edge, two edges per seam — or `slice_triangle_count[i] * 3`. */
  vertexCount: number;
  /** The push constant AS UPSTREAM LEAVES IT at this draw — inherited fields included. */
  params: GpuRasterSeamsPushConstant;
}

/** One atlas layer's draw list (Godot: one `draw_list` per `framebuffers[i * subslices + k]`). */
export interface SeamBlendPass {
  /** The atlas slice the seams belong to. */
  slice: number;
  /** The layer rendered (and sampled): `i * subslices + k`. */
  layer: number;
  /** Step 1 (the seam lines), step 2 (the triangle mask), step 3 (eight shifted line draws). */
  draws: SeamBlendDraw[];
}

/**
 * The draw lists of the whole pass, in Godot's order (slices outer, then
 * the SH sublayers), with the push constant each draw is given.
 */
export function planSeamBlendPasses(
  atlasSize: readonly [number, number],
  sliceSeamCount: readonly number[],
  sliceTriangleCount: readonly number[],
  subslices: number,
  debug = false,
): SeamBlendPass[] {
  const passes: SeamBlendPass[] = [];
  let seamOffset = 0;
  let triangleOffset = 0;

  for (let i = 0; i < sliceSeamCount.length; i++) {
    const seamCount = sliceSeamCount[i] ?? 0;
    const triangleCount = sliceTriangleCount[i] ?? 0;
    if (seamCount !== 0) {
      for (let k = 0; k < subslices; k++) {
        // RasterSeamsPushConstant seams_push_constant; — default-initialized.
        const pc: GpuRasterSeamsPushConstant = {
          baseIndex: 0,
          slice: i * subslices + k,
          uvOffset: [0, 0],
          debug: debug ? 1 : 0,
          blend: 0,
          pad: [0, 0],
        };
        const draws: SeamBlendDraw[] = [];

        /* step 1 use lines to blend the edges */
        pc.baseIndex = seamOffset;
        pc.uvOffset = seamBlendUvOffset([BLEND_SEAMS_UV_OFFSETS[0]![0], BLEND_SEAMS_UV_OFFSETS[0]![1]], atlasSize);
        pc.blend = BLEND_SEAMS_UV_OFFSETS[0]![2];
        draws.push({ kind: 'lines', vertexCount: seamCount * 4, params: { ...pc, uvOffset: [...pc.uvOffset] } });

        /* step 2 use triangles to mask the interior */
        pc.baseIndex = triangleOffset;
        pc.blend = 0; //do not draw them, just fill the z-buffer so its used as a mask
        draws.push({ kind: 'triangles', vertexCount: triangleCount * 3, params: { ...pc, uvOffset: [...pc.uvOffset] } });

        /* step 3 blend around the triangle */
        for (let j = 1; j < BLEND_SEAMS_UV_OFFSETS.length; j++) {
          pc.baseIndex = seamOffset;
          pc.uvOffset = seamBlendUvOffset([BLEND_SEAMS_UV_OFFSETS[j]![0], BLEND_SEAMS_UV_OFFSETS[j]![1]], atlasSize);
          // GODOT-QUIRK: upstream writes `uv_offsets[0].z` here, not `[j].z` —
          // every shifted draw blends with the same 0.5.
          pc.blend = BLEND_SEAMS_UV_OFFSETS[0]![2];
          draws.push({ kind: 'lines', vertexCount: seamCount * 4, params: { ...pc, uvOffset: [...pc.uvOffset] } });
        }

        passes.push({ slice: i, layer: i * subslices + k, draws });
      }
    }
    seamOffset += seamCount;
    triangleOffset += triangleCount;
  }

  return passes;
}

/* ------------------------------------------------------------------ */
/* GPU stage                                                           */
/* ------------------------------------------------------------------ */

export interface BlendSeamsStageOptions {
  /** `light_accum_tex` — rendered into (after the pre-pass copy of its content). */
  accum: GPUTexture;
  /** `light_accum_tex2` — receives that copy and is what every fragment samples. */
  copyTarget: GPUTexture;
  /** `raster_depth_buffer` — the G-buffer pass's depth texture, cleared per layer. */
  depth: GPUTexture;
  /** Layers of the light textures: `atlas_slices * (p_bake_sh ? 4 : 1)`. */
  layers: number;
  /** `subslices = (p_bake_sh ? 4 : 1)` — the SH sublayers per slice. */
  subslices: number;
  /** Upstream's `debug` push-constant flag: paint the seam lines instead of blending. */
  debug?: boolean;
}

export interface BlendSeamsStageOutput {
  /** Render passes — one per layer whose slice has seams. */
  passes: number;
  /** Line and triangle draws (ten per pass). */
  draws: number;
  /** Submits (one, unless the Params ring had to be recycled). */
  submits: number;
}

/**
 * Blend the seams of every atlas layer in place. Rejects with
 * `GpuValidationError` on the first GPU validation error.
 */
export function runBlendSeamsStage(gpu: GpuBake, options: BlendSeamsStageOptions): Promise<BlendSeamsStageOutput> {
  return withGpuValidation(gpu.device, 'Blend-seams stage', () => blendSeamsStageBody(gpu, options));
}

async function blendSeamsStageBody(gpu: GpuBake, options: BlendSeamsStageOptions): Promise<BlendSeamsStageOutput> {
  const { device } = gpu;
  const [width, height] = gpu.atlasSize;
  const subslices = options.subslices;
  if (!Number.isInteger(subslices) || subslices < 1) {
    throw new RangeError(`runBlendSeamsStage: subslices ${subslices} is not a positive integer`);
  }
  if (options.layers !== gpu.atlasSlices * subslices) {
    throw new RangeError(
      `runBlendSeamsStage: ${options.layers} layers for ${gpu.atlasSlices} atlas slices × ${subslices} sublayers`,
    );
  }

  /* --- pre copy: light_accum_tex → light_accum_tex2, every layer -------- */

  {
    const encoder = device.createCommandEncoder({ label: 'lm_blendseams-copy' });
    for (let i = 0; i < options.layers; i++) {
      encoder.copyTextureToTexture(
        { texture: options.accum, origin: { x: 0, y: 0, z: i } },
        { texture: options.copyTarget, origin: { x: 0, y: 0, z: i } },
        { width, height, depthOrArrayLayers: 1 },
      );
    }
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  }

  /* --- pipelines ------------------------------------------------------ */

  const linesModule = device.createShaderModule({ label: 'lm_blendseams_lines', code: lmBlendSeamsLines });
  const trianglesModule = device.createShaderModule({ label: 'lm_blendseams_triangles', code: lmBlendSeamsTriangles });

  // blendseams_raster_uniform: binding 0 = light_accum_tex2.
  const ioLayout = device.createBindGroupLayout({
    label: 'lm_blendseams-io',
    entries: [{ binding: 0, visibility: SHADER_STAGE.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } }],
  });
  const ioBindGroup = device.createBindGroup({
    label: 'lm_blendseams-io',
    layout: ioLayout,
    entries: [{ binding: 0, resource: options.copyTarget.createView({ dimension: '2d-array' }) }],
  });

  // PipelineColorBlendState::create_blend(1), then
  // src_alpha_blend_factor = ZERO, dst_alpha_blend_factor = ONE (the alpha stays).
  const blend: GPUBlendState = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
  };
  // enable_depth_test = true, enable_depth_write = true,
  // depth_compare_operator = COMPARE_OP_LESS //so it does not render same pixel twice, this avoids wrong blending
  const depthStencil: GPUDepthStencilState = {
    format: options.depth.format,
    depthWriteEnabled: true,
    depthCompare: 'less',
  };
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [gpu.baseLayout, ioLayout, gpu.paramsLayout] });
  const targets: GPUColorTargetState[] = [{ format: options.accum.format, blend }];
  // RD::PipelineRasterizationState() defaults: no culling.
  const linesPipeline = device.createRenderPipeline({
    label: 'lm_blendseams_lines',
    layout: pipelineLayout,
    vertex: { module: linesModule, entryPoint: 'vs_main' },
    fragment: { module: linesModule, entryPoint: 'fs_main', targets },
    primitive: { topology: 'line-list', cullMode: 'none' },
    depthStencil,
  });
  const trianglesPipeline = device.createRenderPipeline({
    label: 'lm_blendseams_triangles',
    layout: pipelineLayout,
    vertex: { module: trianglesModule, entryPoint: 'vs_main' },
    fragment: { module: trianglesModule, entryPoint: 'fs_main', targets },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil,
  });

  /* --- draw lists ----------------------------------------------------- */

  const passes = planSeamBlendPasses(
    gpu.atlasSize,
    gpu.accel.sliceSeamCount,
    gpu.accel.sliceTriangleCount,
    subslices,
    options.debug === true,
  );

  let encoder: GPUCommandEncoder | null = null;
  let ringUsed = 0;
  let submits = 0;
  let draws = 0;

  const flush = async (): Promise<void> => {
    if (encoder === null) return;
    device.queue.submit([encoder.finish()]);
    submits++;
    await device.queue.onSubmittedWorkDone();
    gpu.ring.markSynced();
    encoder = null;
    ringUsed = 0;
  };

  for (const pass of passes) {
    if (encoder !== null && ringUsed + pass.draws.length > gpu.ring.capacity) {
      await flush(); // the next layer's push constants would not fit the ring
    }
    encoder ??= device.createCommandEncoder({ label: 'lm_blendseams' });
    // RD::DRAW_CLEAR_DEPTH with clear depth 1.0; the color is loaded.
    const renderPass = encoder.beginRenderPass({
      label: `lm_blendseams-layer${pass.layer}`,
      colorAttachments: [
        {
          view: options.accum.createView({ dimension: '2d', baseArrayLayer: pass.layer, arrayLayerCount: 1 }),
          loadOp: 'load',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: options.depth.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    renderPass.setBindGroup(0, gpu.baseBindGroup);
    renderPass.setBindGroup(1, ioBindGroup);
    for (const draw of pass.draws) {
      const bytes = new ArrayBuffer(STRUCT_SIZES.rasterSeamsPushConstant);
      writeRasterSeamsPushConstant(new DataView(bytes), 0, draw.params);
      renderPass.setPipeline(draw.kind === 'lines' ? linesPipeline : trianglesPipeline);
      renderPass.setBindGroup(2, gpu.paramsBindGroup, [gpu.ring.next(bytes)]);
      renderPass.draw(draw.vertexCount);
      ringUsed++;
      draws++;
    }
    renderPass.end();
  }
  await flush();

  return { passes: passes.length, draws, submits };
}
