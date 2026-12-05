/**
 * The GPU state one bake shares between all its stages — the port of the
 * parts of `LightmapperRD::bake` that run once per bake and feed every
 * kernel:
 *   - the "create all textures" block (albedo + emission atlas arrays),
 *   - the buffer uploads of `_create_acceleration_structures` (vertices,
 *     triangles, triangle indices, lights, seams, probes, the grid texture),
 *   - the `bake_parameters_buffer`,
 *   - the sampler block and `base_uniforms` (the group-0 set),
 *   - the group-2 Params ring (push-constant replacement, ADR-0003).
 *
 * Provenance: godot/modules/lightmapper_rd/lightmapper_rd.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0. License: MIT (Godot Engine
 * contributors; see NOTICE.md)
 *
 * Faithfulness notes (deltas are ADR'd):
 *  - ADR-0005: cluster buffers are merged into one binding-12 buffer; the
 *    AABB region offset goes to the kernels as a pipeline override constant.
 *  - ADR-0008: every buffer below is byte-identical to the C++ upload.
 *
 * Resource lifetime: everything created here is tracked by the bake's
 * registry and freed by the orchestrator — on success through the result's
 * `destroy()`, on failure or cancellation immediately (ARCHITECTURE §5–6).
 * WebGPU validation errors never throw, so the whole setup runs inside a
 * validation error scope and rejects on the first GPU error.
 */

import { createBaseBindGroup, createBaseBindGroupLayout, createBaseSamplers, createParamsBindGroup } from './bind-groups.js';
import { ParamsRing } from './params-ring.js';
import { withGpuValidation } from './error-scope.js';
import { BUFFER_USAGE, TEXTURE_USAGE } from './gpu-constants.js';
import type { GpuResourceRegistry } from './registry.js';
import { STRUCT_SIZES, writeBakeParameters, type GpuBakeParameters } from '../layout/structs.js';
import type { AccelStructures, ClusterData } from '../accel/accel.js';

/** Everything the shared state is built from (packed by the bake orchestrator). */
export interface GpuBakeInputs {
  accel: AccelStructures;
  /** Merged cluster indices + AABBs (ADR-0005) with its AABB element offset. */
  clusterData: ClusterData;
  /** Packed `Light[]` bytes (scene/lights.ts `packLightsBuffer`). */
  lightsBytes: ArrayBuffer;
  /** Packed vec4 probe positions, or null (a 16 B dummy is uploaded). */
  probesBytes: ArrayBuffer | null;
  /** Fully populated BakeParameters (world_size, to_cell_*, grid_size…). */
  bakeParameters: GpuBakeParameters;
  atlasSize: [number, number];
  atlasSlices: number;
  /** Atlas-assembled albedo slices (atlas/blit.ts), rgba8 per slice. */
  albedoSlices: Uint8Array<ArrayBuffer>[];
  /** Atlas-assembled emission slices, rgbah words per slice. */
  emissionSlices: Uint16Array<ArrayBuffer>[];
}

/** One bake's shared GPU state; handed to every stage. */
export interface GpuBake {
  readonly device: GPUDevice;
  /** Tracks every GPU resource of the bake (destroyed by the orchestrator). */
  readonly registry: GpuResourceRegistry;
  readonly atlasSize: readonly [number, number];
  readonly atlasSlices: number;
  /** Per-slice triangle counts etc. (the raster stage draws from them). */
  readonly accel: AccelStructures;
  readonly bakeParameters: GpuBakeParameters;
  /** rgba8unorm albedo atlas — group 0 binding 8. */
  readonly albedoTex: GPUTexture;
  /** rgba16float emission atlas — group 0 binding 9. */
  readonly emissionTex: GPUTexture;
  /** The canonical group-0 set and its layout (DESIGN §5). */
  readonly baseLayout: GPUBindGroupLayout;
  readonly baseBindGroup: GPUBindGroup;
  /** Group 2 — Params ring, its layout and bind group (ADR-0003). */
  readonly ring: ParamsRing;
  readonly paramsLayout: GPUBindGroupLayout;
  readonly paramsBindGroup: GPUBindGroup;
  /** `cluster_data` layout: u32-element offset of the AABB region (ADR-0005). */
  readonly clusterAabbOffsetU32: number;
}

/**
 * Create the shared state: upload every buffer/texture and assemble the
 * base set. Rejects with a `GpuValidationError` on the first WebGPU
 * validation error.
 */
export function createGpuBake(
  device: GPUDevice,
  registry: GpuResourceRegistry,
  inputs: GpuBakeInputs,
): Promise<GpuBake> {
  return withGpuValidation(device, 'Bake setup', async () => createGpuBakeBody(device, registry, inputs));
}

function createGpuBakeBody(
  device: GPUDevice,
  registry: GpuResourceRegistry,
  inputs: GpuBakeInputs,
): GpuBake {
  /* --- pre-flight: refuse inputs WebGPU cannot upload (ADR-0016) ------- */

  const a = inputs.accel;

  if (a.triangleIndices.length === 0 && a.triangles.byteLength > 0) {
    // GODOT-QUIRK, an upstream fragility (docs/PORTING_PLAYBOOK.md §9.5). A
    // lone flat mesh sits exactly on the split planes of the acceleration
    // bounds at every level of the grid recursion; whether
    // `triangle_box_overlap` accepts the touching cells then depends on a
    // few float32 rounding units in the bounds (which include the 8 endpoint
    // probes Godot always creates — that moves them off round values). When
    // it rejects, the grid holds no triangle at all. Godot uploads an empty
    // index buffer and bakes on — without a single ray hit. Fail instead.
    throw new Error(
      `createGpuBake: the acceleration grid contains none of the scene's ` +
        `${a.triangles.byteLength / STRUCT_SIZES.triangle} triangle(s) — the lightmapper would trace nothing ` +
        `(no shadows, no un-occlusion). This is Godot's own float32 fragility with geometry that lies exactly ` +
        `on the acceleration bounds' split planes, which a lone flat mesh always does ` +
        `(docs/PORTING_PLAYBOOK.md §9.5). Add geometry off that plane, or move the mesh by a small amount. ` +
        `Bounds ${JSON.stringify(a.bounds)}.`,
    );
  }

  // WebGPU forbids zero-sized storage bindings, but reports it only when the
  // bind group is created ("Binding size for [Buffer …] is zero") — a
  // baffling message that hides which input is empty. Fail here instead.
  const required: Array<[string, ArrayBufferView | ArrayBuffer]> = [
    ['vertex', a.vertices],
    ['triangle', a.triangles],
    ['triangle index', a.triangleIndices],
    ['light', inputs.lightsBytes],
    ['cluster data', inputs.clusterData.buffer],
  ];
  for (const [name, data] of required) {
    if (data.byteLength === 0) {
      throw new Error(
        `createGpuBake: the ${name} buffer would be empty — WebGPU forbids zero-sized storage bindings. ` +
          `Acceleration structure: ${a.vertices.byteLength} B vertices, ${a.triangles.byteLength} B triangles, ` +
          `${a.triangleIndices.byteLength} B triangle indices (${a.triangleIndices.length} entries), ` +
          `${a.clusterIndices.byteLength} B cluster indices, ${a.clusterAabbs.byteLength} B cluster AABBs, ` +
          `grid ${a.gridSize}³, bounds ${JSON.stringify(a.bounds)}, triangles per slice ` +
          `${JSON.stringify(a.sliceTriangleCount)}`,
      );
    }
  }

  const [width, height] = inputs.atlasSize;
  const slices = inputs.atlasSlices;

  /* --- textures ------------------------------------------------------ */

  // "SAMPLING_BIT | CAN_UPDATE_BIT" — usage mirrors Godot's texture block.
  const albedoTex = registry.texture({
    label: 'lightmapper-albedo',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba8unorm',
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
  });
  const emissionTex = registry.texture({
    label: 'lightmapper-emission',
    size: { width, height, depthOrArrayLayers: slices },
    format: 'rgba16float',
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
  });
  for (let i = 0; i < slices; i++) {
    device.queue.writeTexture(
      { texture: albedoTex, origin: { x: 0, y: 0, z: i } },
      inputs.albedoSlices[i],
      { bytesPerRow: width * 4, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.writeTexture(
      { texture: emissionTex, origin: { x: 0, y: 0, z: i } },
      inputs.emissionSlices[i],
      { bytesPerRow: width * 8, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
  }

  /* --- buffers ------------------------------------------------------- */

  const bakeParamsBytes = new ArrayBuffer(STRUCT_SIZES.bakeParameters);
  writeBakeParameters(new DataView(bakeParamsBytes), 0, inputs.bakeParameters);

  const storage = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST;
  const bakeParamsBuffer = registry.bufferWithData(
    { label: 'lightmapper-bake-params', size: STRUCT_SIZES.bakeParameters, usage: BUFFER_USAGE.UNIFORM | BUFFER_USAGE.COPY_DST },
    bakeParamsBytes,
  );
  const verticesBuffer = registry.bufferWithData(
    { label: 'lightmapper-vertices', size: inputs.accel.vertices.byteLength, usage: storage },
    inputs.accel.vertices,
  );
  const trianglesBuffer = registry.bufferWithData(
    { label: 'lightmapper-triangles', size: inputs.accel.triangles.byteLength, usage: storage },
    inputs.accel.triangles,
  );
  const triangleIndicesBuffer = registry.bufferWithData(
    { label: 'lightmapper-triangle-indices', size: inputs.accel.triangleIndices.byteLength, usage: storage },
    inputs.accel.triangleIndices,
  );
  const lightsBuffer = registry.bufferWithData(
    { label: 'lightmapper-lights', size: inputs.lightsBytes.byteLength, usage: storage },
    inputs.lightsBytes,
  );
  const seamsBuffer = registry.bufferWithData(
    { label: 'lightmapper-seams', size: inputs.accel.seams.byteLength, usage: storage },
    inputs.accel.seams,
  );
  // Probes may be empty — WebGPU buffers must be non-zero sized.
  const probesBytes = inputs.probesBytes ?? new ArrayBuffer(16);
  const probesBuffer = registry.bufferWithData(
    { label: 'lightmapper-probes', size: Math.max(16, probesBytes.byteLength), usage: storage },
    probesBytes,
  );
  const clusterDataBuffer = registry.bufferWithData(
    { label: 'lightmapper-cluster-data', size: inputs.clusterData.buffer.byteLength, usage: storage },
    inputs.clusterData.buffer,
  );

  // Grid texture (rg32uint, grid_size³). The dense grid data is only
  // uploadable when a row is 256 B aligned (grid_size 128 → 1024 B rows;
  // other sizes would need padded staging buffers).
  if ((inputs.accel.gridSize * 8) % 256 !== 0) {
    throw new Error(
      `createGpuBake: grid_size ${inputs.accel.gridSize} rows are not 256 B aligned for upload`,
    );
  }
  const gridTex = registry.texture({
    label: 'lightmapper-grid',
    dimension: '3d',
    size: { width: inputs.accel.gridSize, height: inputs.accel.gridSize, depthOrArrayLayers: inputs.accel.gridSize },
    format: 'rg32uint',
    usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: gridTex },
    inputs.accel.grid,
    { bytesPerRow: inputs.accel.gridSize * 8, rowsPerImage: inputs.accel.gridSize },
    { width: inputs.accel.gridSize, height: inputs.accel.gridSize, depthOrArrayLayers: inputs.accel.gridSize },
  );

  /* --- bind groups ---------------------------------------------------- */

  const baseLayout = createBaseBindGroupLayout(device);
  const samplers = createBaseSamplers(device);
  const baseBindGroup = createBaseBindGroup(device, baseLayout, {
    bakeParams: bakeParamsBuffer,
    vertices: verticesBuffer,
    triangles: trianglesBuffer,
    triangleIndices: triangleIndicesBuffer,
    lights: lightsBuffer,
    seams: seamsBuffer,
    probes: probesBuffer,
    grid: gridTex,
    albedo: albedoTex,
    emission: emissionTex,
    clusterData: clusterDataBuffer,
  }, samplers);

  // The G-buffer stage writes two params per slice (raster + unocclude),
  // all consumed by a single submit — the ring must hold all of them (the
  // default 256 slots would only cover 128 slices; ParamsRing throws rather
  // than wrap). Every later stage submits + awaits per region and reuses
  // the same ring.
  const ring = new ParamsRing(device, Math.max(256, 2 * slices), registry);
  const { layout: paramsLayout, bindGroup: paramsBindGroup } = createParamsBindGroup(device, ring);

  return {
    device,
    registry,
    atlasSize: [width, height],
    atlasSlices: slices,
    accel: inputs.accel,
    bakeParameters: inputs.bakeParameters,
    albedoTex,
    emissionTex,
    baseLayout,
    baseBindGroup,
    ring,
    paramsLayout,
    paramsBindGroup,
    clusterAabbOffsetU32: inputs.clusterData.aabbOffsetU32,
  };
}
