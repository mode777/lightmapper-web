/**
 * The M6 result viewer: a small WebGPU renderer that consumes a bake the
 * way DESIGN §6 describes — static meshes lit by their finished lightmap
 * (sampled per fragment over each mesh's atlas rect), a moving dynamic
 * sphere lit by the baked light probes' L2 SH (evaluated per vertex with
 * the renderer's math), and optionally probe markers (small unlit spheres
 * colored by each probe's own light).
 *
 * Not a port and not a general renderer: one shader module (`viewer.wgsl`),
 * two pipelines, no post-processing beyond the preview tone map. Used by
 * the demo's canvas, and — for the analytic self-check — offscreen with a
 * pixel readback.
 */

import { probeIrradiance, type BakedLightProbes, type BakeScene, type MeshRect, type ReadbackImage16F } from '@lightmapper/core';
import { DEFAULT_ORBIT, orbitView, uvSphere, type OrbitCamera, type Vec3 } from './math.js';
import viewerShader from './viewer.wgsl?raw';

/** One static mesh to draw: world-space soup plus its material and atlas rect. */
export interface ViewerMesh {
  positions: Float32Array;
  normals: Float32Array;
  uv: Float32Array | undefined;
  uv2: Float32Array;
  baseColor: [number, number, number];
  emission: [number, number, number];
  albedoTex: { width: number; height: number; data: Uint8Array<ArrayBuffer> } | undefined;
  rect: MeshRect;
}

export interface ViewerScene {
  meshes: ViewerMesh[];
  lightmap: ReadbackImage16F[];
  probes: BakedLightProbes | null;
}

/** A dynamic object: a unit sphere scaled to `radius` and placed at `position`, lit by the probes. */
export interface DynamicObject {
  position: Vec3;
  radius: number;
  baseColor: [number, number, number];
}

export interface ViewerFrameOptions {
  camera?: OrbitCamera;
  exposure?: number;
  /** Draw the dynamic object. Default true. */
  dynamic?: boolean;
  /** Draw the probe markers. Default false. */
  showProbes?: boolean;
  /** Draw the static meshes. Default true; false leaves only the dynamic object and markers. */
  showStatic?: boolean;
  /** Draw the static meshes unlit (their albedo only) — a diagnostic view. Default false. */
  unlit?: boolean;
  /** Clear the colour target fully transparent (the CSS backdrop shows through) — canvas mode. Default false. */
  transparent?: boolean;
}

export interface ViewerTarget {
  width: number;
  height: number;
  colorView: GPUTextureView;
  depthView: GPUTextureView;
}

const STATIC_STRIDE = 10; // position(3) + normal(3) + uv(2) + uv2(2) floats
const SH_INTERLEAVE = 33; // position(3) + normal(3) + sh9(27) floats
const VIEW_UNIFORM_SIZE = 96;
const DRAW_UNIFORM_SIZE = 128;
const DRAW_SLOT = 256; // minUniformBufferOffsetAlignment (WebGPU's guaranteed minimum)

/** Build the viewer's scene description from a baked scene and its readbacks. */
export function viewerSceneFromBake(
  scene: BakeScene,
  bake: { meshRects: MeshRect[]; lightmaps: ReadbackImage16F[]; probes: BakedLightProbes | null },
): ViewerScene {
  const resolved = scene.resolveMeshes();
  const meshes: ViewerMesh[] = resolved.map((mesh, i) => {
    const material = mesh.material;
    const emission = material?.emission ?? [0, 0, 0];
    const energy = material?.emissionEnergy ?? 1;
    return {
      positions: mesh.positions,
      normals: mesh.normals,
      uv: mesh.uv,
      uv2: mesh.uv2 ?? new Float32Array((mesh.positions.length / 3) * 2),
      baseColor: material?.baseColor ?? [1, 1, 1],
      emission: [emission[0] * energy, emission[1] * energy, emission[2] * energy],
      albedoTex: material?.baseColorTexture,
      rect: bake.meshRects[i]!,
    };
  });
  return { meshes, lightmap: bake.lightmaps, probes: bake.probes };
}

const WHITE_PIXEL = new Uint8Array([255, 255, 255, 255]);
const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

interface MeshGpu {
  vertexBuffer: GPUBuffer;
  vertexCount: number;
  albedoBindGroup: GPUBindGroup | 'white';
  mesh: ViewerMesh;
}

interface DrawCall {
  dynamic: boolean;
  slot: number;
  vertexBuffer: GPUBuffer;
  index?: { buffer: GPUBuffer; count: number };
  vertexCount: number;
  albedo: GPUBindGroup | 'white';
}

export class Viewer {
  private readonly device: GPUDevice;
  private readonly group0Layout: GPUBindGroupLayout;
  private readonly group1Layout: GPUBindGroupLayout;
  private readonly group2Layout: GPUBindGroupLayout;
  private readonly pipelines: { static: GPURenderPipeline; dynamic: GPURenderPipeline };
  private readonly viewBuffer: GPUBuffer;
  private readonly viewBindGroup: GPUBindGroup;
  private readonly lightmapSampler: GPUSampler;
  private readonly albedoSampler: GPUSampler;
  private drawBuffer: GPUBuffer;
  private drawBindGroup: GPUBindGroup;
  private drawCapacity: number;
  private readonly lightmapTexture: GPUTexture;
  private readonly whiteTexture: GPUTexture;
  private readonly whiteBindGroup: GPUBindGroup;
  private readonly meshes: MeshGpu[] = [];
  private readonly albedoTex: GPUTexture[] = [];
  private readonly sphereIndex: GPUBuffer;
  private readonly sphereIndexCount: number;
  private readonly dynamicVertices: GPUBuffer;
  private readonly dynamicVertexData: Float32Array<ArrayBuffer>;
  private readonly markerVertices: GPUBuffer;
  private readonly markerIndex: GPUBuffer;
  private readonly markerIndexCount: number;
  private readonly probes: BakedLightProbes | null;
  private dynamicObject: DynamicObject = { position: [0, 0.9, 0.9], radius: 0.32, baseColor: [0.85, 0.85, 0.85] };

  private constructor(device: GPUDevice, format: GPUTextureFormat, scene: ViewerScene) {
    this.device = device;
    this.probes = scene.probes;
    const module = device.createShaderModule({ label: 'lightmapper-viewer', code: viewerShader });
    const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

    this.group0Layout = device.createBindGroupLayout({
      label: 'viewer-view',
      entries: [
        { binding: 0, visibility: both, buffer: { type: 'uniform', minBindingSize: VIEW_UNIFORM_SIZE } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.group1Layout = device.createBindGroupLayout({
      label: 'viewer-draw',
      entries: [{ binding: 0, visibility: both, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: DRAW_UNIFORM_SIZE } }],
    });
    this.group2Layout = device.createBindGroupLayout({
      label: 'viewer-albedo',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.group0Layout, this.group1Layout, this.group2Layout] });

    const staticVertex: GPUVertexBufferLayout = {
      arrayStride: STATIC_STRIDE * 4,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x2' },
      ],
    };
    const dynamicVertex: GPUVertexBufferLayout = {
      arrayStride: SH_INTERLEAVE * 4,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        ...Array.from({ length: 9 }, (_, k): GPUVertexAttribute => ({ shaderLocation: 2 + k, offset: (6 + k * 3) * 4, format: 'float32x3' })),
      ],
    };
    const makePipeline = (label: string, vertex: GPUVertexBufferLayout, vs: string, fs: string): GPURenderPipeline =>
      device.createRenderPipeline({
        label,
        layout,
        vertex: { module, entryPoint: vs, buffers: [vertex] },
        fragment: { module, entryPoint: fs, targets: [{ format }] },
        // ADR-0014: front faces are clockwise as seen by the viewer; a
        // right-handed Y-up projection puts them clockwise in framebuffer
        // coordinates too.
        primitive: { topology: 'triangle-list', frontFace: 'cw', cullMode: 'back' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });
    this.pipelines = {
      static: makePipeline('viewer-static', staticVertex, 'vs_static', 'fs_static'),
      dynamic: makePipeline('viewer-dynamic', dynamicVertex, 'vs_dynamic', 'fs_dynamic'),
    };

    this.viewBuffer = device.createBuffer({ label: 'viewer-view', size: VIEW_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lightmapSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.albedoSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });

    const first = scene.lightmap[0];
    if (first === undefined) throw new Error('Viewer: the bake has no lightmap');
    this.lightmapTexture = device.createTexture({
      label: 'viewer-lightmap',
      size: { width: first.width, height: first.height, depthOrArrayLayers: scene.lightmap.length },
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    for (const [s, slice] of scene.lightmap.entries()) {
      device.queue.writeTexture(
        { texture: this.lightmapTexture, origin: { x: 0, y: 0, z: s } },
        slice.data,
        { bytesPerRow: slice.width * 8, rowsPerImage: slice.height },
        { width: slice.width, height: slice.height, depthOrArrayLayers: 1 },
      );
    }
    this.viewBindGroup = device.createBindGroup({
      label: 'viewer-view',
      layout: this.group0Layout,
      entries: [
        { binding: 0, resource: { buffer: this.viewBuffer } },
        { binding: 1, resource: this.lightmapTexture.createView({ dimension: '2d-array' }) },
        { binding: 2, resource: this.lightmapSampler },
      ],
    });

    this.drawCapacity = 64;
    this.drawBuffer = device.createBuffer({ label: 'viewer-draw', size: this.drawCapacity * DRAW_SLOT, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.drawBindGroup = this.makeDrawBindGroup();

    this.whiteTexture = device.createTexture({
      label: 'viewer-white',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this.whiteTexture }, WHITE_PIXEL, { bytesPerRow: 4 }, { width: 1, height: 1 });
    this.whiteBindGroup = this.makeAlbedoBindGroup(this.whiteTexture.createView());

    // The unit sphere shared by the dynamic object and the probe markers.
    const sphere = uvSphere(12, 20);
    this.sphereIndex = device.createBuffer({ label: 'viewer-sphere-index', size: sphere.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.sphereIndex, 0, sphere.indices);
    this.sphereIndexCount = sphere.indices.length;
    const vertexCount = sphere.vertices.length / 6;
    this.dynamicVertexData = new Float32Array(vertexCount * SH_INTERLEAVE);
    for (let v = 0; v < vertexCount; v++) {
      this.dynamicVertexData.set(sphere.vertices.subarray(v * 6, v * 6 + 6), v * SH_INTERLEAVE);
    }
    this.dynamicVertices = device.createBuffer({
      label: 'viewer-dynamic-vertices',
      size: this.dynamicVertexData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    const marker = uvSphere(4, 6);
    const markerData = new Float32Array((marker.vertices.length / 6) * SH_INTERLEAVE);
    for (let v = 0; v < marker.vertices.length / 6; v++) {
      markerData.set(marker.vertices.subarray(v * 6, v * 6 + 6), v * SH_INTERLEAVE);
    }
    this.markerVertices = device.createBuffer({ label: 'viewer-marker-vertices', size: markerData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.markerVertices, 0, markerData);
    this.markerIndex = device.createBuffer({ label: 'viewer-marker-index', size: marker.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.markerIndex, 0, marker.indices);
    this.markerIndexCount = marker.indices.length;

    for (const mesh of scene.meshes) {
      const vertexCount = mesh.positions.length / 3;
      const data = new Float32Array(vertexCount * STATIC_STRIDE);
      for (let v = 0; v < vertexCount; v++) {
        data[v * STATIC_STRIDE] = mesh.positions[v * 3]!;
        data[v * STATIC_STRIDE + 1] = mesh.positions[v * 3 + 1]!;
        data[v * STATIC_STRIDE + 2] = mesh.positions[v * 3 + 2]!;
        data[v * STATIC_STRIDE + 3] = mesh.normals[v * 3]!;
        data[v * STATIC_STRIDE + 4] = mesh.normals[v * 3 + 1]!;
        data[v * STATIC_STRIDE + 5] = mesh.normals[v * 3 + 2]!;
        // No material UV: sample the albedo texture's middle (a flat color).
        data[v * STATIC_STRIDE + 6] = mesh.uv ? mesh.uv[v * 2]! : 0.5;
        data[v * STATIC_STRIDE + 7] = mesh.uv ? mesh.uv[v * 2 + 1]! : 0.5;
        data[v * STATIC_STRIDE + 8] = mesh.uv2[v * 2]!;
        data[v * STATIC_STRIDE + 9] = mesh.uv2[v * 2 + 1]!;
      }
      const vertexBuffer = device.createBuffer({ label: 'viewer-mesh', size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(vertexBuffer, 0, data);
      let albedo: GPUBindGroup | 'white' = 'white';
      if (mesh.albedoTex !== undefined) {
        const tex = device.createTexture({
          label: 'viewer-albedo',
          size: { width: mesh.albedoTex.width, height: mesh.albedoTex.height },
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
          { texture: tex },
          mesh.albedoTex.data,
          { bytesPerRow: mesh.albedoTex.width * 4, rowsPerImage: mesh.albedoTex.height },
          { width: mesh.albedoTex.width, height: mesh.albedoTex.height },
        );
        this.albedoTex.push(tex);
        albedo = this.makeAlbedoBindGroup(tex.createView());
      }
      this.meshes.push({ vertexBuffer, vertexCount, albedoBindGroup: albedo, mesh });
    }
  }

  static create(device: GPUDevice, format: GPUTextureFormat, scene: ViewerScene): Viewer {
    return new Viewer(device, format, scene);
  }

  private makeAlbedoBindGroup(view: GPUTextureView): GPUBindGroup {
    return this.device.createBindGroup({
      label: 'viewer-albedo',
      layout: this.group2Layout,
      entries: [
        { binding: 0, resource: view },
        { binding: 1, resource: this.albedoSampler },
      ],
    });
  }

  private makeDrawBindGroup(): GPUBindGroup {
    return this.device.createBindGroup({
      label: 'viewer-draw',
      layout: this.group1Layout,
      entries: [{ binding: 0, resource: { buffer: this.drawBuffer, size: DRAW_UNIFORM_SIZE } }],
    });
  }

  /** Place the dynamic object (the demo animates it around the room). */
  setDynamicObject(object: DynamicObject): void {
    this.dynamicObject = object;
  }

  /** Render one frame into `target`, tone-mapped at `exposure`. */
  render(target: ViewerTarget, options: ViewerFrameOptions = {}): void {
    const device = this.device;
    const view = orbitView(options.camera ?? DEFAULT_ORBIT, target.width / target.height);
    const exposure = options.exposure ?? 4;

    const viewData = new Float32Array(VIEW_UNIFORM_SIZE / 4);
    viewData.set(view.viewProj, 0);
    viewData.set([view.eye[0], view.eye[1], view.eye[2], exposure], 16);
    device.queue.writeBuffer(this.viewBuffer, 0, viewData);

    const calls: DrawCall[] = [];
    const draws: Array<{ slot: number; values: number[] }> = [];
    let slot = 0;
    for (const m of this.meshes) {
      if (options.showStatic === false) break;
      const mesh = m.mesh;
      draws.push({
        slot,
        values: [
          ...IDENTITY,
          mesh.baseColor[0], mesh.baseColor[1], mesh.baseColor[2], 1,
          mesh.emission[0], mesh.emission[1], mesh.emission[2], 0,
          mesh.rect.scale[0], mesh.rect.scale[1], mesh.rect.offset[0], mesh.rect.offset[1],
          mesh.rect.slice, options.unlit === true ? 2 : 0, 0, 0,
        ],
      });
      calls.push({ dynamic: false, slot: slot++, vertexBuffer: m.vertexBuffer, vertexCount: m.vertexCount, albedo: m.albedoBindGroup });
    }

    if (options.dynamic !== false) {
      const object = this.dynamicObject;
      const sh = this.probes !== null ? sampleProbeSh(this.probes, object.position, 4) : new Float32Array(27);
      // Per-vertex SH: the same blended coefficients for every vertex of the
      // sphere (the object is small next to the probe spacing), so the
      // directional shading comes from each normal.
      const vertexCount = this.dynamicVertexData.length / SH_INTERLEAVE;
      for (let v = 0; v < vertexCount; v++) {
        this.dynamicVertexData.set(sh, v * SH_INTERLEAVE + 6);
      }
      device.queue.writeBuffer(this.dynamicVertices, 0, this.dynamicVertexData);
      const r = object.radius;
      draws.push({
        slot,
        values: [
          r, 0, 0, 0, 0, r, 0, 0, 0, 0, r, 0, object.position[0], object.position[1], object.position[2], 1,
          object.baseColor[0], object.baseColor[1], object.baseColor[2], 1,
          0, 0, 0, 0,
          0, 0, 0, 1,
          0, 1, 0, 0,
        ],
      });
      calls.push({ dynamic: true, slot: slot++, vertexBuffer: this.dynamicVertices, index: { buffer: this.sphereIndex, count: this.sphereIndexCount }, vertexCount: 0, albedo: 'white' });
    }

    const probeCount = options.showProbes === true && this.probes !== null ? this.probes.positions.length / 3 : 0;
    if (probeCount > 0 && this.probes !== null) {
      const probes = this.probes;
      for (let p = 0; p < probeCount; p++) {
        const light = probeIrradiance(probes.sh9, p, 0, 1, 0);
        const r = 0.04;
        draws.push({
          slot,
          values: [
            r, 0, 0, 0, 0, r, 0, 0, 0, 0, r, 0,
            probes.positions[p * 3]!, probes.positions[p * 3 + 1]!, probes.positions[p * 3 + 2]!, 1,
            light[0], light[1], light[2], 1,
            0, 0, 0, 0,
            0, 0, 0, 1,
            0, 3, 0, 0,
          ],
        });
        calls.push({ dynamic: true, slot: slot++, vertexBuffer: this.markerVertices, index: { buffer: this.markerIndex, count: this.markerIndexCount }, vertexCount: 0, albedo: 'white' });
      }
    }

    // Grow the draw ring if this frame needs more slots, then upload them all.
    if (slot > this.drawCapacity) {
      this.drawCapacity = Math.max(slot, this.drawCapacity * 2);
      this.drawBuffer.destroy();
      this.drawBuffer = device.createBuffer({ label: 'viewer-draw', size: this.drawCapacity * DRAW_SLOT, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.drawBindGroup = this.makeDrawBindGroup();
    }
    if (draws.length > 0) {
      const data = new Float32Array(this.drawCapacity * (DRAW_SLOT / 4));
      for (const draw of draws) data.set(draw.values, draw.slot * (DRAW_SLOT / 4));
      device.queue.writeBuffer(this.drawBuffer, 0, data);
    }

    const encoder = device.createCommandEncoder({ label: 'viewer-frame' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: target.colorView,
          clearValue: { r: 0.035, g: 0.045, b: 0.06, a: options.transparent === true ? 0 : 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: { view: target.depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    pass.setBindGroup(0, this.viewBindGroup);
    for (const call of calls) {
      pass.setPipeline(call.dynamic ? this.pipelines.dynamic : this.pipelines.static);
      pass.setBindGroup(1, this.drawBindGroup, [call.slot * DRAW_SLOT]);
      pass.setBindGroup(2, call.albedo === 'white' ? this.whiteBindGroup : call.albedo);
      pass.setVertexBuffer(0, call.vertexBuffer);
      if (call.index !== undefined) {
        pass.setIndexBuffer(call.index.buffer, 'uint16');
        pass.drawIndexed(call.index.count);
      } else {
        pass.draw(call.vertexCount);
      }
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  /** Release every GPU resource this viewer created. */
  destroy(): void {
    this.lightmapTexture.destroy();
    this.whiteTexture.destroy();
    this.viewBuffer.destroy();
    this.drawBuffer.destroy();
    this.sphereIndex.destroy();
    this.dynamicVertices.destroy();
    this.markerVertices.destroy();
    this.markerIndex.destroy();
    for (const tex of this.albedoTex) tex.destroy();
    for (const m of this.meshes) m.vertexBuffer.destroy();
  }
}

/**
 * Blend the baked probes' SH at a world position: inverse-square-distance
 * weights over the `k` nearest probes (`1 / max(d, 0.05)²`). A demo
 * approximation of the renderer's probe interpolation (Godot tetrahedralises
 * a probe lattice), documented as such.
 */
export function sampleProbeSh(probes: BakedLightProbes, position: Vec3, k = 4): Float32Array {
  const count = probes.positions.length / 3;
  const out = new Float32Array(27);
  if (count === 0) return out;
  const nearest: Array<{ probe: number; d2: number }> = [];
  for (let p = 0; p < count; p++) {
    const dx = probes.positions[p * 3]! - position[0];
    const dy = probes.positions[p * 3 + 1]! - position[1];
    const dz = probes.positions[p * 3 + 2]! - position[2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (nearest.length < k) {
      nearest.push({ probe: p, d2 });
      nearest.sort((a, b) => a.d2 - b.d2);
    } else if (d2 < nearest[k - 1]!.d2) {
      nearest[k - 1] = { probe: p, d2 };
      nearest.sort((a, b) => a.d2 - b.d2);
    }
  }
  const weights = nearest.map((n) => 1 / Math.pow(Math.max(Math.sqrt(n.d2), 0.05), 2));
  const total = weights.reduce((a, b) => a + b, 0);
  for (const [j, n] of nearest.entries()) {
    const w = weights[j]! / total;
    for (let i = 0; i < 27; i++) out[i] += probes.sh9[n.probe * 27 + i]! * w;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Offscreen targets (the analytic self-check's pixel readback)        */
/* ------------------------------------------------------------------ */

export interface OffscreenTarget {
  target: ViewerTarget;
  color: GPUTexture;
  depth: GPUTexture;
  width: number;
  height: number;
}

/** An rgba8unorm render target with a depth buffer, for offscreen frames. */
export function createOffscreenTarget(device: GPUDevice, width: number, height: number): OffscreenTarget {
  const color = device.createTexture({
    label: 'viewer-offscreen-color',
    size: { width, height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depth = device.createTexture({
    label: 'viewer-offscreen-depth',
    size: { width, height },
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  return { color, depth, width, height, target: { width, height, colorView: color.createView(), depthView: depth.createView() } };
}

/** Read an offscreen target back as tightly packed rgba8 rows, top row first. */
export async function readOffscreen(device: GPUDevice, offscreen: OffscreenTarget): Promise<Uint8Array<ArrayBuffer>> {
  const { width, height } = offscreen;
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({ label: 'viewer-readback', size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder({ label: 'viewer-readback' });
  encoder.copyTextureToBuffer({ texture: offscreen.color }, { buffer, bytesPerRow, rowsPerImage: height }, { width, height });
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    out.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
  }
  buffer.unmap();
  buffer.destroy();
  return out;
}
