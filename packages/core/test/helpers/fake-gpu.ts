import { BakeScene, ParamsRing, type GpuBake, type GpuBakeParameters } from '../../src/index.js';
import { createAccelerationStructures } from '../../src/accel/accel.js';
import type { AccelRequestMessage, AccelResponseMessage } from '../../src/accel/worker.js';
import { GpuResourceRegistry } from '../../src/driver/registry.js';

/**
 * Test doubles shared by the driver tests (node, no WebGPU globals).
 */

/**
 * WebGPU's core default limits — what a conformant device guarantees, and
 * therefore what the driver's capability gates (`driver/capabilities.ts`)
 * require as a minimum. Every fake device carries them (a test lowers one
 * to exercise a gate).
 */
export function coreLimits(overrides: Partial<Record<string, number>> = {}): Record<string, number> {
  return {
    maxBindGroups: 4,
    maxTextureDimension1D: 8192,
    maxTextureDimension2D: 8192,
    maxTextureDimension3D: 2048,
    maxTextureArrayLayers: 256,
    maxColorAttachmentBytesPerSample: 32,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 8,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
    maxUniformBuffersPerShaderStage: 12,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeInvocationsPerWorkgroup: 256,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
    ...overrides,
  };
}

export interface FakeGpuObject {
  destroyed: number;
}

/** A tracked fake GPU object whose destroy() bumps its own counter. */
export function fakeObject(list: FakeGpuObject[]): FakeGpuObject & { destroy: () => void } {
  const obj: FakeGpuObject = { destroyed: 0 };
  list.push(obj);
  return Object.assign(obj, { destroy: () => void obj.destroyed++ });
}

/** The minimal fake the ring / registry touch. */
export function fakeDevice(): {
  device: GPUDevice;
  buffers: FakeGpuObject[];
  textures: FakeGpuObject[];
  writes: Array<{ size: number; offset: number }>;
} {
  const buffers: FakeGpuObject[] = [];
  const textures: FakeGpuObject[] = [];
  const writes: Array<{ size: number; offset: number }> = [];
  const device = {
    createBuffer: () => fakeObject(buffers),
    createTexture: () => fakeObject(textures),
    limits: coreLimits(),
    lost: new Promise<never>(() => undefined),
    queue: {
      writeBuffer: (_buffer: unknown, offset: number, data: unknown, _dataOffset?: number, size?: number) => {
        writes.push({ offset, size: size ?? (data as ArrayBuffer).byteLength });
      },
    },
  } as unknown as GPUDevice;
  return { device, buffers, textures, writes };
}

/* ------------------------------------------------------------------ */
/* Recording fake: enough GPUDevice to run the real driver code paths   */
/* ------------------------------------------------------------------ */

export type FakeLogEntry =
  | { t: 'scope'; action: 'push' | 'pop' }
  | { t: 'write'; offset: number; /** First 256 bytes of the write (a `Params` struct, a RasterPushConstant and the whole BakeParameters fit). */ head: Uint8Array; /** The buffer written (the fake's `{ descriptor }`). */ buffer: unknown }
  | { t: 'bind'; pass: 'compute' | 'render'; group: number; dynamic: number | undefined; /** The bind group object handed to setBindGroup. */ bindGroup: unknown }
  | { t: 'dispatch'; encoder: string | undefined; x: number; y: number }
  | { t: 'draw'; count: number; /** The pipeline bound for the draw (the fake's `{ descriptor }` render pipeline, if any). */ pipeline: unknown }
  | { t: 'renderPass'; encoder: string | undefined; descriptor: GPURenderPassDescriptor }
  | { t: 'copy'; texture: unknown } // readback copyTextureToBuffer
  | { t: 'copyTexture'; encoder: string | undefined; from: unknown; to: unknown } // copyTextureToTexture (layer gather)
  | { t: 'copyBuffer'; encoder: string | undefined; /** Bytes requested by copyBufferToBuffer. */ size: number }
  | { t: 'externalCopy'; /** Bytes of the destination texture. */ label: unknown } // queue.copyExternalImageToTexture (environment ImageBitmap)
  | { t: 'submit'; encoder: string | undefined }
  | { t: 'workDone' };

export interface FakeObject extends FakeGpuObject {
  descriptor?: unknown;
}

export interface FakeTexture extends FakeObject {
  descriptor: GPUTextureDescriptor;
  width: number;
  height: number;
  format: GPUTextureFormat;
  createView(view?: GPUTextureViewDescriptor): GPUTextureView & { texture: FakeTexture; view: GPUTextureViewDescriptor | undefined };
}

export interface FakeBuffer extends FakeObject {
  descriptor: GPUBufferDescriptor;
  mapAsync(mode: GPUMapModeFlags): Promise<undefined>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

export interface FakeGpuRecorder {
  device: GPUDevice;
  /** Every texture and buffer the bake created (registry-tracked or staging). */
  objects: FakeObject[];
  log: FakeLogEntry[];
  /** Textures by creation order. */
  textures: FakeTexture[];
  /** Buffers by creation order. */
  buffers: FakeBuffer[];
  /** Bind group layouts / bind groups / pipelines / shader modules in creation order. */
  bindGroupLayouts: GPUBindGroupLayoutDescriptor[];
  bindGroups: GPUBindGroupDescriptor[];
  pipelines: Array<GPURenderPipelineDescriptor | GPUComputePipelineDescriptor>;
  /** The device's enabled features (empty unless a test adds some). */
  features: Set<string>;
  /** Current device error-scope stack depth. */
  scopeDepth(): number;
  /** How often `device.destroy()` was called. */
  deviceDestroyed(): number;
  /** The next `popErrorScope` reports a validation error with this message. */
  failNextScope(message: string): void;
  /** Resolve `device.lost`; subsequent `onSubmittedWorkDone()` calls reject. */
  loseDevice(): void;
  /** Let an abandoned stage unwind (device-lost races leave one running). */
  settle(): Promise<void>;
}

/**
 * The overridable constants in the *interface* of a WGSL module for
 * `entryPoint`: those that a function reachable from the entry point uses.
 *
 * WebGPU drops an `override` that nothing reachable uses from the module's
 * interface, and a pipeline naming a constant outside the interface is
 * INVALID — silently: nothing throws, the dispatches simply never run. Dawn
 * only reports `Pipeline overridable constant "x" not found in [ShaderModule
 * …]` to the error scope. The SH-lightmap path's pack pass shipped with
 * exactly that fault, and every test against this fake passed: nothing here
 * looked at the shader. This is the missing rule, by a textual pass over the
 * resolved source (the repo's WGSL puts one top-level declaration per block).
 *
 * Limits, on purpose: a function parameter that shadows a global reads as a
 * use, and a multi-line initializer is not followed — both err towards
 * "in the interface", i.e. towards not reporting.
 */
export function shaderInterfaceOverrides(code: string, entryPoint = 'main'): Set<string> {
  const source = code.replace(/\/\/[^\n]*/g, ''); // comments may hold braces
  const identifiers = (text: string): Set<string> => new Set(text.match(/[A-Za-z_]\w*/g) ?? []);
  const functions = new Map<string, string>();
  for (const match of source.matchAll(/^fn\s+(\w+)[^{]*\{/gm)) {
    const open = match.index! + match[0].length; // just past the body's "{"
    let depth = 1;
    let end = open;
    for (; end < source.length && depth > 0; end++) {
      if (source[end] === '{') depth++;
      else if (source[end] === '}') depth--;
    }
    functions.set(match[1]!, source.slice(open, end - 1));
  }
  const globals = new Map<string, { rest: string; override: boolean }>();
  for (const match of source.matchAll(/^(?:@[^\n]*\s+)?(override|const|var(?:<[^>\n]*>)?)\s+(\w+)([^\n]*)/gm)) {
    globals.set(match[2]!, { rest: match[3]!, override: match[1] === 'override' });
  }
  // Functions reachable from the entry point, then the globals they read,
  // then what those globals read (a `const` built from an `override`).
  const reachable = new Set<string>([entryPoint]);
  const pending = [entryPoint];
  while (pending.length > 0) {
    const body = functions.get(pending.pop()!);
    if (body === undefined) continue;
    for (const id of identifiers(body)) {
      if (functions.has(id) && !reachable.has(id)) {
        reachable.add(id);
        pending.push(id);
      }
    }
  }
  const used = new Set<string>();
  for (const name of reachable) {
    const body = functions.get(name);
    if (body === undefined) continue;
    for (const id of identifiers(body)) {
      if (globals.has(id)) used.add(id);
    }
  }
  const globalsQueue = [...used];
  while (globalsQueue.length > 0) {
    const rest = globals.get(globalsQueue.pop()!)?.rest;
    if (rest === undefined) continue;
    for (const id of identifiers(rest)) {
      if (globals.has(id) && !used.has(id)) {
        used.add(id);
        globalsQueue.push(id);
      }
    }
  }
  return new Set([...used].filter((name) => globals.get(name)?.override === true));
}

/**
 * A permissive stand-in for a WebGPU device: every call the driver makes
 * exists and is recorded; nothing computes. Readbacks come back as zeros.
 */
export function recordingDevice(): FakeGpuRecorder {
  const objects: FakeObject[] = [];
  const textures: FakeTexture[] = [];
  const buffers: FakeBuffer[] = [];
  const log: FakeLogEntry[] = [];
  const bindGroupLayouts: GPUBindGroupLayoutDescriptor[] = [];
  const bindGroups: GPUBindGroupDescriptor[] = [];
  const pipelines: Array<GPURenderPipelineDescriptor | GPUComputePipelineDescriptor> = [];
  const features = new Set<string>();
  let scopeDepth = 0;
  let pendingError: string | null = null;
  /** Validation errors raised by the fake's own rules, oldest first; the next error scope reports them. */
  const validation: string[] = [];
  let lost = false;
  const destroyCount = { count: 0 };
  let resolveLost: (info: GPUDeviceLostInfo) => void = () => undefined;
  const lostPromise = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = resolve;
  });

  const track = <T extends FakeObject>(descriptor: unknown): T => {
    const obj = fakeObject(objects) as unknown as T;
    obj.descriptor = descriptor;
    return obj;
  };

  // Dawn's rule for pipeline constants (see shaderInterfaceOverrides): one
  // that the module's interface does not have invalidates the pipeline, and
  // the current error scope reports it.
  const checkConstants = (
    stage: { module?: unknown; entryPoint?: string; constants?: Record<string, number> } | undefined,
    pipelineLabel: string | undefined,
  ): void => {
    const module = stage?.module as { descriptor?: GPUShaderModuleDescriptor } | undefined;
    const code = module?.descriptor?.code;
    if (typeof code !== 'string') return;
    const names = Object.keys(stage!.constants ?? {});
    if (names.length === 0) return;
    const interface_ = shaderInterfaceOverrides(code, stage!.entryPoint ?? 'main');
    for (const name of names) {
      if (interface_.has(name)) continue;
      validation.push(
        `Pipeline overridable constant "${name}" not found in [ShaderModule "${module?.descriptor?.label ?? stage!.entryPoint ?? ''}"] ` +
          `(${pipelineLabel ?? 'pipeline'}; overrides in the interface: ${[...interface_].sort().join(', ') || 'none'}).`,
      );
    }
  };

  const makePass = (kind: 'compute' | 'render', encoderLabel: string | undefined) => {
    let pipeline: unknown;
    return {
      setPipeline: (bound: unknown) => {
        pipeline = bound;
      },
      setBindGroup: (index: number, bindGroup: unknown, dynamicOffsets?: number[]) => {
        log.push({ t: 'bind', pass: kind, group: index, dynamic: dynamicOffsets?.[0], bindGroup });
      },
      dispatchWorkgroups: (x: number, y = 1) => log.push({ t: 'dispatch', encoder: encoderLabel, x, y }),
      draw: (count: number) => log.push({ t: 'draw', count, pipeline }),
      end: () => undefined,
    };
  };

  const device = {
    features,
    pushErrorScope: () => {
      scopeDepth++;
      log.push({ t: 'scope', action: 'push' });
    },
    popErrorScope: async () => {
      scopeDepth--;
      log.push({ t: 'scope', action: 'pop' });
      const message = pendingError ?? validation.shift() ?? null;
      pendingError = null;
      return message === null ? null : { message };
    },
    createTexture: (descriptor: GPUTextureDescriptor): FakeTexture => {
      const texture = track<FakeTexture>(descriptor);
      texture.descriptor = descriptor;
      const size = descriptor.size as GPUExtent3DDict;
      texture.width = size.width ?? 0;
      texture.height = size.height ?? 0;
      texture.format = descriptor.format;
      texture.createView = (view?: GPUTextureViewDescriptor) =>
        ({ texture, view }) as unknown as GPUTextureView & { texture: FakeTexture; view: GPUTextureViewDescriptor | undefined };
      textures.push(texture);
      return texture;
    },
    createBuffer: (descriptor: GPUBufferDescriptor): FakeBuffer => {
      const buffer = track<FakeBuffer>(descriptor);
      buffer.descriptor = descriptor;
      buffer.mapAsync = async () => undefined;
      buffer.getMappedRange = () => new ArrayBuffer(descriptor.size);
      buffer.unmap = () => undefined;
      buffers.push(buffer);
      return buffer;
    },
    createSampler: (descriptor?: GPUSamplerDescriptor) => ({ descriptor }),
    createBindGroupLayout: (descriptor: GPUBindGroupLayoutDescriptor) => {
      bindGroupLayouts.push(descriptor);
      return { descriptor } as unknown as GPUBindGroupLayout;
    },
    createBindGroup: (descriptor: GPUBindGroupDescriptor) => {
      bindGroups.push(descriptor);
      return { descriptor } as unknown as GPUBindGroup;
    },
    createPipelineLayout: (descriptor: GPUPipelineLayoutDescriptor) => ({ descriptor }) as unknown as GPUPipelineLayout,
    createShaderModule: (descriptor: GPUShaderModuleDescriptor) => ({ descriptor }) as unknown as GPUShaderModule,
    createRenderPipeline: (descriptor: GPURenderPipelineDescriptor) => {
      pipelines.push(descriptor);
      for (const stage of [descriptor.vertex, descriptor.fragment]) {
        checkConstants(stage, descriptor.label);
      }
      return { descriptor } as unknown as GPURenderPipeline;
    },
    createComputePipeline: (descriptor: GPUComputePipelineDescriptor) => {
      pipelines.push(descriptor);
      checkConstants(descriptor.compute, descriptor.label);
      return { descriptor } as unknown as GPUComputePipeline;
    },
    createCommandEncoder: (descriptor?: GPUCommandEncoderDescriptor) => {
      const encoderLabel = descriptor?.label;
      return {
        beginComputePass: () => makePass('compute', encoderLabel),
        beginRenderPass: (descriptor: GPURenderPassDescriptor) => {
          log.push({ t: 'renderPass', encoder: encoderLabel, descriptor });
          return makePass('render', encoderLabel);
        },
        copyTextureToBuffer: (from: { texture?: unknown } | undefined) => log.push({ t: 'copy', texture: from?.texture }),
        copyTextureToTexture: (from: { texture?: unknown } | undefined, to: { texture?: unknown } | undefined) =>
          log.push({ t: 'copyTexture', encoder: encoderLabel, from: from?.texture, to: to?.texture }),
        copyBufferToBuffer: (_src: unknown, _srcOffset: number, _dst: unknown, _dstOffset: number, size: number) =>
          log.push({ t: 'copyBuffer', encoder: encoderLabel, size }),
        finish: () => ({ encoder: encoderLabel }),
      };
    },
    queue: {
      writeBuffer: (buffer: unknown, offset: number, data: ArrayBufferView | ArrayBuffer, dataOffset?: number, size?: number) => {
        const view = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        const start = dataOffset ?? 0;
        const head = view.slice(start, start + Math.min(256, size ?? view.byteLength - start));
        log.push({ t: 'write', offset, head, buffer });
      },
      writeTexture: () => undefined,
      copyExternalImageToTexture: (_src: unknown, dest: { texture?: FakeTexture }) => log.push({ t: 'externalCopy', label: dest.texture?.descriptor }),
      submit: (buffers: Array<{ encoder?: string }>) => {
        log.push({ t: 'submit', encoder: buffers[0]?.encoder });
      },
      onSubmittedWorkDone: async () => {
        log.push({ t: 'workDone' });
        if (lost) throw new Error('device lost');
      },
    },
    limits: coreLimits(),
    lost: lostPromise,
    destroy: () => {
      destroyCount.count++;
    },
  } as unknown as GPUDevice;

  return {
    device,
    objects,
    log,
    textures,
    buffers,
    bindGroupLayouts,
    bindGroups,
    pipelines,
    features,
    scopeDepth: () => scopeDepth,
    /** How often `device.destroy()` was called. */
    deviceDestroyed: () => destroyCount.count,
    failNextScope: (message) => {
      pendingError = message;
    },
    loseDevice: () => {
      lost = true;
      resolveLost({ reason: 'unknown', message: 'fake device lost' } as GPUDeviceLostInfo);
    },
    settle: async () => {
      for (let i = 0; i < 50 && scopeDepth > 0; i++) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    },
  };
}

/** One textured quad in the xy plane with explicit UV2. */
export function quadScene(extra: { lightmapSizeHint?: [number, number] } = {}): BakeScene {
  const scene = new BakeScene();
  scene.addMesh({
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
    // Godot winding: clockwise from +z.
    indices: new Uint32Array([0, 2, 1, 1, 2, 3]),
    uv2: new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
    ...extra,
  });
  return scene;
}

export interface OwnedDeviceOptions {
  /** The fake adapter's maximum limits (a test may raise the buffer sizes). */
  adapterLimits?: Record<string, number>;
  /** The fake device's limits (a test may lower one to exercise a gate). */
  deviceLimits?: Record<string, number>;
}

export interface OwnedDeviceOptions {
  /** The fake adapter's maximum limits (a test may raise the buffer sizes). */
  adapterLimits?: Record<string, number>;
  /** The fake device's limits (a test may lower one to exercise a gate). */
  deviceLimits?: Record<string, number>;
}

/** What a test can watch of a device the bake created. */
export interface OwnedDevice {
  /** How often the bake destroyed the device (a test may reset it). */
  destroyed: number;
  /** The device itself (a full recording fake — see `recordingDevice`). */
  readonly device: GPUDevice;
  /** The device the bake runs on, once requested. */
  readonly recorder: FakeGpuRecorder;
  /** Every `requestDevice` descriptor, in order. */
  readonly requested: GPUDeviceDescriptor[];
}

/**
 * Make `navigator.gpu` hand out a fake adapter whose `requestDevice` returns
 * a recording device, so a bake "creates" a device it owns; `run` can then
 * watch when the bake destroys it and what it asked for. Only does
 * something where node exposes a `navigator` without WebGPU (node ≥ 21).
 */
export function withOwnedDevice(run: (owned: OwnedDevice) => Promise<void>, options: OwnedDeviceOptions = {}): Promise<void> {
  const nav = globalThis.navigator as unknown as { gpu?: unknown };
  if (nav === undefined || navigator.gpu !== undefined) {
    return Promise.resolve(); // nothing to stub
  }
  const recorder = recordingDevice();
  Object.assign(recorder.device.limits, options.deviceLimits);
  const requested: GPUDeviceDescriptor[] = [];
  const owned: OwnedDevice = { destroyed: 0, device: recorder.device, recorder, requested };
  // Count the destroys on `owned` (a test may reset the counter).
  const innerDestroy = recorder.device.destroy.bind(recorder.device);
  (recorder.device as unknown as { destroy: () => void }).destroy = () => {
    owned.destroyed++;
    innerDestroy();
  };
  Object.defineProperty(navigator, 'gpu', {
    configurable: true,
    value: {
      requestAdapter: async () => ({
        requestDevice: async (descriptor?: GPUDeviceDescriptor) => {
          requested.push(descriptor ?? {});
          return recorder.device;
        },
        info: {},
        features: new Set(),
        limits: coreLimits(options.adapterLimits),
      }),
    },
  });
  return run(owned).finally(() => {
    Object.defineProperty(navigator, 'gpu', { configurable: true, value: undefined });
  });
}

/** A tracked fake texture of `format` with `layers` array layers (64×32). */
export function fakeTexture(recorder: FakeGpuRecorder, label: string, format: GPUTextureFormat, layers = 1): FakeTexture {
  return recorder.device.createTexture({
    label,
    size: { width: 64, height: 32, depthOrArrayLayers: layers },
    format,
    usage: 0,
  }) as unknown as FakeTexture;
}

/**
 * A GpuBake with only what the finishing stages touch: a 64×32 atlas of
 * `atlasSlices` slices, an empty acceleration structure (tests fill in the
 * per-slice counts) and a Params ring of `ringSlots` slots (default 2: small
 * enough to prove the stages mark it synced and batch by its capacity).
 */
export function fakeGpuBake(
  recorder: FakeGpuRecorder,
  atlasSize: [number, number],
  atlasSlices: number,
  ringSlots = 2,
): { gpu: GpuBake; registry: GpuResourceRegistry } {
  const registry = new GpuResourceRegistry(recorder.device);
  const gpu = {
    device: recorder.device,
    registry,
    atlasSize,
    atlasSlices,
    accel: { sliceSeamCount: [], sliceTriangleCount: [] } as unknown as GpuBake['accel'],
    bakeParameters: {} as GpuBakeParameters,
    albedoTex: fakeTexture(recorder, 'albedo', 'rgba8unorm'),
    emissionTex: fakeTexture(recorder, 'emission', 'rgba16float'),
    baseLayout: {} as GPUBindGroupLayout,
    baseBindGroup: {} as GPUBindGroup,
    ring: new ParamsRing(recorder.device, ringSlots, registry),
    paramsLayout: {} as GPUBindGroupLayout,
    paramsBindGroup: {} as GPUBindGroup,
    clusterAabbOffsetU32: 40,
  } as unknown as GpuBake;
  return { gpu, registry };
}

/** The texture behind a bind-group entry of a recorded descriptor (`index`-th bind group with that label). */
export function entryTexture(recorder: FakeGpuRecorder, label: string, index: number, binding: number): FakeTexture {
  const descriptor = recorder.bindGroups.filter((b) => b.label === label)[index]!;
  const resource = [...descriptor.entries].find((e) => e.binding === binding)!.resource as unknown as { texture: FakeTexture };
  return resource.texture;
}

/** The buffer behind a bind-group entry of a recorded descriptor. */
export function entryBuffer(recorder: FakeGpuRecorder, label: string, index: number, binding: number): FakeBuffer {
  const descriptor = recorder.bindGroups.filter((b) => b.label === label)[index]!;
  const resource = [...descriptor.entries].find((e) => e.binding === binding)!.resource as unknown as { buffer: FakeBuffer };
  return resource.buffer;
}

/** Replace the acceleration-structure worker with an inline build (same port, main thread). */
export function withFakeAccelWorker(run: () => Promise<void>): Promise<void> {
  const g = globalThis as unknown as { Worker?: unknown };
  const previous = g.Worker;
  class FakeWorker {
    private onMessage?: (event: MessageEvent<AccelResponseMessage>) => void;
    addEventListener(type: string, handler: (event: MessageEvent<AccelResponseMessage>) => void): void {
      if (type === 'message') this.onMessage = handler;
    }
    postMessage(request: AccelRequestMessage): void {
      const result = createAccelerationStructures(
        request.meshes,
        request.atlasSize,
        request.atlasSlices,
        request.probePositions,
        request.gridSize,
        request.clusterSize,
      );
      queueMicrotask(() =>
        this.onMessage?.({ data: { type: 'result', id: request.id, result } } as MessageEvent<AccelResponseMessage>),
      );
    }
    terminate(): void {}
  }
  g.Worker = FakeWorker;
  return run().finally(() => {
    if (previous === undefined) delete g.Worker;
    else g.Worker = previous;
  });
}
