/**
 * Capability gates — what a device must provide for the bake driver, and
 * what one bake additionally needs from it (M6).
 *
 * Not a port. Upstream checks nothing: `Lightmapper::create()` instantiates
 * `LightmapperRD` whenever the module is built
 * (godot/modules/lightmapper_rd/register_types.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0), and its uploads are assumed to
 * fit the device — RenderingDevice reports an error where Vulkan would
 * reject the buffer. WebGPU reports a validation error *without throwing*
 * (playbook §5.10): a device below a limit, or a buffer above one, bakes
 * "successfully" to empty textures. The gates therefore run before any GPU
 * allocation and fail with a typed error that names the limit.
 *
 * Pure functions over a limits object: unit-testable without a device.
 */

import { GRID_SIZE } from '../accel/accel.js';
import { align256 } from './readback.js';

/**
 * A WebGPU limit by name — the numeric members of `GPUSupportedLimits` /
 * `GPULimits`, spelled out (their type also carries a brand key, which is
 * no limit).
 */
export type GpuLimitName =
  | 'maxBindGroups'
  | 'maxTextureDimension1D'
  | 'maxTextureDimension2D'
  | 'maxTextureDimension3D'
  | 'maxTextureArrayLayers'
  | 'maxColorAttachmentBytesPerSample'
  | 'maxStorageBuffersPerShaderStage'
  | 'maxStorageTexturesPerShaderStage'
  | 'maxSampledTexturesPerShaderStage'
  | 'maxSamplersPerShaderStage'
  | 'maxUniformBuffersPerShaderStage'
  | 'maxComputeWorkgroupSizeX'
  | 'maxComputeWorkgroupSizeY'
  | 'maxComputeWorkgroupSizeZ'
  | 'maxComputeInvocationsPerWorkgroup'
  | 'maxStorageBufferBindingSize'
  | 'maxBufferSize';

/**
 * The device limits the driver relies on, with the number it needs of each.
 * Every value is WebGPU's *core default* for that limit — the driver was
 * designed against the guaranteed minimums (ADR-0005 keeps the probe kernel
 * at exactly eight storage buffers) — so a conformant device always passes;
 * a device created with lowered `requiredLimits` may not. `why` says where
 * the number comes from, for the error message.
 */
export const BAKE_DEVICE_REQUIREMENTS: Readonly<Partial<Record<GpuLimitName, { required: number; why: string }>>> = {
  maxBindGroups: {
    required: 3,
    why: 'every kernel binds three groups: the shared base set, its own I/O and the Params ring (ADR-0003)',
  },
  maxTextureDimension3D: {
    required: GRID_SIZE,
    why: `the acceleration grid is a ${GRID_SIZE}³ rg32uint texture`,
  },
  maxColorAttachmentBytesPerSample: {
    required: 32,
    why: 'G-buffer pass A renders position and unocclude, rgba32f each (ADR-0004)',
  },
  maxStorageBuffersPerShaderStage: {
    required: 8,
    why: 'the base set binds seven storage buffers and the light-probe kernel an eighth (ADR-0005)',
  },
  maxStorageTexturesPerShaderStage: {
    required: 3,
    why: 'the direct-light pass writes dest_light, accum_light and the shadowmask',
  },
  maxSampledTexturesPerShaderStage: {
    // WebGPU counts float textures and samplers together.
    required: 9,
    why: 'the bounce pass samples the base set (albedo, emission, two samplers) and five textures of its own',
  },
  maxSamplersPerShaderStage: {
    required: 2,
    why: 'the base set declares a linear and an area-light sampler',
  },
  maxUniformBuffersPerShaderStage: {
    required: 3,
    why: 'BakeParameters, the Params ring and the denoiser parameters',
  },
  maxComputeWorkgroupSizeX: {
    required: 64,
    why: 'the light-probe kernel runs 64 × 1',
  },
  maxComputeWorkgroupSizeY: {
    required: 8,
    why: 'every other kernel runs 8 × 8',
  },
  maxComputeInvocationsPerWorkgroup: {
    required: 64,
    why: 'the largest workgroup is 8 × 8 (light probes: 64 × 1)',
  },
};

/** One unmet requirement or need. */
export interface BakeLimitProblem {
  limit: GpuLimitName;
  required: number;
  available: number;
  /** A sentence for a person: what is short, by how much, and why it matters. */
  message: string;
}

/** Any object with numeric limits — a device's, an adapter's, or a test's. */
export type LimitsLike = Partial<Record<GpuLimitName, number>>;

function formatBytes(bytes: number): string {
  if (bytes % (1024 * 1024 * 1024) === 0) return `${bytes / (1024 * 1024 * 1024)} GiB`;
  if (bytes % (1024 * 1024) === 0) return `${bytes / (1024 * 1024)} MiB`;
  if (bytes % 1024 === 0) return `${bytes / 1024} KiB`;
  return `${bytes} B`;
}

function problem(limit: GpuLimitName, required: number, available: number | undefined, why: string): BakeLimitProblem {
  const isBytes = limit === 'maxStorageBufferBindingSize' || limit === 'maxBufferSize';
  const have = available === undefined ? 'not reported' : isBytes ? formatBytes(available) : String(available);
  const need = isBytes ? formatBytes(required) : String(required);
  return {
    limit,
    required,
    available: available ?? Number.NaN,
    message: `${limit} is ${have} on this device; the bake needs ${need} — ${why}.`,
  };
}

/**
 * Gate 1 — the device: are all limits the driver relies on at least at the
 * required number? Checked once per bake, before any GPU allocation.
 */
export function checkDeviceRequirements(limits: LimitsLike): BakeLimitProblem[] {
  const problems: BakeLimitProblem[] = [];
  for (const [limit, { required, why }] of Object.entries(BAKE_DEVICE_REQUIREMENTS) as Array<[GpuLimitName, { required: number; why: string }]>) {
    const available = limits[limit];
    if (available === undefined || available < required) {
      problems.push(problem(limit, required, available, why));
    }
  }
  return problems;
}

/** What one bake needs from its device, beyond the requirements above. */
export interface BakeNeeds {
  /** Atlas slices × layers per slice (4 with SH lightmaps): the texture arrays' depth. */
  atlasLayers: number;
  /** The largest buffer the bake binds as storage (the vertex buffer, usually). */
  largestStorageBuffer: number;
  /** The largest buffer the bake allocates at all — the readback staging of the widest slice. */
  largestBuffer: number;
}

/** The storage buffers `createGpuBake` binds, by byte size (a bake's needs, part 1). */
export interface BakeBufferSizes {
  vertices: number;
  triangles: number;
  triangleIndices: number;
  lights: number;
  seams: number;
  probes: number;
  clusterData: number;
  /** The light-probe SH accumulator: probes × 144 B (`PROBE_BUFFER_STRIDE`). */
  probeSh: number;
}

/**
 * Collect a bake's needs: the atlas's layer count, its largest storage
 * buffer, and the staging buffer the widest readback needs (position is
 * rgba32f, rows padded to 256 B — `readbackSlice`).
 */
export function bakeNeeds(
  atlasSize: readonly [number, number],
  atlasLayers: number,
  buffers: BakeBufferSizes,
): BakeNeeds {
  const storage = Math.max(
    buffers.vertices,
    buffers.triangles,
    buffers.triangleIndices,
    buffers.lights,
    buffers.seams,
    Math.max(16, buffers.probes), // WebGPU buffers have a 16-byte minimum
    buffers.clusterData,
    buffers.probeSh,
  );
  return {
    atlasLayers,
    largestStorageBuffer: storage,
    largestBuffer: Math.max(storage, align256(atlasSize[0] * 16) * atlasSize[1]),
  };
}

/**
 * Gate 2 — the bake: does the device have room for what this scene needs?
 * Returns one problem per unmet need.
 */
export function checkBakeNeeds(limits: LimitsLike, needs: BakeNeeds): BakeLimitProblem[] {
  const problems: BakeLimitProblem[] = [];
  if ((limits.maxTextureArrayLayers ?? 0) < needs.atlasLayers) {
    problems.push(
      problem(
        'maxTextureArrayLayers',
        needs.atlasLayers,
        limits.maxTextureArrayLayers,
        'the atlas is a texture array with one layer per slice (four with SH lightmaps); fewer or smaller meshes would need fewer',
      ),
    );
  }
  if ((limits.maxStorageBufferBindingSize ?? 0) < needs.largestStorageBuffer) {
    problems.push(
      problem(
        'maxStorageBufferBindingSize',
        needs.largestStorageBuffer,
        limits.maxStorageBufferBindingSize,
        'the geometry, light and cluster buffers are bound as storage; split the scene, or request a higher limit when the device is created (`Lightmapper({ maxStorageBufferBindingSize })`)',
      ),
    );
  }
  if ((limits.maxBufferSize ?? 0) < needs.largestBuffer) {
    problems.push(
      problem(
        'maxBufferSize',
        needs.largestBuffer,
        limits.maxBufferSize,
        'the largest buffer of this bake (its geometry, or the staging buffer of the widest atlas readback)',
      ),
    );
  }
  return problems;
}

/** Join problems into one explanation (the `message` of a typed failure). */
export function describeLimitProblems(problems: readonly BakeLimitProblem[]): string {
  return problems.map((p) => p.message).join(' ');
}
