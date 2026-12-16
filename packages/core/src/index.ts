/**
 * `@lightmapper/core` — public API.
 *
 * This entry point is curated (ADR-0025): only the baking API, the scene
 * model, output helpers and the documented diagnostic/CPU-pipeline helpers
 * are exported. Driver internals (stages, bind groups, resource registry,
 * GPU wire layouts, workers) are not part of the public surface.
 *
 * WebGPU types (`GPUDevice`, …) are part of the public API; the
 * triple-slash reference makes consumers pick up `@webgpu/types` through
 * this package's dependency (no extra `types` entry needed).
 */
/// <reference types="@webgpu/types" />

/* High-level baking API ------------------------------------------------ */
export {
  Lightmapper,
  type LightmapperOptions,
  type LightmapperBakeResult,
  type PrepareResult,
} from './driver/lightmapper.js';
export {
  bakeGBuffer,
  bakeDirectLight,
  bakeIndirectLight,
  bakeLightmap,
  DEFAULT_BOUNCES,
  DEFAULT_LIGHTMAP_SIZE,
  MAX_BOUNCES,
  MAX_TRANSPARENCY_RAYS,
  type BakeGBufferOptions,
  type BakeDirectLightOptions,
  type BakeIndirectLightOptions,
  type BakeLightmapOptions,
  type BakeGBufferError,
  type BakeError,
  type BakeFailure,
  type BakeGBufferResult,
  type BakeDirectLightResult,
  type BakeIndirectLightResult,
  type BakeLightmapResult,
  type MeshRect,
} from './driver/bake.js';
export {
  QUALITY_RAY_COUNT,
  type BakeQuality,
} from './driver/stages/direct-light.js';
export {
  QUALITY_PROBE_RAY_COUNT,
  type BakedLightProbes,
} from './driver/stages/light-probes.js';

/* Scene model ---------------------------------------------------------- */
export { BakeScene, DEFAULT_TEXEL_SIZE, flatFaceNormal, type ResolvedMesh } from './scene/bake-scene.js';
export {
  GENERATE_PROBES_SUBDIV,
  type AlbedoOnUv2Image,
  type ColorRgb,
  type CullMode,
  type DirectionalLightInput,
  type EmissionOnUv2Image,
  type Environment,
  type EnvironmentPanorama,
  type GenerateProbesMode,
  type GltfLikeMaterial,
  type Mat3,
  type MeshInput,
  type OmniLightInput,
  type SceneLight,
  type SpotLightInput,
} from './scene/types.js';
export { SH_COEFFICIENT_NAMES, probeIrradiance, probeIrradianceOverPi } from './scene/probe-sh.js';
export type { Aabb } from './math/aabb.js';
export type { Vec2, Vec3 } from './layout/structs.js';

/* Output helpers and types -------------------------------------------- */
export type {
  ReadbackImage16F,
  ReadbackImage32F,
  ReadbackImage8,
  ReadbackImageR8,
} from './driver/readback.js';
export { f16ToF32, f32ToF16 } from './math/float16.js';
export {
  drawRgba8ToCanvas,
  indirectLightToPreview,
  lightExportToPreview,
  lightStats,
  lightToPngBlob,
  lightToPreview,
  normalToPreview,
  positionToPreview,
  rgba8ToPngDataUrl,
  shadowmaskToPngBlob,
  shadowmaskToPreview,
  toneMapRgb,
  unoccludeToPreview,
  type Rgba8Image,
} from './driver/preview.js';
export {
  NATIVE_DIFFERENCE_GAIN,
  compareWithNative,
  type NativeComparison,
} from './driver/compare.js';

/* Capability checks ---------------------------------------------------- */
export {
  BAKE_DEVICE_REQUIREMENTS,
  checkDeviceRequirements,
  describeLimitProblems,
  type BakeLimitProblem,
  type GpuLimitName,
  type LimitsLike,
} from './driver/capabilities.js';

/* CPU data-plane helpers (diagnostics / custom pipelines) -------------- */
export {
  blitMeshesIntoAtlas,
  type AtlasLayoutError,
  type AtlasLayoutResult,
  type AtlasSlot,
} from './atlas/pack.js';
export {
  createAccelerationStructures,
  type AccelMesh,
  type AccelStructures,
} from './accel/accel.js';
