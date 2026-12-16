/**
 * Test-only re-export of every internal module (the pre-ADR-0025 `export *`
 * surface). Unit tests that exercise driver internals import from here;
 * `public-api.test.ts` pins the curated public entry point instead.
 */
export * from '../src/math/hash.js';
export * from '../src/math/aabb.js';
export * from '../src/math/geometry3d.js';
export * from '../src/math/bits.js';
export * from '../src/math/float16.js';
export * from '../src/layout/structs.js';
export * from '../src/scene/types.js';
export * from '../src/scene/lights.js';
export * from '../src/scene/probes.js';
export * from '../src/scene/probe-sh.js';
export * from '../src/scene/bake-scene.js';
export * from '../src/atlas/stb-rect-pack.js';
export * from '../src/atlas/pack.js';
export * from '../src/atlas/blit.js';
export * from '../src/accel/sort-array.js';
export * from '../src/accel/accel.js';
export * from '../src/accel/accel-worker-client.js';
export * from '../src/driver/gpu-constants.js';
export * from '../src/driver/device.js';
export * from '../src/driver/capabilities.js';
export * from '../src/driver/registry.js';
export * from '../src/driver/params-ring.js';
export * from '../src/driver/bind-groups.js';
export * from '../src/driver/error-scope.js';
export * from '../src/driver/gpu-bake.js';
export * from '../src/driver/readback.js';
export * from '../src/driver/preview.js';
export * from '../src/driver/compare.js';
export * from '../src/driver/stages/gbuffer.js';
export * from '../src/driver/stages/direct-light.js';
export * from '../src/driver/stages/indirect-light.js';
export * from '../src/driver/stages/light-probes.js';
export * from '../src/driver/stages/pack-l1.js';
export * from '../src/driver/stages/denoise.js';
export * from '../src/driver/stages/dilate.js';
export * from '../src/driver/stages/blendseams.js';
export * from '../src/driver/bake.js';
export * from '../src/driver/lightmapper.js';
