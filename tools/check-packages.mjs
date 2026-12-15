#!/usr/bin/env node
/**
 * Check the published package builds (M6): import each package's `dist`
 * entry the way a consumer would, assert the public surface is there, and
 * that the worker URLs and bundled WGSL survived the build.
 *
 * Runs on the built `dist/` directories (`npm run build:packages` first).
 */

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const url = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));

async function check(name, run) {
  try {
    await run();
    console.log(`OK   ${name}`);
  } catch (error) {
    console.error(`FAIL ${name}: ${error instanceof Error ? error.message : error}`);
    process.exitCode = 1;
  }
}

const shaders = await import(new URL('../packages/shaders/dist/index.js', import.meta.url));
const core = await import(new URL('../packages/core/dist/index.js', import.meta.url));
const gbuffer = await import(new URL('../packages/gbuffer/dist/index.js', import.meta.url));
const unwrap = await import(new URL('../packages/unwrap/dist/index.js', import.meta.url));
const io = await import(new URL('../packages/io/dist/index.js', import.meta.url));

await check('@lightmapper/shaders: kernels are bundled WGSL text', () => {
  assert.equal(typeof shaders.lmPrimary, 'string');
  assert.match(shaders.lmPrimary, /fn main\(/);
  assert.match(shaders.lmCommonInc, /struct BakeParameters/);
  // The include resolver inlines on demand, as in dev.
  const resolved = shaders.resolveIncludes('#include "lm_params_inc.wgsl"\nfn main() {}');
  assert.match(resolved, /struct Params/);
  assert.doesNotMatch(resolved, /#include/);
  const text = readFileSync(url('packages/shaders/dist/index.js'), 'utf8');
  assert.doesNotMatch(text, /\?raw/, 'a ?raw import survived the build');
});

await check('@lightmapper/core: the API and the shader strings are in the bundle', () => {
  assert.equal(typeof core.Lightmapper, 'function');
  assert.equal(typeof core.bakeLightmap, 'function');
  assert.equal(typeof core.checkDeviceRequirements, 'function');
  assert.equal(core.f16ToF32(0x3c00), 1);
  // The WGSL is bundled in (core does not re-export it; it compiles it at bake time).
  const text = readFileSync(url('packages/core/dist/index.js'), 'utf8');
  assert.match(text, /struct BakeParameters/, 'the bundled shader sources are missing');
});

await check('@lightmapper/core: the worker URL points at a built file', () => {
  const text = readFileSync(url('packages/core/dist/index.js'), 'utf8');
  assert.match(text, /new URL\("\.\/worker\.js", import\.meta\.url\)/);
  assert.ok(existsSync(url('packages/core/dist/worker.js')), 'dist/worker.js is missing');
});

await check('@lightmapper/gbuffer: renders the material products', () => {
  assert.equal(typeof gbuffer.renderMaterialOnUv2, 'function');
  const images = gbuffer.renderMaterialOnUv2(
    { positions: new Float32Array(18), uv2: new Float32Array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]), triangleCount: 2 },
    { baseColor: [0, 1, 0], metallic: 0.5 },
    { width: 4, height: 4 },
  );
  // albedo = baseColor × (1 − metallic) = (0, 0.5, 0) in the covered corner texel.
  assert.equal(images.albedo.data[0], 0);
  assert.equal(images.albedo.data[1], Math.round(0.5 * 255));
});

await check('@lightmapper/unwrap: the importer path and its worker are built', () => {
  assert.equal(typeof unwrap.unwrapForLightmap, 'function');
  assert.equal(typeof unwrap.UnwrapWorker, 'function');
  const text = readFileSync(url('packages/unwrap/dist/index.js'), 'utf8');
  assert.match(text, /new URL\("\.\/worker\.js", import\.meta\.url\)/);
  assert.ok(existsSync(url('packages/unwrap/dist/worker.js')), 'dist/worker.js is missing');
});

await await check('@lightmapper/io: loads a glTF document through the built packages', async () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const bytes = Buffer.from(positions.buffer).toString('base64');
  const document = {
    asset: { version: '2.0' },
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    buffers: [{ byteLength: 36, uri: `data:application/octet-stream;base64,${bytes}` }],
    bufferViews: [{ buffer: 0, byteLength: 36 }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
  };
  const imported = await io.loadGltf(JSON.stringify(document), { lightmapUv: 'never' });
  assert.equal(imported.meshCount, 1);
  assert.equal(imported.scene.meshes.length, 1);
  assert.equal(imported.scene.resolveMesh(0).triangleCount, 1);
  // A triangle without normals gets flat ones (glTF §3.7.2.1).
  assert.equal(imported.scene.resolveMesh(0).normals.length, 9);
});
// `check` already printed the async one's result; surface a failure exit code.
