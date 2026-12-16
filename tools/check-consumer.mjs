#!/usr/bin/env node
/**
 * Consumer smoke test from the publishable tarballs (ADR-0025):
 *   1. `npm pack` all five packages into a temp directory,
 *   2. `npm install` those tarballs into a clean temp project,
 *   3. run `node import-check.mjs` — resolution through `exports` in Node,
 *   4. run `tsc` on a consumer file — declarations resolve without adding
 *      `@webgpu/types` to the consumer's `tsconfig`,
 *   5. `vite build` a tiny page — the worker URLs, `xatlas-wasm` wasm asset,
 *      bundled WGSL and dynamic `@lightmapper/gbuffer` import all survive
 *      the real published package layout.
 *
 * Run `npm run build:packages` first. Set `KEEP_CONSUMER=1` to keep the
 * temp directory for debugging.
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const packages = ['shaders', 'gbuffer', 'unwrap', 'core', 'io'];

function run(command, args, options = {}) {
  try {
    return execFileSync(command, args, {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      ...options,
    });
  } catch (error) {
    const stdout = error.stdout?.toString() ?? '';
    const stderr = error.stderr?.toString() ?? '';
    throw new Error(`${command} ${args.join(' ')} failed:\n${stdout}${stderr}`.trim());
  }
}

function walk(dir, out = []) {
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) walk(path, out);
    else out.push(path);
  }
  return out;
}

const work = mkdtempSync(join(tmpdir(), 'lightmapper-consumer-'));
const tarballsDir = join(work, 'tarballs');
const projectDir = join(work, 'project');
mkdirSync(tarballsDir, { recursive: true });
mkdirSync(projectDir, { recursive: true });

try {
  console.log(`[consumer] packing into ${work}`);

  const tarballs = {};
  for (const name of packages) {
    const output = run('npm', ['pack', '--pack-destination', tarballsDir, '--json'], {
      cwd: root(`packages/${name}`),
    });
    const [info] = JSON.parse(output);
    tarballs[info.name] = join(tarballsDir, info.filename);
    console.log(`[consumer] packed ${info.name}@${info.version} (${info.filename})`);
  }

  writeFileSync(
    join(projectDir, 'package.json'),
    `${JSON.stringify(
      {
        name: 'lightmapper-consumer-smoke',
        private: true,
        type: 'module',
        dependencies: Object.fromEntries(Object.entries(tarballs).map(([name, tgz]) => [name, `file:${tgz}`])),
      },
      null,
      2,
    )}\n`,
  );

  console.log('[consumer] installing tarballs in a clean project');
  run('npm', ['install', '--no-audit', '--no-fund', '--ignore-scripts', '--loglevel=error'], {
    cwd: projectDir,
  });

  // 1. Node resolution through `exports`, worker assets present.
  writeFileSync(
    join(projectDir, 'import-check.mjs'),
    `import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import * as core from '@lightmapper/core';
import * as io from '@lightmapper/io';
import * as gbuffer from '@lightmapper/gbuffer';
import * as unwrap from '@lightmapper/unwrap';
import * as shaders from '@lightmapper/shaders';

assert.equal(typeof core.Lightmapper, 'function');
assert.equal(typeof core.bakeLightmap, 'function');
assert.equal(typeof io.loadGltf, 'function');
assert.equal(typeof gbuffer.renderMaterialOnUv2, 'function');
assert.equal(typeof unwrap.unwrapForLightmap, 'function');
assert.equal(typeof unwrap.UnwrapWorker, 'function');
assert.match(shaders.lmPrimary, /fn main\\(/);
assert.match(shaders.resolveIncludes('#include "lm_params_inc.wgsl"\\nfn main() {}'), /struct Params/);

for (const pkg of ['core', 'unwrap']) {
  const pkgJsonUrl = import.meta.resolve(\`@lightmapper/\${pkg}/package.json\`);
  const worker = fileURLToPath(new URL('./dist/worker.js', pkgJsonUrl));
  assert.ok(existsSync(worker), \`\${pkg} worker.js missing at \${worker}\`);
}
console.log('node import-check OK');
`,
  );
  console.log('[consumer] checking Node ESM resolution + workers');
  console.log(run(process.execPath, ['import-check.mjs'], { cwd: projectDir }).trim());

  // 2. TypeScript consumer: no manual @webgpu/types entry, strict.
  writeFileSync(
    join(projectDir, 'tsconfig.json'),
    `${JSON.stringify(
      {
        compilerOptions: {
          target: 'ES2022',
          module: 'ESNext',
          moduleResolution: 'Bundler',
          lib: ['ES2022', 'DOM', 'DOM.Iterable'],
          strict: true,
          noEmit: true,
          skipLibCheck: false,
          types: [],
        },
        include: ['consumer.ts'],
      },
      null,
      2,
    )}\n`,
  );
  writeFileSync(
    join(projectDir, 'consumer.ts'),
    `import {
  Lightmapper,
  BakeScene,
  bakeGBuffer,
  bakeDirectLight,
  bakeIndirectLight,
  bakeLightmap,
  blitMeshesIntoAtlas,
  checkDeviceRequirements,
  compareWithNative,
  createAccelerationStructures,
  describeLimitProblems,
  drawRgba8ToCanvas,
  f16ToF32,
  f32ToF16,
  flatFaceNormal,
  lightToPngBlob,
  lightToPreview,
  probeIrradiance,
  probeIrradianceOverPi,
  toneMapRgb,
  type BakeError,
  type BakeLightmapOptions,
  type BakeLightmapResult,
  type BakedLightProbes,
  type GltfLikeMaterial,
  type MeshInput,
  type MeshRect,
  type ReadbackImage16F,
} from '@lightmapper/core';
import {
  GltfError,
  browserImageDecoder,
  loadGltf,
  parseRadianceHdr,
  type DecodedImage,
  type GltfImport,
  type GltfImportOptions,
  type ImageDecoder,
} from '@lightmapper/io';
import {
  renderMaterialOnUv2,
  type ColorRgb,
  type MaterialImages,
  type MaterialTexture,
  type Uv2Mesh,
} from '@lightmapper/gbuffer';
import {
  GODOT_CHART_OPTIONS,
  UnwrapWorker,
  godotPackOptions,
  unwrapForLightmap,
  unwrapMesh,
  unwrapSoup,
  type LightmapUnwrapped,
  type UnwrapInput,
  type UnwrapResult,
} from '@lightmapper/unwrap';
import { lmPrimary, lmSecondary, resolveIncludes } from '@lightmapper/shaders';

// GPUDevice/GPUAdapter must resolve without the consumer listing @webgpu/types.
export function makeBaker(device?: GPUDevice): Lightmapper {
  return new Lightmapper(device ? { device } : {});
}
export async function prepare(baker: Lightmapper): Promise<void> {
  const result = await baker.prepare();
  if (!result.ok) throw new Error(result.error);
  const device: GPUDevice = result.device;
  device.destroy();
}
export function useCore(scene: BakeScene, options: BakeLightmapOptions): Promise<BakeLightmapResult> {
  return bakeLightmap(scene, options);
}
export async function useMore(scene: BakeScene): Promise<void> {
  await bakeGBuffer(scene);
  await bakeDirectLight(scene);
  await bakeIndirectLight(scene);
  void [blitMeshesIntoAtlas, checkDeviceRequirements, compareWithNative, createAccelerationStructures,
    describeLimitProblems, drawRgba8ToCanvas, f16ToF32, f32ToF16, flatFaceNormal, lightToPngBlob,
    lightToPreview, probeIrradiance, probeIrradianceOverPi, toneMapRgb];
  void [GltfError, browserImageDecoder, loadGltf, parseRadianceHdr, renderMaterialOnUv2, GODOT_CHART_OPTIONS,
    UnwrapWorker, godotPackOptions, unwrapForLightmap, unwrapMesh, unwrapSoup, lmPrimary, lmSecondary,
    resolveIncludes];
}
export type AllTypes = [
  BakeError, BakeLightmapResult, BakedLightProbes, GltfLikeMaterial, MeshInput, MeshRect,
  ReadbackImage16F, DecodedImage, GltfImport, GltfImportOptions, ImageDecoder, ColorRgb,
  MaterialImages, MaterialTexture, Uv2Mesh, LightmapUnwrapped, UnwrapInput, UnwrapResult,
];
`,
  );
  console.log('[consumer] typechecking consumer.ts');
  const tsc = root('node_modules/typescript/bin/tsc');
  run(process.execPath, [tsc, '-p', 'tsconfig.json'], { cwd: projectDir });
  console.log('[consumer] tsc OK');

  // 3. Vite build of a browser consumer (workers, wasm, bundled WGSL).
  writeFileSync(
    join(projectDir, 'index.html'),
    `<!doctype html><html><body><script type="module" src="/src/main.ts"></script></body></html>\n`,
  );
  mkdirSync(join(projectDir, 'src'), { recursive: true });
  writeFileSync(
    join(projectDir, 'src/main.ts'),
    `import { Lightmapper, BakeScene, lightToPreview, probeIrradiance } from '@lightmapper/core';
import { loadGltf } from '@lightmapper/io';
import { UnwrapWorker, unwrapForLightmap } from '@lightmapper/unwrap';
import { renderMaterialOnUv2 } from '@lightmapper/gbuffer';
import { lmPrimary } from '@lightmapper/shaders';

const baker = new Lightmapper();
const unwrap = new UnwrapWorker();
export const smoke = {
  baker,
  unwrap,
  loadGltf,
  unwrapForLightmap,
  renderMaterialOnUv2,
  lightToPreview,
  probeIrradiance,
  BakeScene,
  shaderLength: lmPrimary.length,
};
(window as unknown as { __smoke: unknown }).__smoke = smoke;
`,
  );
  writeFileSync(
    join(projectDir, 'vite.config.mjs'),
    `export default { base: './', build: { target: 'es2022', outDir: 'dist' } };\n`,
  );
  console.log('[consumer] Vite build');
  const vite = root('node_modules/vite/bin/vite.js');
  run(process.execPath, [vite, 'build'], { cwd: projectDir });

  const outFiles = walk(join(projectDir, 'dist'));
  const outNames = outFiles.map((file) => file.slice(projectDir.length + 1));
  const wasmFiles = outFiles.filter((file) => file.endsWith('.wasm'));
  assert.ok(wasmFiles.length > 0, `no .wasm asset emitted by Vite (got ${outNames.join(', ')})`);
  const jsText = outFiles
    .filter((file) => file.endsWith('.js'))
    .map((file) => readFileSync(file, 'utf8'))
    .join('\n');
  assert.match(jsText, /struct BakeParameters/, 'bundled WGSL missing from the Vite output');
  const workerChunks = outNames.filter((name) => /worker/i.test(name));
  assert.ok(workerChunks.length >= 2, `expected emitted worker chunks, got ${outNames.join(', ')}`);
  console.log(`[consumer] Vite build OK (${outNames.length} files, wasm: ${wasmFiles.length}, workers: ${workerChunks.length})`);

  console.log('Consumer smoke test passed.');
} finally {
  if (process.env.KEEP_CONSUMER === '1') {
    console.log(`[consumer] kept temp project at ${projectDir}`);
  } else {
    rmSync(work, { recursive: true, force: true });
  }
}
