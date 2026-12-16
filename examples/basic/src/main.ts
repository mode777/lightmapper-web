/**
 * Minimal consumer of the published package entry points:
 * `@lightmapper/core` only (no glTF from a file — see `@lightmapper/io` for
 * that). It builds a tiny two-wall corner in `BakeScene`, bakes it with the
 * `Lightmapper` class, and draws the tone-mapped lightmap slice to a canvas.
 */

import {
  BakeScene,
  Lightmapper,
  drawRgba8ToCanvas,
  lightToPreview,
  toneMapRgb,
  type MeshInput,
} from '@lightmapper/core';

const status = document.getElementById('status')!;
const out = document.getElementById('out')!;
const button = document.getElementById('bake') as HTMLButtonElement;
const canvas = document.getElementById('preview') as HTMLCanvasElement;

/** A unit quad from four corners, clockwise seen from its front side (Godot winding). */
function quad(corners: readonly [number, number, number][]): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array(corners.flat());
  // 0,1,2 and 0,2,3 — counter-clockwise in the input order, so reverse each
  // triangle to match this library's clockwise-front convention (ADR-0014).
  return { positions, indices: new Uint32Array([0, 2, 1, 0, 3, 2]) };
}

function buildScene(): BakeScene {
  const scene = new BakeScene();
  // Floor (y = 0), facing up.
  const floor = quad([
    [-1, 0, -1],
    [-1, 0, 1],
    [1, 0, 1],
    [1, 0, -1],
  ]);
  // Back wall (z = -1), facing +z.
  const wall = quad([
    [-1, 0, -1],
    [1, 0, -1],
    [1, 2, -1],
    [-1, 2, -1],
  ]);
  const mesh = (q: ReturnType<typeof quad>, uv2: Float32Array): MeshInput => ({
    ...q,
    uv2,
    material: { baseColor: [0.8, 0.8, 0.8] },
    lightmapSizeHint: [64, 64],
  });
  // Each quad has its own 0–1 UV chart; the atlas packer puts them side by side.
  const chart = new Float32Array([0, 0, 0, 1, 1, 1, 1, 0]);
  scene.addMesh(mesh(floor, chart));
  scene.addMesh(mesh(wall, chart));
  scene.addOmniLight({ position: [-0.35, 1.6, -0.35], color: [1, 0.85, 0.7], energy: 3, range: 6, size: 0.15 });
  scene.addDirectionalLight({ direction: [0.3, -1, 0.2], color: [0.25, 0.35, 0.5], energy: 0.5 });
  scene.generateProbes('subdiv_4');
  return scene;
}

button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    status.textContent = 'preparing WebGPU device…';
    const baker = new Lightmapper();
    const prepared = await baker.prepare();
    if (!prepared.ok) {
      status.textContent = `WebGPU unavailable: ${prepared.error}`;
      return;
    }
    status.textContent = 'baking…';
    const result = await baker.bake(buildScene(), {
      quality: 'low',
      bounces: 2,
      atlasMaxSize: 512,
      onProgress: (fraction, message) => {
        status.textContent = `${message} (${Math.round(fraction * 100)}%)`;
        return true;
      },
    });
    if (!result.ok) {
      status.textContent = `bake failed: ${result.error}${result.message ? ` — ${result.message}` : ''}`;
      return;
    }
    const preview = lightToPreview(result.lightmaps[0]!, 1.5);
    canvas.width = preview.width;
    canvas.height = preview.height;
    canvas.hidden = false;
    drawRgba8ToCanvas(canvas.getContext('2d')!, preview);
    const [r, g, b] = toneMapRgb([1, 0.5, 0.2], 1.5);
    out.textContent = JSON.stringify(
      {
        atlas: result.atlasSize,
        slices: result.atlasSlices,
        meshRects: result.meshRects,
        probeCount: result.probes ? result.probes.positions.length / 3 : 0,
        warnings: result.warnings,
        sampleToneMap: [r, g, b],
      },
      null,
      2,
    );
    status.textContent = 'done';
    result.destroy();
    baker.destroy();
  } catch (error) {
    status.textContent = `error: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    button.disabled = false;
  }
});
