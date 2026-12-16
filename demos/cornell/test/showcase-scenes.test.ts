/// <reference types="node" />
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { blitMeshesIntoAtlas, createAccelerationStructures, type BakeScene } from '@lightmapper/core';
import { loadGltf, parseRadianceHdr } from '@lightmapper/io';
import { unwrapForLightmap } from '@lightmapper/unwrap';
import {
  createSkyPanorama,
  finishSuzanneHdriScene,
  sponzaScene,
} from '../src/showcase/scenes.js';
import { panoramaPreviewDataUrl, sceneEnvironmentPanorama } from '../src/showcase/backdrop.js';

const publicPath = (relative: string): string => fileURLToPath(new URL(`../public/${relative}`, import.meta.url));

/** Run the CPU data plane (atlas layout + acceleration structure) at a given atlas limit. */
function cpuPipeline(scene: BakeScene, maxTextureSize = 1024) {
  const meshes = scene.resolveMeshes();
  const sizes = meshes.map((mesh) => {
    const [w, h] = mesh.lightmapSizeHint ?? [64, 64];
    return { width: w, height: h };
  });
  const layout = blitMeshesIntoAtlas(sizes, {
    maxTextureSize,
    deviceMaxTextureSize: 8192,
    denoiserRange: 8,
    supersamplingFactor: 1,
  });
  if (!layout.ok) throw new Error(`atlas layout failed: ${layout.error}`);
  const accel = createAccelerationStructures(
    meshes.map((mesh, i) => ({
      positions: mesh.positions,
      normals: mesh.normals,
      uv2: mesh.uv2!,
      lightmapSize: [sizes[i]!.width, sizes[i]!.height] as [number, number],
      slice: layout.slots[i]!.slice,
      offset: layout.slots[i]!.offset,
      cullMode: 2,
    })),
    layout.atlasSize,
    layout.atlasSlices,
    null,
    128,
  );
  return { layout, accel, sizes, meshes };
}

describe('showcase scenes — CPU pipeline', () => {
  it('Sponza-inspired atrium: meshes, lights, sky environment, probes, atlas and accel', () => {
    const scene = sponzaScene();
    expect(scene.meshes.length).toBe(25);
    expect(scene.lights.length).toBe(1);
    expect(scene.lights[0]!.static).toBe(true);
    const panorama = sceneEnvironmentPanorama(scene);
    expect(panorama).not.toBeNull();
    expect(panorama!.width).toBe(256);
    expect(panorama!.height).toBe(128);
    expect(Math.max(...panorama!.data)).toBeGreaterThan(1);
    expect(Array.from(panorama!.data).every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
    expect(scene.resolveProbes().positions.length / 4).toBeGreaterThan(100);

    // Every mesh has UV2 in chart space and a size hint; floor has material UVs for its checker texture.
    for (const mesh of scene.meshes) {
      expect(mesh.uv2).toBeDefined();
      expect(mesh.uv2!.length).toBe(mesh.positions.length / 3 * 2);
      for (let i = 0; i < mesh.uv2!.length; i++) {
        expect(mesh.uv2![i]!).toBeGreaterThanOrEqual(0);
        expect(mesh.uv2![i]!).toBeLessThanOrEqual(1);
      }
    }
    expect(scene.meshes[0]!.uv).toBeDefined();
    expect(scene.meshes[0]!.material?.baseColorTexture).toBeDefined();

    const { layout, accel, meshes } = cpuPipeline(scene, 1024);
    expect(layout.atlasSlices).toBe(1);
    expect(Math.max(...layout.atlasSize)).toBeLessThanOrEqual(1024);
    const triangles = meshes.reduce((sum, mesh) => sum + mesh.triangleCount, 0);
    expect(triangles).toBe(238);
    expect(accel.sliceTriangleCount.reduce((a, b) => a + b, 0)).toBe(triangles);
    expect(accel.triangleIndices.length).toBeGreaterThan(0);
  });

  it('HDRI studio: decodes the bundled 1k studio HDRI and finishes the Suzanne scene', async () => {
    const hdr = parseRadianceHdr(readFileSync(publicPath('hdri/studio_small_08_1k.hdr')));
    expect(hdr.width).toBe(1024);
    expect(hdr.height).toBe(512);
    expect(hdr.data.length).toBe(1024 * 512 * 3);
    let max = 0;
    let sum = 0;
    for (let i = 0; i < hdr.data.length; i++) {
      const v = hdr.data[i]!;
      if (!(Number.isFinite(v) && v >= 0)) throw new Error(`HDR value ${i} is not finite/non-negative: ${v}`);
      if (v > max) max = v;
      sum += v;
    }
    expect(max).toBeGreaterThan(10); // truly HDR (not an 8-bit LDR image)
    expect(sum / hdr.data.length).toBeGreaterThan(0.05);

    const base = publicPath('models/suzanne/');
    const imported = await loadGltf(readFileSync(base + 'Suzanne.gltf'), {
      lightmapUv: 'auto',
      texelSize: 0.02,
      loadUri: async (uri) => new Uint8Array(readFileSync(base + uri)),
      decodeImage: async () => ({ width: 1, height: 1, data: new Uint8Array([220, 180, 150, 255]) }),
      unwrapForLightmap: (input) => unwrapForLightmap(input),
    });
    expect(imported.meshCount).toBe(1);
    expect(imported.warnings).toEqual([]);

    const scene = finishSuzanneHdriScene(imported.scene, hdr);
    expect(scene.meshes.length).toBe(3); // Suzanne + studio floor + pedestal
    expect(scene.lights.length).toBe(0); // environment-only lighting
    expect(sceneEnvironmentPanorama(scene)).not.toBeNull();
    expect(sceneEnvironmentPanorama(scene)!.width).toBe(1024);
    expect(scene.resolveProbes().positions.length / 4).toBeGreaterThan(50);
    const material = scene.meshes[0]!.material!;
    expect(material.metallic).toBe(0);
    expect(material.metallicRoughnessTexture).toBeUndefined();
    expect(material.baseColorTexture).toBeDefined();

    const { layout, accel, meshes } = cpuPipeline(scene, 1024);
    expect(layout.atlasSlices).toBe(1);
    expect(Math.max(...layout.atlasSize)).toBeLessThanOrEqual(1024);
    const triangles = meshes.reduce((sum, mesh) => sum + mesh.triangleCount, 0);
    expect(triangles).toBe(3950);
    expect(accel.sliceTriangleCount.reduce((a, b) => a + b, 0)).toBe(triangles);
    expect(accel.triangleIndices.length).toBeGreaterThan(0);
  });

  it('procedural sky panorama and backdrop helpers are browser-safe', () => {
    const sky = createSkyPanorama();
    expect(sky.width).toBe(256);
    expect(sky.height).toBe(128);
    expect(sky.data.length).toBe(256 * 128 * 3);
    expect(Math.max(...sky.data)).toBeGreaterThan(1);
    // In Node there is no canvas: the data-URL helper declines gracefully.
    expect(panoramaPreviewDataUrl(sky)).toBeNull();
    const empty = sponzaScene();
    empty.setEnvironment({});
    expect(sceneEnvironmentPanorama(empty)).toBeNull();
  });
});
