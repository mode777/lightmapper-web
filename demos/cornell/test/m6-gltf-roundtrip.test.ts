import { describe, expect, it } from 'vitest';
import {
  blitMeshesIntoAtlas,
  createAccelerationStructures,
  type AccelMesh,
  type BakeScene,
} from '@lightmapper/core';
import { loadGltf } from '@lightmapper/io';
import { fixtureScene } from '../src/fixture.js';
import { copyLights, sceneToGlb } from '../src/gltf-export.js';
import { StageClock, stageName } from '../src/m6.js';

/**
 * The M6 card's glTF story: the procedural Cornell box exported to GLB and
 * loaded back must be the *same scene* — same triangles, winding, normals,
 * lightmap UVs and size hints — so that its bake is the same bake. The
 * check runs through the bake's CPU data plane (atlas layout + acceleration
 * structure), byte for byte, without a GPU.
 */

function accelOf(scene: BakeScene, maxTextureSize = 1024) {
  const meshes = scene.resolveMeshes();
  const sizes = meshes.map((mesh) => {
    const [w, h] = mesh.lightmapSizeHint ?? [64, 64];
    return { width: w, height: h };
  });
  const layout = blitMeshesIntoAtlas(sizes, { maxTextureSize, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 });
  if (!layout.ok) throw new Error('atlas layout failed');
  const accel = createAccelerationStructures(
    meshes.map((mesh, i): AccelMesh => ({
      positions: mesh.positions,
      normals: mesh.normals,
      uv2: mesh.uv2!,
      lightmapSize: [sizes[i]!.width, sizes[i]!.height],
      slice: layout.slots[i]!.slice,
      offset: layout.slots[i]!.offset,
      cullMode: 2,
    })),
    layout.atlasSize,
    layout.atlasSlices,
    null,
    128,
  );
  return { accel, layout, sizes };
}

const bytes = (a: ArrayBuffer | ArrayBufferView): Uint8Array =>
  a instanceof ArrayBuffer ? new Uint8Array(a) : new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** Byte equality without a deep-equality walk (the 128³ grid is 16.7M bytes); reports the first difference. */
function expectSameBytes(actual: ArrayBuffer | ArrayBufferView, expected: ArrayBuffer | ArrayBufferView, what: string): void {
  const a = bytes(actual);
  const b = bytes(expected);
  expect(a.length, `${what}: length`).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      throw new Error(`${what}: differs at byte ${i} (${a[i]} vs ${b[i]})`);
    }
  }
}

describe('Cornell box → GLB → BakeScene', () => {
  it('round-trips the geometry, the lightmap UVs and the size hints exactly', async () => {
    const original = fixtureScene();
    const glb = sceneToGlb(original, { includeLights: false });
    const loaded = await loadGltf(glb, { lightmapUv: 'never', generateProbes: 'subdiv_8' });
    expect(loaded.meshCount).toBe(original.meshes.length);
    expect(loaded.warnings).toEqual([]);

    const from = original.resolveMeshes();
    const to = loaded.scene.resolveMeshes();
    for (let i = 0; i < from.length; i++) {
      expect(to[i]!.positions, `mesh ${i} positions`).toEqual(from[i]!.positions);
      expect(to[i]!.normals, `mesh ${i} normals`).toEqual(from[i]!.normals);
      expect(to[i]!.uv2, `mesh ${i} uv2`).toEqual(from[i]!.uv2);
      expect(loaded.scene.meshes[i]!.lightmapSizeHint, `mesh ${i} size hint`).toEqual(original.meshes[i]!.lightmapSizeHint);
    }
    // …and the CPU data plane agrees byte for byte: atlas, acceleration structure, clusters, grid.
    const a = accelOf(original).accel;
    const b = accelOf(loaded.scene).accel;
    expectSameBytes(b.vertices, a.vertices, 'vertices');
    expectSameBytes(b.triangles, a.triangles, 'triangles');
    expectSameBytes(b.triangleIndices, a.triangleIndices, 'triangle indices');
    expectSameBytes(b.seams, a.seams, 'seams');
    expectSameBytes(b.clusterIndices, a.clusterIndices, 'cluster indices');
    expectSameBytes(b.clusterAabbs, a.clusterAabbs, 'cluster AABBs');
    expectSameBytes(b.grid, a.grid, 'grid');
    expect(b.bounds).toEqual(a.bounds);
  });

  it('a GLB without TEXCOORD_1 is unwrapped on load, with its own tightly sized charts', async () => {
    const glb = sceneToGlb(fixtureScene(), { includeLights: false, includeUv2: false });
    const loaded = await loadGltf(glb, { lightmapUv: 'auto', texelSize: 0.2, generateProbes: 'subdiv_8' });
    expect(loaded.meshCount).toBe(9);
    let triangles = 0;
    for (const mesh of loaded.scene.resolveMeshes()) {
      triangles += mesh.triangleCount;
      expect(mesh.uv2).toBeDefined();
      for (const uv of mesh.uv2!) {
        expect(uv).toBeGreaterThanOrEqual(0);
        expect(uv).toBeLessThanOrEqual(1);
      }
    }
    expect(triangles).toBe(48); // 6 wall quads × 2 + 3 boxes × 12
    // xatlas sizes each unwrap; the size hints follow the unwrap atlas (not 64×64).
    for (const mesh of loaded.scene.meshes) {
      expect(mesh.lightmapSizeHint).toBeDefined();
      expect(Math.max(mesh.lightmapSizeHint![0], mesh.lightmapSizeHint![1])).toBeGreaterThan(4);
    }
    // The accel structure plots every triangle (the closed room keeps the bounds off the split planes).
    expect(accelOf(loaded.scene).accel.triangleIndices.length).toBeGreaterThan(0);
  });

  it('carries the lights through KHR_lights_punctual, with the importer’s conversions', async () => {
    const glb = sceneToGlb(fixtureScene());
    const dynamic = await loadGltf(glb, { lightmapUv: 'never' });
    expect(dynamic.lightCount).toBe(2);
    // Insertion order (the scene sorts by type only at bake time).
    const dir = dynamic.scene.lights.find((light) => light.kind === 'directional');
    const omni = dynamic.scene.lights.find((light) => light.kind === 'omni');
    expect(dir).toBeDefined();
    expect(omni).toBeDefined();
    // The fixture's omni: range 9, energy 3, attenuation 1 → the importer's Light3D defaults make attenuation 2.
    // (positions travel through float32 buffers: 2.62 is 2.619999885559082 there)
    const omniPosition = (omni as unknown as { position: number[] }).position;
    expect(omniPosition[0]).toBe(0);
    expect(omniPosition[1]).toBeCloseTo(2.62, 5);
    expect(omniPosition[2]).toBe(0);
    expect(omni).toMatchObject({ energy: 3, range: 9, attenuation: 2, static: false });
    // The directional's direction is restored from its node's rotation (within float32 of the quaternion round trip).
    const direction = (dir as unknown as { direction: number[] }).direction;
    const want = [0.25, -1, 0.15];
    const length = Math.hypot(...want);
    for (let c = 0; c < 3; c++) expect(direction[c]).toBeCloseTo(want[c]! / length, 5);
    // staticLights makes them bake into the lightmap.
    const statics = await loadGltf(glb, { staticLights: true });
    expect(statics.scene.lights.every((light) => (light as { static: boolean }).static)).toBe(true);
    // …and copyLights restores the exact fixture lights for the round-trip bake.
    const exact = await loadGltf(sceneToGlb(fixtureScene(), { includeLights: false }), { lightmapUv: 'never' });
    copyLights(fixtureScene(), exact.scene);
    expect(exact.scene.lights.length).toBe(2);
    for (const light of exact.scene.lights) {
      // `copyLights` copies the scene inputs; the fixture's omni leaves attenuation at its packing default (1).
      if (light.kind === 'omni') expect(light).toMatchObject({ range: 9, shadowBlur: 0.1 });
      else expect(light).toMatchObject({ kind: 'directional', energy: 0.25 });
    }
  });
});

describe('M6 stage timings', () => {
  it('groups progress messages into stages, stripping percentages', () => {
    expect(stageName('Plot direct lighting 34 %')).toBe('Plot direct lighting');
    expect(stageName('Integrate indirect lighting 12%')).toBe('Integrate indirect lighting');
    expect(stageName('Denoising')).toBe('Denoising');
  });

  it('records one row per stage, with seconds to the next stage', () => {
    const clock = new StageClock(0);
    clock.tick('Determining optimal atlas size', 100);
    clock.tick('Plot direct lighting 10 %', 1100);
    clock.tick('Plot direct lighting 50 %', 1600); // same stage: no new row
    clock.tick('Integrate indirect lighting 10 %', 4600);
    const { timings, totalSeconds } = clock.finish(5000);
    expect(timings.map((t) => t.stage)).toEqual(['Determining optimal atlas size', 'Plot direct lighting', 'Integrate indirect lighting']);
    const [atlas, direct, indirect] = timings;
    expect(direct!.at - atlas!.at).toBeCloseTo(1, 0);
    expect(indirect!.at - direct!.at).toBeCloseTo(3.5, 0);
    expect(totalSeconds).toBeGreaterThan(0);
    expect(indirect!.seconds).toBeGreaterThanOrEqual(0);
  });
});
