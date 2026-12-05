import { describe, expect, it } from 'vitest';
import {
  BakeScene,
  GRID_SIZE,
  bakeDirectLight,
  bakeGBuffer,
  blitMeshesIntoAtlas,
  createAccelerationStructures,
  triangleBoxOverlap,
  type AccelMesh,
  type Vec3,
} from '../src/index.js';
import { recordingDevice, withFakeAccelWorker } from './helpers/fake-gpu.js';

/**
 * A lone flat mesh can vanish from the acceleration grid — Godot's own
 * float32 fragility, reproduced on purpose (docs/PORTING_PLAYBOOK.md §9.5).
 *
 * The bounds of a one-plane scene are symmetric about that plane, so the
 * geometry lies exactly on the split plane of the grid's recursive plotting
 * at every level (see `_plot_triangle_into_triangle_index_list`). Whether
 * `triangle_box_overlap` then accepts the touching cells is decided by one
 * ulp, and the outcome flips from scene to scene. These tests pin the
 * behavior so that a change to it is deliberate, and pin the driver's
 * response: Godot uploads an empty index buffer and bakes on without a
 * single ray hit; the WebGPU port refuses, with an explanation.
 */

const fr = Math.fround;

type Vec = [number, number, number];
type Quad = readonly [Vec, Vec, Vec, Vec]; // p00, p10, p11, p01 — chart order (u right, v up)

/** One quad (two triangles) with explicit UV2, wound clockwise-front (the fixture's pushQuad). */
function quadMesh(q: Quad): { positions: Float32Array; uv2: Float32Array } {
  const positions: number[] = [];
  const uv2: number[] = [];
  const uvs: Array<[number, number]> = [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]];
  for (const tri of [[0, 2, 1], [0, 3, 2]]) {
    for (const k of tri) {
      positions.push(...q[k]!);
      uv2.push(...uvs[k]!);
    }
  }
  return { positions: new Float32Array(positions), uv2: new Float32Array(uv2) };
}

/** A 4 × 4 quad in the plane z = −2, facing +z. */
const WALL_Z: Quad = [[-2, 0, -2], [2, 0, -2], [2, 4, -2], [-2, 4, -2]];
/** A 4 × 4 quad in the plane y = 0, facing +y. */
const FLOOR_Y: Quad = [[-2, 0, 2], [2, 0, 2], [2, 0, -2], [-2, 0, -2]];
/** A 4 × 4 quad in the plane x = +2, facing −x. */
const WALL_X: Quad = [[2, 0, 2], [2, 0, -2], [2, 4, -2], [2, 4, 2]];

function sceneOf(...quads: Quad[]): BakeScene {
  const scene = new BakeScene();
  for (const q of quads) {
    scene.addMesh({ ...quadMesh(q), lightmapSizeHint: [64, 64], material: { baseColor: [1, 1, 1] } });
  }
  return scene;
}

/** Build the acceleration structure exactly as `bake.ts` does, including the endpoint probes. */
function buildAccel(scene: BakeScene, { withProbes = true } = {}) {
  const meshes = scene.resolveMeshes();
  const probeGeneration = scene.resolveProbes();
  const probePositions =
    withProbes && probeGeneration.positions.length > 0 ? new Float32Array(probeGeneration.positions) : null;
  const layout = blitMeshesIntoAtlas(
    meshes.map(() => ({ width: 64, height: 64 })),
    { maxTextureSize: 1024, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 },
  );
  if (!layout.ok) throw new Error('layout');
  return createAccelerationStructures(
    meshes.map((mesh, i): AccelMesh => ({
      positions: mesh.positions,
      normals: mesh.normals,
      uv2: mesh.uv2!,
      lightmapSize: [64, 64],
      slice: layout.slots[i]!.slice,
      offset: layout.slots[i]!.offset,
      cullMode: 2,
    })),
    layout.atlasSize,
    layout.atlasSlices,
    probePositions,
    GRID_SIZE,
  );
}

describe('a lone flat mesh in the acceleration grid (GODOT-QUIRK, upstream fragility)', () => {
  it('probe generation "disabled" still yields 8 endpoint probes, and they widen the acceleration bounds', () => {
    const scene = sceneOf(WALL_Z);
    const probes = scene.resolveProbes();
    // LightmapGI::_bake: "generate 8 probes on bound endpoints". Their bounds
    // are the mesh bounds grown by size.length() * 0.001 on every side.
    expect(probes.positions.length / 4).toBe(8);
    const grow = fr(fr(Math.sqrt(32)) * 0.001); // √(4² + 4² + 0²) × 0.001
    expect(probes.bounds.position).toEqual([fr(-2 - grow), fr(0 - grow), fr(-2 - grow)]);
    expect(probes.bounds.size).toEqual([fr(4 + fr(2 * grow)), fr(4 + fr(2 * grow)), fr(2 * grow)]); // flat in z

    // The driver hands them to the accel build (bake.ts → probePositions),
    // which widens its own bounds to them before the fixed 0.1 grow.
    const withProbes = buildAccel(scene);
    const without = buildAccel(scene, { withProbes: false });
    expect(without.bounds.position).toEqual([fr(-2.1), fr(-0.1), fr(-2.1)]);
    expect(without.bounds.size).toEqual([fr(4.2), fr(4.2), fr(0.2)]);
    expect(withProbes.bounds.position).toEqual([
      fr(fr(-2 - grow) - 0.1),
      fr(fr(0 - grow) - 0.1),
      fr(fr(-2 - grow) - 0.1),
    ]);
    // … and the flat axis gains the probes' extent on top of the fixed grow
    // (0.21131… here — not a round number, which is what trips the plot).
    expect(withProbes.bounds.size[2]!).toBeGreaterThan(fr(0.2));
    expect(withProbes.bounds.size[2]!).toBeCloseTo(0.2 + 2 * grow, 6);
  });

  it('a quad at z = −2 plots nothing once the endpoint probes move the bounds off round values', () => {
    const withProbes = buildAccel(sceneOf(WALL_Z));
    expect(withProbes.triangles.byteLength).toBe(2 * 48);
    expect(withProbes.triangleIndices.length).toBe(0);
    expect(withProbes.clusterIndices.length).toBe(0);
    expect(withProbes.clusterAabbs.byteLength).toBe(0);
    expect(withProbes.grid.every((v) => v === 0)).toBe(true);
    // …but the same quad plots fine without them: the outcome is a rounding coin flip.
    expect(buildAccel(sceneOf(WALL_Z), { withProbes: false }).triangleIndices.length).toBeGreaterThan(0);
  });

  it('the coin flip lands the other way per scene — the floor survives, a wall at x = +2 fails without probes', () => {
    expect(buildAccel(sceneOf(FLOOR_Y)).triangleIndices.length).toBeGreaterThan(0);
    expect(buildAccel(sceneOf(WALL_X)).triangleIndices.length).toBeGreaterThan(0);
    const without = buildAccel(sceneOf(WALL_X), { withProbes: false });
    expect(without.triangleIndices.length).toBe(0);
    expect(without.grid.every((v) => v === 0)).toBe(true);
  });

  it('any geometry off the plane restores the plot (the bounds are no longer symmetric about it)', () => {
    const mixed = buildAccel(sceneOf(WALL_Z, FLOOR_Y));
    expect(mixed.triangleIndices.length).toBeGreaterThan(0);
  });

  it('cause: on the split plane the triangle lands a few float32 units outside the cell it touches', () => {
    const scene = sceneOf(WALL_Z);
    const bounds = buildAccel(scene).bounds;
    // Top-level lower-corner child of the recursive plot: half the bounds,
    // at offset (0, 0, 0) — its +z face is the very plane z = −2 the quad is in.
    const qsize = bounds.size.map((s) => fr(fr(s / 2) / 2)) as Vec; // "quarter size", the child's half-size
    const center = bounds.position.map((p, i) => fr(p + qsize[i]!)) as Vec;

    const positions = scene.resolveMesh(0).positions;
    const corner = (k: number): Vec => [positions[k * 3]!, positions[k * 3 + 1]!, positions[k * 3 + 2]!];
    const triangle: [Vec, Vec, Vec] = [corner(0), corner(1), corner(2)]; // (p00, p11, p10): x ∈ [−2, 2], y ∈ [0, 4]
    // Its first corner is inside the child's x/y range, so only z can separate them …
    expect(triangle[0][0]).toBeGreaterThanOrEqual(bounds.position[0]!);
    expect(triangle[0][0]).toBeLessThanOrEqual(fr(bounds.position[0]! + qsize[0]! * 2));
    expect(triangle[0][1]).toBeGreaterThanOrEqual(bounds.position[1]!);
    expect(triangle[0][1]).toBeLessThanOrEqual(fr(bounds.position[1]! + qsize[1]! * 2));

    // … and it does: the corner's z relative to the child's center comes out
    // a few float32 units larger than the child's half-size (rounding of both
    // `position + qsize` and `p − center`), and the SAT test is `min > half`.
    const relativeZ = fr(-2 - center[2]!);
    expect(relativeZ - qsize[2]!).toBeGreaterThan(0);
    expect(relativeZ - qsize[2]!).toBeLessThan(1e-6);
    expect(triangleBoxOverlap(center, qsize, triangle)).toBe(false);

    // Give the cell that rounding back and the very same test passes.
    expect(triangleBoxOverlap(center, [qsize[0]!, qsize[1]!, relativeZ], triangle)).toBe(true);
  });
});

describe('driver: an empty acceleration grid fails loudly instead of a cryptic GPU error', () => {
  it('bakeGBuffer / bakeDirectLight refuse a lone wall quad and say why', async () => {
    await withFakeAccelWorker(async () => {
      for (const bake of [bakeGBuffer, bakeDirectLight]) {
        const recorder = recordingDevice();
        const error = await bake(sceneOf(WALL_Z), { device: recorder.device }).catch((e: unknown) => e as Error);
        expect(error, `${bake.name} must reject`).toBeInstanceOf(Error);
        expect((error as Error).message).toMatch(/acceleration grid contains none of the scene's 2 triangle/);
        expect((error as Error).message).toMatch(/lone flat mesh/);
        // Nothing leaked, and the device's error-scope stack is balanced.
        expect(recorder.objects.every((o) => o.destroyed === 1)).toBe(true);
        expect(recorder.scopeDepth()).toBe(0);
      }
    });
  });

  it('the lucky orientations and any two-plane scene still bake', async () => {
    await withFakeAccelWorker(async () => {
      for (const scene of [sceneOf(FLOOR_Y), sceneOf(WALL_Z, FLOOR_Y)]) {
        const recorder = recordingDevice();
        const result = await bakeDirectLight(scene, { device: recorder.device });
        expect(result.ok).toBe(true);
        if (result.ok) result.destroy();
      }
    });
  });
});
