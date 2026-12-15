import { describe, expect, it } from 'vitest';
import { flatFaceNormal } from '@lightmapper/core';
import {
  DEFAULT_ORBIT,
  lookAt,
  orbitBy,
  orbitView,
  perspective,
  project,
  projectToPixel,
  uvSphere,
  type Vec3,
} from '../src/viewer/math.js';

/**
 * The M6 viewer's pure math: the camera frames the room the way the demo
 * says it does, a projected world point lands on the pixel the analytic
 * self-check looks at, and the dynamic sphere's triangles are wound the way
 * the bake's meshes are (ADR-0014).
 */

describe('camera matrices (WebGPU clip space, depth 0–1)', () => {
  it('lookAt puts the eye at the view origin, looking down −Z', () => {
    const view = lookAt([0, 0, 5], [0, 0, 0]);
    expect(project(view, [0, 0, 5])).toEqual([0, 0, 0, 1]);
    expect(project(view, [0, 0, 4])[2]).toBeCloseTo(-1, 6); // 1 unit in front
    expect(project(view, [1, 0, 5])[0]).toBeCloseTo(1, 6); // +x right
    expect(project(view, [0, 1, 5])[1]).toBeCloseTo(1, 6); // +y up
  });

  it('perspective maps near → 0 and far → 1 (WebGPU depth, not GL’s −1…1)', () => {
    const proj = perspective(Math.PI / 3, 16 / 9, 0.1, 100);
    const near = project(proj, [0, 0, -0.1]);
    const far = project(proj, [0, 0, -100]);
    expect(near[2] / near[3]).toBeCloseTo(0, 5);
    expect(far[2] / far[3]).toBeCloseTo(1, 5);
    expect(project(proj, [0, 0, 1])[3]).toBeLessThan(0); // behind the camera
  });

  it('projectToPixel maps NDC to rows top-down, centred on the target', () => {
    const view = orbitView(DEFAULT_ORBIT, 16 / 9);
    const center = projectToPixel(view.viewProj, DEFAULT_ORBIT.target, 960, 540);
    expect(center.x).toBeCloseTo(480, 0);
    expect(center.y).toBeCloseTo(270, 0);
    expect(center.w).toBeGreaterThan(0);
  });

  it('the default orbit looks into the room from the front: red wall left, green wall right', () => {
    const view = orbitView(DEFAULT_ORBIT, 16 / 9);
    expect(view.eye[2]).toBeGreaterThan(5); // in front of the room (+z opening)
    expect(view.eye[1]).toBeGreaterThan(1); // above the floor
    expect(Math.abs(view.eye[0])).toBeLessThan(1); // centred
    const red = projectToPixel(view.viewProj, [-1.99, 1.5, -2.4], 960, 540);
    const green = projectToPixel(view.viewProj, [1.99, 1.5, -2.4], 960, 540);
    expect(red.x).toBeLessThan(green.x);
    // The ceiling is above the floor on screen (smaller row).
    const ceiling = projectToPixel(view.viewProj, [0, 2.99, -2.4], 960, 540);
    const floor = projectToPixel(view.viewProj, [0, 0.01, -2.4], 960, 540);
    expect(ceiling.y).toBeLessThan(floor.y);
  });

  it('orbitBy clamps the pitch and the distance and adds the yaw', () => {
    expect(orbitBy(DEFAULT_ORBIT, 0, 10, 0).pitch).toBeLessThanOrEqual(1.35);
    expect(orbitBy(DEFAULT_ORBIT, 0, -10, 0).pitch).toBeGreaterThanOrEqual(-1.35);
    expect(orbitBy(DEFAULT_ORBIT, 0, 0, 100).distance).toBeLessThanOrEqual(40);
    expect(orbitBy(DEFAULT_ORBIT, 0, 0, -100).distance).toBeGreaterThanOrEqual(1.5);
    expect(orbitBy(DEFAULT_ORBIT, 0.5, 0, 0).yaw).toBeCloseTo(DEFAULT_ORBIT.yaw + 0.5, 9);
  });
});

describe('uvSphere', () => {
  it('is clockwise-front seen from outside (ADR-0014), with outward unit normals', () => {
    const { vertices, indices } = uvSphere(6, 8);
    expect(indices.length % 3).toBe(0);
    let checked = 0;
    for (let t = 0; t < indices.length; t += 3) {
      const corner = (k: number): Vec3 => {
        const v = indices[t + k]!;
        return [vertices[v * 6]!, vertices[v * 6 + 1]!, vertices[v * 6 + 2]!];
      };
      const [a, b, c] = [corner(0), corner(1), corner(2)];
      const n = flatFaceNormal(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      if (n[0] === 0 && n[1] === 0 && n[2] === 0) continue; // the pole rows' degenerate triangles
      const centroid: Vec3 = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3];
      expect(n[0] * centroid[0] + n[1] * centroid[1] + n[2] * centroid[2], `triangle ${t / 3}`).toBeGreaterThan(0);
      checked++;
    }
    expect(checked).toBeGreaterThan(20);
    for (let v = 0; v < vertices.length / 6; v++) {
      expect(Math.hypot(vertices[v * 6 + 3]!, vertices[v * 6 + 4]!, vertices[v * 6 + 5]!)).toBeCloseTo(1, 5);
    }
  });
});
