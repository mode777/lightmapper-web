/**
 * Showcase scenes beyond the frozen Cornell fixture:
 *  - **Sponza-inspired Atrium**: a procedural open-air colonnaded courtyard
 *    (checker floor, stone arcade with an arched back portal, hanging
 *    banners, warm sun + procedural sky environment).
 *  - **Suzanne — HDRI Studio**: the Khronos glTF Sample Assets Suzanne under
 *    a real studio HDRI environment (environment-only lighting).
 *
 * Not ports: showcase geometry and scene composition. Everything is built
 * through the public `BakeScene` API; materials use the same `GltfLikeMaterial`
 * contract as `@lightmapper/gbuffer`.
 */

import {
  BakeScene,
  type ColorRgb,
  type GltfLikeMaterial,
  type MeshInput,
} from '@lightmapper/core';
import type { OrbitCamera } from '../viewer/math.js';

export type ShowcaseSceneKind = 'procedural' | 'sponza' | 'suzanne-hdri' | 'file' | 'gltf-uv2' | 'gltf-unwrap';

export type Vec3 = [number, number, number];

export interface ChartRect {
  u0: number;
  u1: number;
  v0: number;
  v1: number;
}

export interface FloatPanorama {
  width: number;
  height: number;
  data: Float32Array;
}

/** The dynamic probe-lit sphere the viewer animates in every scene. */
export interface DynamicSpec {
  /** World-space center of its circular orbit. */
  center: Vec3;
  /** Orbit radii in X and Z (at angle 0 it sits at center + [0, 0, rz]). */
  orbitX: number;
  orbitZ: number;
  radius: number;
  baseColor: ColorRgb;
}

export interface SceneDefaults {
  quality: 'low' | 'medium' | 'high' | 'ultra';
  bounces: number;
  atlasMaxSize: number;
  denoise: boolean;
  bias: number;
  exposure: number;
}

export interface ShowcaseSceneInfo {
  kind: ShowcaseSceneKind;
  title: string;
  tag: string;
  description: string;
  camera: OrbitCamera;
  dynamic: DynamicSpec;
  defaults: SceneDefaults;
  /** Minimum bounce count the scene needs (environment-only lighting needs ≥ 1). */
  minBounces?: number;
}

const FLOOR_CHECKER_A: ColorRgb = [0.46, 0.44, 0.4];
const FLOOR_CHECKER_B: ColorRgb = [0.7, 0.66, 0.58];

export const FULL_CHART: ChartRect = { u0: 0.02, u1: 0.98, v0: 0.02, v1: 0.98 };

/** A sub-rectangle of a chart grid (col, row), inset on each side. */
export function chartCell(rect: ChartRect, cols: number, rows: number, index: number, inset = 0.015): ChartRect {
  const col = index % cols;
  const row = Math.floor(index / cols) % rows;
  const cellW = (rect.u1 - rect.u0) / cols;
  const cellH = (rect.v1 - rect.v0) / rows;
  return {
    u0: rect.u0 + col * cellW + inset,
    u1: rect.u0 + (col + 1) * cellW - inset,
    v0: rect.v0 + row * cellH + inset,
    v1: rect.v0 + (row + 1) * cellH - inset,
  };
}

/**
 * Triangle-soup builder in Godot's clockwise-front convention (ADR-0014):
 * `addQuad(p00, p10, p11, p01, chart)` takes the chart corners counter-clockwise
 * as seen from the front and emits the two reversed triangles.
 */
export class MeshBuilder {
  private positions: number[] = [];
  private uv2: number[] = [];
  private uv: number[] = [];
  private hasUv = false;

  /** Add a quad (chart corners p00, p10, p11, p01). Optional UV range makes its texture repeat. */
  addQuad(
    p00: Vec3,
    p10: Vec3,
    p11: Vec3,
    p01: Vec3,
    chart: ChartRect,
    uvRange?: readonly [number, number],
  ): this {
    const corners = [p00, p10, p11, p01];
    const uvs: Array<[number, number]> = [
      [chart.u0, chart.v0],
      [chart.u1, chart.v0],
      [chart.u1, chart.v1],
      [chart.u0, chart.v1],
    ];
    const texCoords: Array<[number, number]> | null =
      uvRange === undefined
        ? null
        : [
            [0, 0],
            [uvRange[0], 0],
            [uvRange[0], uvRange[1]],
            [0, uvRange[1]],
          ];
    if (texCoords !== null && !this.hasUv) {
      // Pad earlier geometry with its UV2 (textures sampled in chart space).
      while (this.uv.length < this.positions.length / 3 * 2) {
        const corner = this.uv.length / 2;
        this.uv.push(this.uv2[corner * 2] ?? 0, this.uv2[corner * 2 + 1] ?? 0);
      }
      this.hasUv = true;
    }
    for (const tri of [[0, 2, 1], [0, 3, 2]] as const) {
      for (const k of tri) {
        const p = corners[k]!;
        const uv = uvs[k]!;
        this.positions.push(p[0], p[1], p[2]);
        this.uv2.push(uv[0], uv[1]);
        if (this.hasUv) {
          const t = texCoords?.[k] ?? uv;
          this.uv.push(t[0], t[1]);
        }
      }
    }
    return this;
  }

  /** Add the six faces of an axis-aligned box, each mapped to a cell of a 3×2 grid inside `chart`. */
  addBox(center: Vec3, half: Vec3, chart: ChartRect = FULL_CHART, uvRepeat = false): this {
    const [cx, cy, cz] = center;
    const [hx, hy, hz] = half;
    const faces: Array<[Vec3, Vec3, Vec3, Vec3]> = [
      // +x (seen from +x: right = −z, up = +y)
      [[cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz]],
      // −x (right = +z, up = +y)
      [[cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz]],
      // +y (right = +x, up = −z)
      [[cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz]],
      // −y (right = +x, up = +z)
      [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]],
      // +z (right = +x, up = +y)
      [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]],
      // −z (right = −x, up = +y)
      [[cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz]],
    ];
    faces.forEach((face, i) => {
      const cell = chartCell(chart, 3, 2, i);
      // UV spans for the face's own width/height, so checker textures repeat in world units.
      const sizes: Array<[number, number]> = [
        [hz * 2, hy * 2],
        [hz * 2, hy * 2],
        [hx * 2, hz * 2],
        [hx * 2, hz * 2],
        [hx * 2, hy * 2],
        [hx * 2, hy * 2],
      ];
      this.addQuad(face[0], face[1], face[2], face[3], cell, uvRepeat ? sizes[i] : undefined);
    });
    return this;
  }

  build(): { positions: Float32Array; uv2: Float32Array; uv?: Float32Array } {
    return {
      positions: new Float32Array(this.positions),
      uv2: new Float32Array(this.uv2),
      ...(this.hasUv ? { uv: new Float32Array(this.uv) } : {}),
    };
  }
}

/** A two-tone linear rgba8 checker texture (used for floor tiles and studio floor). */
export function createCheckerTexture(
  colorA: ColorRgb,
  colorB: ColorRgb,
  size = 64,
  cells = 2,
): { width: number; height: number; data: Uint8Array<ArrayBuffer> } {
  const data = new Uint8Array(size * size * 4);
  const cell = size / cells;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const color = (Math.floor(x / cell) + Math.floor(y / cell)) % 2 === 0 ? colorA : colorB;
      const o = (y * size + x) * 4;
      data[o] = Math.round(color[0] * 255);
      data[o + 1] = Math.round(color[1] * 255);
      data[o + 2] = Math.round(color[2] * 255);
      data[o + 3] = 255;
    }
  }
  return { width: size, height: size, data };
}

const material = (color: ColorRgb, extra: Partial<GltfLikeMaterial> = {}): GltfLikeMaterial => ({
  baseColor: color,
  ...extra,
});

/** A simple procedural sky equirect panorama (linear RGB floats, max > 1 for HDR sun/glow). */
export function createSkyPanorama(width = 256, height = 128): FloatPanorama {
  const data = new Float32Array(width * height * 3);
  // Direction toward the sun (the directional light travels roughly the opposite way).
  const sun = normalize3([-0.32, 0.78, 0.54]);
  for (let y = 0; y < height; y++) {
    const theta = ((y + 0.5) / height) * Math.PI;
    const sinT = Math.sin(theta);
    const dy = Math.cos(theta);
    for (let x = 0; x < width; x++) {
      const phi = ((x + 0.5) / width) * Math.PI * 2;
      // Match trace_environment_color's mapping: u = ((atan2(d.x, d.z) − π) mod 2π) / 2π.
      const dx = -sinT * Math.sin(phi);
      const dz = -sinT * Math.cos(phi);
      const o = (y * width + x) * 3;
      const up = Math.max(0, dy);
      let r: number;
      let g: number;
      let b: number;
      if (dy >= 0) {
        // Deep blue zenith → warm cream horizon.
        const horizon = Math.pow(1 - up, 2.2);
        r = 0.1 + 0.95 * horizon;
        g = 0.22 + 0.72 * horizon;
        b = 0.62 + 0.12 * horizon;
        const sunDot = Math.max(0, dx * sun[0] + dy * sun[1] + dz * sun[2]);
        const glow = Math.pow(sunDot, 48) * 2.4 + Math.pow(sunDot, 400) * 9.0;
        r += glow * 1.0;
        g += glow * 0.72;
        b += glow * 0.36;
      } else {
        // Warm ground bounce below the horizon.
        const depth = Math.min(1, -dy * 3);
        r = 0.24 - 0.1 * depth;
        g = 0.2 - 0.08 * depth;
        b = 0.17 - 0.07 * depth;
      }
      // Soft cloud bands high in the sky.
      const cloud = dy > 0.15 ? Math.max(0, Math.sin(phi * 3 + y * 0.15) * 0.5 + Math.sin(phi * 7) * 0.25) * 0.12 * Math.max(0, dy - 0.15) : 0;
      data[o] = r + cloud;
      data[o + 1] = g + cloud;
      data[o + 2] = b + cloud * 1.05;
    }
  }
  return { width, height, data };
}

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function addMesh(scene: BakeScene, geometry: ReturnType<MeshBuilder['build']>, mat: GltfLikeMaterial, hint: [number, number]): void {
  scene.addMesh({ ...geometry, material: mat, lightmapSizeHint: hint });
}

/* ------------------------------------------------------------------ */
/* Sponza-inspired Atrium                                              */
/* ------------------------------------------------------------------ */

/** Build the Sponza-inspired open-air colonnade (deterministic). */
export function sponzaScene(): BakeScene {
  const scene = new BakeScene();
  const H = 5.5;
  const HX = 4;
  const HZ = 5;

  const stone = material([0.58, 0.52, 0.42]);
  const stoneLight = material([0.7, 0.64, 0.52]);
  const stoneDark = material([0.36, 0.32, 0.27]);
  const wood = material([0.24, 0.15, 0.09]);
  const checker = material([1, 1, 1], {
    baseColorTexture: createCheckerTexture(FLOOR_CHECKER_A, FLOOR_CHECKER_B, 64, 2),
  });

  // Floor (x ∈ [−4, 4], z ∈ [−5, 5]) — checker tiles, uv repeats in world units.
  const floor = new MeshBuilder();
  floor.addQuad([-HX, 0, HZ], [HX, 0, HZ], [HX, 0, -HZ], [-HX, 0, -HZ], FULL_CHART, [HX * 2, HZ * 2]);
  addMesh(scene, floor.build(), checker, [512, 512]);

  // Back wall at z = −5 with a central arched portal, built as a chart grid of pieces.
  const backWall = new MeshBuilder();
  const archHalf = 1.15;
  const spring = 2.6;
  const archTop = spring + archHalf;
  let cellIndex = 0;
  const nextCell = (): ChartRect => chartCell(FULL_CHART, 4, 3, cellIndex++);
  const backQuad = (x0: number, y0: number, x1: number, y1: number, z = -HZ): void => {
    // Facing +z: chart u = +x, v = +y.
    backWall.addQuad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], nextCell());
  };
  // Left/right piers, top band.
  backQuad(-HX, 0, -archHalf, H);
  backQuad(archHalf, 0, HX, H);
  backQuad(-archHalf, archTop, archHalf, H);
  // Arch shoulders: slices of wall between the semicircle and y = archTop.
  const slices = 6;
  for (let i = 0; i < slices; i++) {
    const x0 = -archHalf + (i / slices) * archHalf * 2;
    const x1 = -archHalf + ((i + 1) / slices) * archHalf * 2;
    const arcY = (x: number): number => spring + Math.sqrt(Math.max(0, archHalf * archHalf - x * x));
    const y0 = arcY(x0);
    const y1 = arcY(x1);
    // Curved-bottom quad (the two bottom corners follow the arc).
    backWall.addQuad([x0, y0, -HZ], [x1, y1, -HZ], [x1, archTop, -HZ], [x0, archTop, -HZ], nextCell());
  }
  addMesh(scene, backWall.build(), stone, [384, 384]);

  // Dark portal plane just behind the arch.
  const portal = new MeshBuilder();
  portal.addQuad([-archHalf, 0, -HZ - 0.02], [archHalf, 0, -HZ - 0.02], [archHalf, archTop, -HZ - 0.02], [-archHalf, archTop, -HZ - 0.02], FULL_CHART);
  addMesh(scene, portal.build(), material([0.055, 0.05, 0.045]), [64, 64]);

  // Side walls (left x = −4 faces +x: u = +z, v = −y; right x = +4 faces −x).
  const leftWall = new MeshBuilder();
  leftWall.addQuad([-HX, H, -HZ], [-HX, H, HZ], [-HX, 0, HZ], [-HX, 0, -HZ], FULL_CHART);
  addMesh(scene, leftWall.build(), stone, [256, 256]);

  const rightWall = new MeshBuilder();
  rightWall.addQuad([HX, H, HZ], [HX, H, -HZ], [HX, 0, -HZ], [HX, 0, HZ], FULL_CHART);
  addMesh(scene, rightWall.build(), stone, [256, 256]);

  // Engaged columns along both walls.
  for (const x of [-3.45, 3.45]) {
    for (const z of [-3.6, -1.2, 1.2, 3.6]) {
      const col = new MeshBuilder();
      col.addBox([x, 2.35, z], [0.28, 2.35, 0.28], FULL_CHART);
      addMesh(scene, col.build(), stoneLight, [128, 128]);
    }
  }

  // Side entablatures and open roof beams.
  for (const x of [-3.45, 3.45]) {
    const beam = new MeshBuilder();
    beam.addBox([x, 5.05, 0], [0.42, 0.22, HZ], FULL_CHART);
    addMesh(scene, beam.build(), stoneDark, [256, 64]);
  }
  for (const z of [-4.2, -2.1, 0, 2.1, 4.2]) {
    const beam = new MeshBuilder();
    beam.addBox([0, 5.42, z], [HX, 0.16, 0.18], FULL_CHART);
    addMesh(scene, beam.build(), wood, [128, 64]);
  }

  // Hanging banners: two on the back wall (red/gold) and two on the side walls.
  const banner = (
    p00: Vec3, p10: Vec3, p11: Vec3, p01: Vec3,
    color: ColorRgb,
  ): void => {
    const b = new MeshBuilder();
    b.addQuad(p00, p10, p11, p01, FULL_CHART);
    addMesh(scene, b.build(), material(color), [64, 128]);
  };
  banner([-3.1, 4.5, -HZ + 0.05], [-2.1, 4.5, -HZ + 0.05], [-2.1, 1.4, -HZ + 0.05], [-3.1, 1.4, -HZ + 0.05], [0.56, 0.08, 0.06]);
  banner([2.1, 4.5, -HZ + 0.05], [3.1, 4.5, -HZ + 0.05], [3.1, 1.4, -HZ + 0.05], [2.1, 1.4, -HZ + 0.05], [0.68, 0.46, 0.11]);
  banner([-HX + 0.04, 4.4, 0.2], [-HX + 0.04, 4.4, 1.8], [-HX + 0.04, 1.6, 1.8], [-HX + 0.04, 1.6, 0.2], [0.5, 0.07, 0.05]);
  banner([HX - 0.04, 4.4, 1.8], [HX - 0.04, 4.4, 0.2], [HX - 0.04, 1.6, 0.2], [HX - 0.04, 1.6, 1.8], [0.12, 0.3, 0.26]);

  // Central stepped stone plinth / well.
  const plinth = new MeshBuilder();
  plinth.addBox([0, 0.3, 0.5], [1.05, 0.3, 1.05], chartCell(FULL_CHART, 2, 1, 0, 0.02));
  plinth.addBox([0, 0.82, 0.5], [0.72, 0.22, 0.72], chartCell(FULL_CHART, 2, 1, 1, 0.02));
  addMesh(scene, plinth.build(), stoneDark, [128, 128]);

  // Warm sun + procedural sky environment.
  scene.addDirectionalLight({
    direction: [0.36, -0.78, -0.45],
    color: [1.0, 0.86, 0.68],
    energy: 2.6,
    angularSizeDeg: 1.6,
    shadowBlur: 0.15,
    static: true,
  });
  scene.setEnvironment({ panorama: createSkyPanorama() });
  scene.generateProbes('subdiv_8');
  return scene;
}

/* ------------------------------------------------------------------ */
/* Suzanne — HDRI Studio                                               */
/* ------------------------------------------------------------------ */

/**
 * Finish the Suzanne scene around an already-loaded glTF scene: reset the
 * material to pure diffuse (the lightmapper bakes diffuse albedo only),
 * add a checker studio floor and pedestal, install the HDRI environment
 * and generate probes.
 */
export function finishSuzanneHdriScene(suzanne: BakeScene, hdri: FloatPanorama): BakeScene {
  // The Khronos Suzanne material is ~98 % metallic via its ORM blue channel.
  // Keep the sRGB-decoded base color texture, make it fully diffuse.
  for (const mesh of suzanne.meshes as MeshInput[]) {
    if (mesh.material !== undefined) {
      const materialCopy: GltfLikeMaterial = { ...mesh.material, metallic: 0, roughness: 1 };
      delete materialCopy.metallicRoughnessTexture;
      mesh.material = materialCopy;
    }
  }

  const floorY = -1.28;
  const checker = material([1, 1, 1], {
    baseColorTexture: createCheckerTexture([0.5, 0.5, 0.52], [0.72, 0.72, 0.74], 64, 2),
  });
  const floor = new MeshBuilder();
  floor.addQuad([-4, floorY, 4], [4, floorY, 4], [4, floorY, -4], [-4, floorY, -4], FULL_CHART, [8, 8]);
  addMesh(suzanne, floor.build(), checker, [512, 512]);

  const pedestal = new MeshBuilder();
  pedestal.addBox([0, floorY + 0.15, 0], [1.55, 0.15, 1.25], FULL_CHART);
  addMesh(suzanne, pedestal.build(), material([0.26, 0.27, 0.3]), [128, 128]);

  suzanne.setEnvironment({ panorama: { width: hdri.width, height: hdri.height, data: hdri.data } });
  suzanne.generateProbes('subdiv_8');
  return suzanne;
}

/* ------------------------------------------------------------------ */
/* Showcase scene metadata                                             */
/* ------------------------------------------------------------------ */

const CORNELL_DYNAMIC: DynamicSpec = {
  center: [0, 0.55, 0.2],
  orbitX: 0.45,
  orbitZ: 0.45,
  radius: 0.3,
  baseColor: [0.86, 0.86, 0.86],
};

export const SHOWCASE_SCENES: Record<'procedural' | 'sponza' | 'suzanne-hdri', ShowcaseSceneInfo> = {
  procedural: {
    kind: 'procedural',
    title: 'Cornell Box',
    tag: 'Classic',
    description:
      'The canonical path-tracing box: red and green side walls, two boxes, an emissive ceiling lamp and a warm omni light. The frozen baseline fixture.',
    camera: { target: [0, 1.25, 0], yaw: 0, pitch: 0.16, distance: 6.9, fovY: (42 * Math.PI) / 180 },
    dynamic: CORNELL_DYNAMIC,
    defaults: { quality: 'low', bounces: 2, atlasMaxSize: 1024, denoise: true, bias: 0.01, exposure: 4 },
  },
  sponza: {
    kind: 'sponza',
    title: 'Sponza Atrium',
    tag: 'Architecture',
    description:
      'A Sponza-inspired open-air colonnade: checker floor, arched stone portal, row of columns and roof beams, colored banners, warm sun and a procedural sky environment.',
    camera: { target: [0, 1.55, -0.6], yaw: 0, pitch: 0.22, distance: 12.5, fovY: (46 * Math.PI) / 180 },
    dynamic: {
      center: [0, 0.42, 0.2],
      orbitX: 2.0,
      orbitZ: 1.9,
      radius: 0.34,
      baseColor: [0.86, 0.86, 0.86],
    },
    defaults: { quality: 'low', bounces: 2, atlasMaxSize: 1024, denoise: true, bias: 0.01, exposure: 2.2 },
  },
  'suzanne-hdri': {
    kind: 'suzanne-hdri',
    title: 'Suzanne · HDRI Studio',
    tag: 'HDRI',
    description:
      'Blender’s Suzanne (Khronos glTF sample asset, unwrapped on load by xatlas) on a studio pedestal, lit exclusively by a real studio HDRI equirect panorama — no analytic lights.',
    camera: { target: [0, -0.05, 0], yaw: 0, pitch: 0.13, distance: 6.4, fovY: (40 * Math.PI) / 180 },
    dynamic: {
      center: [0, -0.96, 0],
      orbitX: 2.1,
      orbitZ: 2.0,
      radius: 0.32,
      baseColor: [0.88, 0.88, 0.88],
    },
    defaults: { quality: 'low', bounces: 2, atlasMaxSize: 1024, denoise: true, bias: 0.01, exposure: 1.6 },
    minBounces: 1,
  },
};
