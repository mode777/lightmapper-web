/**
 * Pure math for the demo's result viewer (M6) — not a port.
 *
 * Column-major 4×4 matrices like WebGPU's WGSL (and like Godot's Transform3D),
 * right-handed, Y-up; clip-space depth in [0, 1] (WebGPU's range, not GL's
 * [−1, 1]).
 */

export type Vec3 = [number, number, number];
export type Mat4 = number[];

function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]);
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, 0];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function mul(a: Mat4, b: Mat4): Mat4 {
  const out = new Array<number>(16).fill(0);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + row]! * b[col * 4 + k]!;
      out[col * 4 + row] = s;
    }
  }
  return out;
}

/** Right-handed look-at view matrix (camera looks down its −Z, Y up). */
export function lookAt(eye: Vec3, target: Vec3, up: Vec3 = [0, 1, 0]): Mat4 {
  const f = normalize(sub(target, eye)); // forward
  let s = normalize(cross(f, up)); // right
  if (s[0] === 0 && s[1] === 0 && s[2] === 0) {
    // Looking straight along `up`: pick another up vector.
    s = normalize(cross(f, [0, 0, 1]));
  }
  const u = cross(s, f);
  return [
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1,
  ];
}

/**
 * Right-handed perspective projection onto WebGPU's clip space: z in [0, 1]
 * (near → 0, far → 1), which is why the z row is not GL's.
 */
export function perspective(fovYRadians: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1 / Math.tan(fovYRadians / 2);
  const nf = 1 / (near - far);
  return [
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ];
}

/** `m · (x, y, z, 1)` → clip-space xyzw. */
export function project(m: Mat4, p: Vec3): [number, number, number, number] {
  return [
    m[0]! * p[0] + m[4]! * p[1] + m[8]! * p[2] + m[12]!,
    m[1]! * p[0] + m[5]! * p[1] + m[9]! * p[2] + m[13]!,
    m[2]! * p[0] + m[6]! * p[1] + m[10]! * p[2] + m[14]!,
    m[3]! * p[0] + m[7]! * p[1] + m[11]! * p[2] + m[15]!,
  ];
}

/** World point → pixel (x, y) of a `width × height` image and its clip w (≤ 0: behind the camera). */
export function projectToPixel(viewProj: Mat4, p: Vec3, width: number, height: number): { x: number; y: number; w: number } {
  const clip = project(viewProj, p);
  const w = clip[3];
  if (w === 0) return { x: Number.NaN, y: Number.NaN, w };
  const ndcX = clip[0] / w;
  const ndcY = clip[1] / w;
  return { x: (ndcX * 0.5 + 0.5) * width, y: (0.5 - ndcY * 0.5) * height, w };
}

/** Orbit camera parameters: spherical coordinates around a target. */
export interface OrbitCamera {
  target: Vec3;
  /** Radians around +Y. 0 looks from +Z toward −Z. */
  yaw: number;
  /** Radians above the horizon (clamped away from the poles). */
  pitch: number;
  distance: number;
  fovY: number;
}

export interface OrbitView {
  eye: Vec3;
  view: Mat4;
  proj: Mat4;
  viewProj: Mat4;
}

/** The default framing of the Cornell box: the front opening looking in. */
export const DEFAULT_ORBIT: OrbitCamera = {
  target: [0, 1.25, 0],
  yaw: 0,
  pitch: 0.16,
  distance: 6.9,
  fovY: (42 * Math.PI) / 180,
};

/** Apply a drag (radians) and wheel (log distance) to an orbit camera, keeping it off the poles and inside sane bounds. */
export function orbitBy(camera: OrbitCamera, deltaYaw: number, deltaPitch: number, wheel: number): OrbitCamera {
  const pitch = Math.max(-1.35, Math.min(1.35, camera.pitch + deltaPitch));
  const yaw = camera.yaw + deltaYaw;
  const distance = Math.max(1.5, Math.min(40, camera.distance * Math.exp(wheel)));
  return { ...camera, yaw, pitch, distance };
}

/** Resolve an orbit camera to eye position and matrices for an aspect ratio. */
export function orbitView(camera: OrbitCamera, aspect: number, near = 0.05, far = 200): OrbitView {
  const cp = Math.cos(camera.pitch);
  const eye: Vec3 = [
    camera.target[0] + camera.distance * cp * Math.sin(camera.yaw),
    camera.target[1] + camera.distance * Math.sin(camera.pitch),
    camera.target[2] + camera.distance * cp * Math.cos(camera.yaw),
  ];
  const view = lookAt(eye, camera.target);
  const proj = perspective(camera.fovY, aspect, near, far);
  return { eye, view, proj, viewProj: mul(proj, view) };
}

/**
 * A unit UV sphere (radius 1, centred on the origin). Returns interleaved
 * `[x, y, z, nx, ny, nz]` per vertex (stride 24 B) and triangle indices.
 * The winding is clockwise-front as seen from outside — the convention the
 * bake's meshes follow (ADR-0014) and the viewer's pipelines expect.
 */
export function uvSphere(rings = 12, segments = 20): { vertices: Float32Array<ArrayBuffer>; indices: Uint16Array<ArrayBuffer> } {
  const vertices = new Float32Array((rings + 1) * (segments + 1) * 6);
  let v = 0;
  for (let r = 0; r <= rings; r++) {
    const phi = (r / rings) * Math.PI; // 0 at +Y pole
    const y = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    for (let s = 0; s <= segments; s++) {
      const theta = (s / segments) * Math.PI * 2;
      const x = sinPhi * Math.cos(theta);
      const z = sinPhi * Math.sin(theta);
      vertices.set([x, y, z, x, y, z], v);
      v += 6;
    }
  }
  const indices = new Uint16Array(rings * segments * 6);
  let i = 0;
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segments; s++) {
      const a = r * (segments + 1) + s;
      const b = a + segments + 1;
      // Clockwise-front seen from outside: (a, b, a+1) and (a+1, b, b+1) —
      // check: at +z side ... see the unit test (the sphere's front faces
      // must point outward).
      indices.set([a, b, a + 1, a + 1, b, b + 1], i);
      i += 6;
    }
  }
  return { vertices, indices };
}
