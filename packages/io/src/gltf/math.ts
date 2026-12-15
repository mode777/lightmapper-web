/**
 * Float32 4×4 transforms for the glTF node graph — column-major, like the
 * file (§3.5.3) and like `GLTFDocument::_arr_to_xform`'s `Transform3D`.
 *
 * Not a port (Godot's `Transform3D` is its own type); the *discipline* is
 * the repo's: everything here ends in a vertex buffer, so every product
 * and sum is rounded to binary32 as a `real_t = float` build would.
 */

const fr = Math.fround;

/** A column-major 4×4 transform: `m[column * 4 + row]`. */
export type Mat4 = number[];

export const IDENTITY: Mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** A unit quaternion (x, y, z, w) as a rotation matrix (the upper-left 3×3 of the result). */
export function quaternionToBasis(x: number, y: number, z: number, w: number): Mat4 {
  const xx = fr(x * x);
  const yy = fr(y * y);
  const zz = fr(z * z);
  const xy = fr(x * y);
  const xz = fr(x * z);
  const yz = fr(y * z);
  const wx = fr(w * x);
  const wy = fr(w * y);
  const wz = fr(w * z);
  const two = (v: number): number => fr(2 * v);
  const oneMinus = (v: number): number => fr(1 - v);
  // Rows of the rotation matrix, transposed into columns.
  return [
    oneMinus(fr(two(fr(yy + zz)))), two(fr(xy + wz)), two(fr(xz - wy)), 0,
    two(fr(xy - wz)), oneMinus(fr(two(fr(xx + zz)))), two(fr(yz + wx)), 0,
    two(fr(xz + wy)), two(fr(yz - wx)), oneMinus(fr(two(fr(xx + yy)))), 0,
    0, 0, 0, 1,
  ];
}

/** The local transform of a node given by TRS: `T · R · S`. */
export function trs(translation: number[] | undefined, rotation: number[] | undefined, scale: number[] | undefined): Mat4 {
  const [sx, sy, sz] = scale ?? [1, 1, 1];
  const [tx, ty, tz] = translation ?? [0, 0, 0];
  const r = rotation === undefined ? IDENTITY : quaternionToBasis(rotation[0]!, rotation[1]!, rotation[2]!, rotation[3]!);
  return [fr(r[0]! * sx), fr(r[1]! * sx), fr(r[2]! * sx), 0, fr(r[4]! * sy), fr(r[5]! * sy), fr(r[6]! * sy), 0, fr(r[8]! * sz), fr(r[9]! * sz), fr(r[10]! * sz), 0, tx, ty, tz, 1];
}

/** `a · b`. */
export function multiply(a: Mat4, b: Mat4): Mat4 {
  const out = new Array<number>(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      // a's row `row` dotted with b's column `col`.
      out[col * 4 + row] = fr(
        fr(fr(fr(a[row]! * b[col * 4]!) + fr(a[4 + row]! * b[col * 4 + 1]!)) + fr(a[8 + row]! * b[col * 4 + 2]!)) + fr(a[12 + row]! * b[col * 4 + 3]!),
      );
    }
  }
  return out;
}

/** `m · (x, y, z, 1)`. */
export function transformPoint(m: Mat4, x: number, y: number, z: number): [number, number, number] {
  return [
    fr(fr(fr(fr(m[0]! * x) + fr(m[4]! * y)) + fr(m[8]! * z)) + m[12]!),
    fr(fr(fr(fr(m[1]! * x) + fr(m[5]! * y)) + fr(m[9]! * z)) + m[13]!),
    fr(fr(fr(fr(m[2]! * x) + fr(m[6]! * y)) + fr(m[10]! * z)) + m[14]!),
  ];
}

/** The determinant of the upper-left 3×3. */
export function determinant3(m: Mat4): number {
  return fr(
    fr(fr(m[0]! * fr(fr(m[5]! * m[10]!) - fr(m[9]! * m[6]!))) - fr(m[4]! * fr(fr(m[1]! * m[10]!) - fr(m[9]! * m[2]!)))) +
      fr(m[8]! * fr(fr(m[1]! * m[6]!) - fr(m[5]! * m[2]!))),
  );
}

/**
 * `normal_xform.xform(n).normalized()` for `normal_xform =
 * xform.basis.inverse().transposed()` (LightmapGI::_bake): the inverse
 * transpose of the 3×3, applied to a normal.
 *
 * `(A⁻¹)ᵀ · n = cof(A) · n / det(A)`. The normalization removes the
 * magnitude of `det` but not its sign: a mirroring basis (a negative
 * determinant) must keep its normals pointing the way the inverse
 * transpose points them, so the sign is applied explicitly.
 */
export function transformNormal(m: Mat4, x: number, y: number, z: number): [number, number, number] {
  // The cofactor matrix of the upper-left 3×3 (column-major `m`).
  const c00 = fr(fr(m[5]! * m[10]!) - fr(m[9]! * m[6]!));
  const c01 = fr(fr(m[8]! * m[6]!) - fr(m[4]! * m[10]!));
  const c02 = fr(fr(m[4]! * m[9]!) - fr(m[8]! * m[5]!));
  const c10 = fr(fr(m[9]! * m[2]!) - fr(m[1]! * m[10]!));
  const c11 = fr(fr(m[0]! * m[10]!) - fr(m[8]! * m[2]!));
  const c12 = fr(fr(m[8]! * m[1]!) - fr(m[0]! * m[9]!));
  const c20 = fr(fr(m[1]! * m[6]!) - fr(m[5]! * m[2]!));
  const c21 = fr(fr(m[4]! * m[2]!) - fr(m[0]! * m[6]!));
  const c22 = fr(fr(m[0]! * m[5]!) - fr(m[4]! * m[1]!));
  const nx = fr(fr(fr(c00 * x) + fr(c01 * y)) + fr(c02 * z));
  const ny = fr(fr(fr(c10 * x) + fr(c11 * y)) + fr(c12 * z));
  const nz = fr(fr(fr(c20 * x) + fr(c21 * y)) + fr(c22 * z));
  const length = fr(Math.sqrt(fr(fr(fr(nx * nx) + fr(ny * ny)) + fr(nz * nz))));
  if (length === 0) return [0, 0, 0];
  const sign = determinant3(m) < 0 ? -1 : 1;
  return [fr((sign * nx) / length), fr((sign * ny) / length), fr((sign * nz) / length)];
}

/** The three columns of the upper-left 3×3 — Godot's `Basis`, as `unwrapForLightmap` takes it. */
export function basisColumns(m: Mat4): number[] {
  return [m[0]!, m[1]!, m[2]!, m[4]!, m[5]!, m[6]!, m[8]!, m[9]!, m[10]!];
}
