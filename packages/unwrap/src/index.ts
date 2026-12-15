/**
 * Lightmap UV unwrapping — port of Godot's `xatlas_unwrap` module glue.
 *
 * Provenance: godot/modules/xatlas_unwrap/register_types.cpp
 * (`xatlas_mesh_lightmap_unwrap_callback`) @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0
 * License: MIT (Godot Engine contributors; see NOTICE.md). The xatlas
 * runtime is consumed via the `xatlas-wasm` package (WebAssembly build of
 * upstream xatlas, MIT) — the "own emscripten wrapper" fallback path of
 * ADR-0002, materialized.
 *
 * Godot's presets are reproduced exactly:
 *   ChartOptions: fixWinding = true
 *   PackOptions:  padding = 1,
 *                 maxChartSize = 4094  (lightmap atlas needs 2px between
 *                                       meshes, so 4096 - 2),
 *                 blockAlign = true,
 *                 texelsPerUnit = 1 / texelSize
 * and the output contract: per-vertex `xref` back-mapping plus UVs
 * normalized by the atlas dimensions (`uv / width`, `uv / height`).
 *
 * PORT notes:
 *  - Godot's MD5-based editor unwrap *cache* is omitted — it only avoids
 *    recompute inside the editor; bake behavior is identical without it.
 *  - The callback itself filters nothing; its one caller does
 *    (`ImporterMesh::lightmap_unwrap_cached`, ported below as
 *    `unwrapForLightmap`): the node's scale and an epsilon filter for
 *    degenerate triangles. `unwrapMesh` / `unwrapSoup` are the bare
 *    callback for meshes already in world space.
 */

import createXAtlas, { type ChartOptions, type PackOptions, type XAtlas, type XAtlasModule } from 'xatlas-wasm';

const fr = Math.fround;

/** Godot's chart options (single preset — `fixWinding`). */
export const GODOT_CHART_OPTIONS: ChartOptions = {
  fixWinding: true,
};

/** Godot's pack options as a function of the requested texel size. */
export function godotPackOptions(texelSize: number): PackOptions {
  return {
    padding: 1,
    maxChartSize: 4094, // Lightmap atlassing needs 2 for padding between meshes, so 4096-2
    blockAlign: true,
    texelsPerUnit: 1 / texelSize,
  };
}

/** Unwrap input: flat xyz positions/normals plus optional triangle indices. */
export interface UnwrapInput {
  positions: Float32Array;
  normals: Float32Array;
  /** Triangle-list indices into the vertex arrays; sequential soup if omitted. */
  indices?: Uint32Array;
  /** World units per lightmap texel (Godot `p_texel_size`; must be > 0). */
  texelSize: number;
}

/** Unwrap output, mirroring the C++ callback's return arrays. */
export interface UnwrapResult {
  /**
   * UV per OUTPUT vertex, normalized to 0–1 by the atlas dims
   * (Godot: `uv / w`, `uv / h`, binary32).
   */
  uv: Float32Array;
  /** xref per output vertex → input vertex index (C++ `r_vertex`). */
  vertexMap: Uint32Array;
  /** Output triangle indices (C++ `r_index`; count matches the input). */
  indices: Uint32Array;
  vertexCount: number;
  indexCount: number;
  /** Atlas dimensions (C++ `r_size_hint`). */
  sizeHint: [number, number];
}

/** Module-level wasm instance (loading is async and expensive; share it). */
let modulePromise: Promise<XAtlasModule> | null = null;

/** Get (or create) the shared xatlas wasm module. */
export function getXAtlasModule(): Promise<XAtlasModule> {
  modulePromise ??= createXAtlas();
  return modulePromise;
}

/**
 * Unwrap one mesh into lightmap UVs (port of the non-cached branch of
 * `xatlas_mesh_lightmap_unwrap_callback`).
 */
export async function unwrapMesh(input: UnwrapInput): Promise<UnwrapResult> {
  if (!(input.texelSize > 0)) {
    // ERR_FAIL_COND_V_MSG(p_texel_size <= 0.0f, ...)
    throw new RangeError('Texel size must be greater than 0.');
  }

  const xatlas = await getXAtlasModule();
  let atlas: XAtlas | null = null;
  try {
    atlas = xatlas.createAtlas();

    const err = atlas.addMesh({
      positions: input.positions,
      normals: input.normals,
      indices: input.indices,
    });
    if (err !== 0) {
      throw new Error(`xatlas AddMesh failed: ${xatlas.addMeshErrorString(err)}`);
    }

    atlas.generate(GODOT_CHART_OPTIONS, godotPackOptions(input.texelSize));

    const w = atlas.width;
    const h = atlas.height;
    if (w === 0 || h === 0) {
      throw new Error('xatlas could not generate an atlas: the mesh has no area'); // "no area"
    }

    const mesh = atlas.getMesh(0);
    const uv = new Float32Array(mesh.vertexCount * 2);
    const vertexMap = new Uint32Array(mesh.vertexCount);
    for (let i = 0; i < mesh.vertexCount; i++) {
      vertexMap[i] = mesh.vertices[i].xref;
      // Normalize by atlas dimensions, exactly like the C++ float math.
      uv[i * 2] = fr(mesh.vertices[i].uv[0] / w);
      uv[i * 2 + 1] = fr(mesh.vertices[i].uv[1] / h);
    }

    const indices = mesh.indices.slice();

    return {
      uv,
      vertexMap,
      indices,
      vertexCount: mesh.vertexCount,
      indexCount: mesh.indexCount,
      sizeHint: [w, h],
    };
  } finally {
    atlas?.destroy();
  }
}

/**
 * The importer's lightmap unwrap — the port of
 * `ImporterMesh::lightmap_unwrap_cached`
 * (godot/scene/resources/3d/importer_mesh.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0), which is what Godot's scene
 * importer calls for a mesh without usable UV2 ("Generate Lightmap UV(s)").
 *
 * What it adds around the xatlas callback (`unwrapMesh`):
 *  - the node's *scale* is kept and applied to the positions fed to xatlas
 *    ("Keep only the scale": the chart density then matches the scaled
 *    mesh), with the matching normal transform;
 *  - degenerate triangles — two corners closer than FLT_EPSILON in
 *    squared distance — are dropped before the callback;
 *  - the output is rebuilt as the surfaces were: position and normal of
 *    each corner come from the ORIGINAL vertex (via xref), the lightmap UV
 *    from the output vertex; the triangle order is the input's, so a
 *    clockwise-front winding survives;
 *  - the mesh's lightmap size hint becomes the unwrap atlas size
 *    (`set_lightmap_size_hint(Size2(size_x, size_y))`).
 *
 * Float32 discipline: scale lengths, scaled positions and the degeneracy
 * test follow Godot's float arithmetic operation for operation.
 */
export interface LightmapUnwrapInput {
  /** xyz per vertex, in the mesh's own space (Godot hands the importer the mesh's local vertices). */
  positions: Float32Array;
  /** xyz per vertex (the importer skips surfaces without normals; this function requires them). */
  normals: Float32Array;
  /** Triangle-list indices into the vertex arrays; sequential soup if omitted. */
  indices?: Uint32Array;
  /** World units per lightmap texel (Godot `p_texel_size`, the importer's `lightmap_texel_size`). */
  texelSize: number;
  /**
   * The node's basis, column-major (9 numbers, Godot `Basis`), of which
   * only the column lengths are used. Default: the identity.
   */
  basis?: ArrayLike<number>;
}

export interface LightmapUnwrapped {
  /** Triangle soup, xyz — the original, unscaled positions (xref-expanded). */
  positions: Float32Array;
  /** Triangle soup normals — the originals. */
  normals: Float32Array;
  /** Normalized atlas-space UV2 per soup corner (`uv / width`, `uv / height`, binary32). */
  uv2: Float32Array;
  /**
   * Per soup corner, the ORIGINAL vertex it was rebuilt from (the output
   * vertex's xref) — lets a caller carry other per-vertex attributes (a
   * material UV) across the rebuild.
   */
  sourceVertex: Uint32Array;
  triangleCount: number;
  /** The unwrap atlas size in texels — Godot's lightmap size hint of the mesh. */
  sizeHint: [number, number];
  /** Triangles the epsilon filter dropped. */
  droppedTriangles: number;
}

/** `eps` "Taken from xatlas.h" (importer_mesh.cpp). */
const DEGENERATE_EPSILON = 1.19209290e-7;

/** Godot `Vector3::length()`, in float32. */
function length32(x: number, y: number, z: number): number {
  return fr(Math.sqrt(fr(fr(fr(x * x) + fr(y * y)) + fr(z * z))));
}

/** `(p0 − p1).length_squared() < eps || …` — importer_mesh.cpp. */
function isDegenerate(p: Float32Array, i0: number, i1: number, i2: number): boolean {
  const d2 = (a: number, b: number): number => {
    const x = fr(p[a * 3]! - p[b * 3]!);
    const y = fr(p[a * 3 + 1]! - p[b * 3 + 1]!);
    const z = fr(p[a * 3 + 2]! - p[b * 3 + 2]!);
    return fr(fr(fr(x * x) + fr(y * y)) + fr(z * z)); // Vector3::length_squared()
  };
  return d2(i0, i1) < DEGENERATE_EPSILON || d2(i1, i2) < DEGENERATE_EPSILON || d2(i2, i0) < DEGENERATE_EPSILON;
}

/**
 * Reassemble the soup the way `lightmap_unwrap_cached` commits its
 * surfaces: for each output triangle corner, position and normal of the
 * original vertex the output vertex references, and the generated UV2.
 */
function rebuildSoup(positions: Float32Array, normals: Float32Array, result: UnwrapResult): UnwrappedSoup {
  const triangleCount = result.indexCount / 3;
  const outPositions = new Float32Array(triangleCount * 9);
  const outNormals = new Float32Array(triangleCount * 9);
  const outUv2 = new Float32Array(triangleCount * 6);
  const sourceVertex = new Uint32Array(triangleCount * 3);
  for (let t = 0; t < triangleCount; t++) {
    for (let k = 0; k < 3; k++) {
      const outputVertex = result.indices[t * 3 + k]!;
      const source = result.vertexMap[outputVertex]!;
      sourceVertex[t * 3 + k] = source;
      outPositions.set(positions.subarray(source * 3, source * 3 + 3), (t * 3 + k) * 3);
      outNormals.set(normals.subarray(source * 3, source * 3 + 3), (t * 3 + k) * 3);
      outUv2.set(result.uv.subarray(outputVertex * 2, outputVertex * 2 + 2), (t * 3 + k) * 2);
    }
  }
  return {
    positions: outPositions,
    normals: outNormals,
    uv2: outUv2,
    sourceVertex,
    triangleCount,
    sizeHint: result.sizeHint,
  };
}

/**
 * Unwrap a mesh the way Godot's scene importer does (see the block
 * comment above). Runs in-process; `UnwrapWorker` hosts it off the main
 * thread.
 */
export async function unwrapForLightmap(input: LightmapUnwrapInput): Promise<LightmapUnwrapped> {
  if (!(input.texelSize > 0)) {
    // ERR_FAIL_COND_V_MSG(p_texel_size <= 0.0f, ...)
    throw new RangeError('Texel size must be greater than 0.');
  }
  if (input.normals.length !== input.positions.length) {
    throw new TypeError(`unwrapForLightmap: normals length ${input.normals.length} does not match positions (${input.positions.length})`);
  }
  const vertexCount = input.positions.length / 3;

  // "Keep only the scale": the lengths of the basis' columns.
  const b = input.basis ?? IDENTITY_BASIS;
  if (b.length !== 9) {
    throw new TypeError(`unwrapForLightmap: basis must be 9 numbers (column-major), got ${b.length}`);
  }
  const scale: [number, number, number] = [
    length32(b[0]!, b[1]!, b[2]!),
    length32(b[3]!, b[4]!, b[5]!),
    length32(b[6]!, b[7]!, b[8]!),
  ];
  // `transform.basis.inverse().transposed()` of a diagonal matrix is itself.
  const normalScale: [number, number, number] = [fr(1 / scale[0]), fr(1 / scale[1]), fr(1 / scale[2])];

  const scaledPositions = new Float32Array(vertexCount * 3);
  const scaledNormals = new Float32Array(vertexCount * 3);
  for (let v = 0; v < vertexCount; v++) {
    // transform.xform(v): columns × components, of a diagonal basis.
    scaledPositions[v * 3] = fr(scale[0] * input.positions[v * 3]!);
    scaledPositions[v * 3 + 1] = fr(scale[1] * input.positions[v * 3 + 1]!);
    scaledPositions[v * 3 + 2] = fr(scale[2] * input.positions[v * 3 + 2]!);
    // normal_basis.xform(n).normalized()
    const nx = fr(normalScale[0] * input.normals[v * 3]!);
    const ny = fr(normalScale[1] * input.normals[v * 3 + 1]!);
    const nz = fr(normalScale[2] * input.normals[v * 3 + 2]!);
    const len = length32(nx, ny, nz);
    scaledNormals[v * 3] = len > 0 ? fr(nx / len) : 0;
    scaledNormals[v * 3 + 1] = len > 0 ? fr(ny / len) : 0;
    scaledNormals[v * 3 + 2] = len > 0 ? fr(nz / len) : 0;
  }

  // The degenerate-triangle filter, on the scaled positions.
  const sourceIndexCount = input.indices?.length ?? vertexCount;
  const triangleCount = sourceIndexCount / 3;
  const kept: number[] = [];
  let dropped = 0;
  for (let t = 0; t < triangleCount; t++) {
    const i0 = input.indices ? input.indices[t * 3]! : t * 3;
    const i1 = input.indices ? input.indices[t * 3 + 1]! : t * 3 + 1;
    const i2 = input.indices ? input.indices[t * 3 + 2]! : t * 3 + 2;
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) {
      // ERR_FAIL_INDEX_V(rindices[…], rvertices.size(), ERR_INVALID_DATA)
      throw new RangeError(`unwrapForLightmap: triangle ${t} indexes vertex ${Math.max(i0, i1, i2)} of ${vertexCount}`);
    }
    if (isDegenerate(scaledPositions, i0, i1, i2)) {
      dropped++;
      continue;
    }
    kept.push(i0, i1, i2);
  }
  // PORT: with nothing left, the callback would see an empty index buffer —
  // which xatlas reads as "unindexed" and unwraps the raw vertex array as
  // triangles. Fail instead, the way the bake would a frame later.
  if (kept.length === 0) {
    throw new Error(
      `unwrapForLightmap: every one of the mesh's ${triangleCount} triangle(s) is degenerate after its scale ` +
        `(an edge shorter than ${Math.sqrt(DEGENERATE_EPSILON).toExponential(2)} world units) — nothing to unwrap`,
    );
  }
  const indices = Uint32Array.from(kept);

  // The callback (modules/xatlas_unwrap) — on the scaled, filtered mesh.
  const result = await unwrapMesh({
    positions: scaledPositions,
    normals: scaledNormals,
    indices,
    texelSize: input.texelSize,
  });

  const soup = rebuildSoup(input.positions, input.normals, result);
  return { ...soup, sizeHint: result.sizeHint, droppedTriangles: dropped };
}

const IDENTITY_BASIS: readonly number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/**
 * A mesh fully prepared for the bake pipeline: triangle soup with UV2
 * attached, rebuilt the way `ImporterMesh::lightmap_unwrap_cached`
 * reassembles surfaces — position/normal come from the ORIGINAL vertex
 * (via xref), the lightmap UV comes from the OUTPUT vertex.
 */
export interface UnwrappedSoup {
  /** Triangle soup, xyz (xref-expanded original positions). */
  positions: Float32Array;
  /** Triangle soup normals (xref-expanded originals). */
  normals: Float32Array;
  /** Normalized atlas-space UV2 per soup corner. */
  uv2: Float32Array;
  /** Per soup corner, the original vertex it was rebuilt from (the output vertex's xref). */
  sourceVertex: Uint32Array;
  triangleCount: number;
  /** Lightmap image dimensions this mesh expects (size hint). */
  sizeHint: [number, number];
}

/**
 * Unwrap a triangle soup (or indexed mesh) already in world space and
 * rebuild it as the atlas-ready soup the accel structure consumes (`uv2`
 * attached). The bare callback: no scale, no degenerate-triangle filter —
 * `unwrapForLightmap` is the importer's path.
 */
export async function unwrapSoup(
  positions: Float32Array,
  normals: Float32Array,
  texelSize: number,
  indices?: Uint32Array,
): Promise<UnwrappedSoup> {
  const result = await unwrapMesh({ positions, normals, indices, texelSize });
  return rebuildSoup(positions, normals, result);
}

/* Browser worker hosting (the classes are lazy — constructing the worker
 * is the only browser-specific step). */
export { UnwrapWorker } from './unwrap-worker-client.js';
export type { LightmapUnwrapRequestMessage, UnwrapRequestMessage, UnwrapResponseMessage } from './worker.js';

