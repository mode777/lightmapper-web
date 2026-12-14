import { describe, expect, it } from 'vitest';
import {
  GODOT_CHART_OPTIONS,
  godotPackOptions,
  unwrapForLightmap,
  unwrapMesh,
  unwrapSoup,
} from '../src/index.js';

/**
 * Port of godot/modules/xatlas_unwrap/register_types.cpp @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0. The presets and the output
 * contract (xref + atlas-normalized UVs) are pinned here; chart/pack
 * geometry itself is upstream xatlas behavior.
 */

const quad = () => ({
  positions: new Float32Array([
    0, 0, 0,
    1, 0, 0,
    1, 1, 0,
    0, 1, 0,
  ]),
  normals: new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]),
  indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
});

describe('Godot presets', () => {
  it('chart options: fixWinding', () => {
    expect(GODOT_CHART_OPTIONS.fixWinding).toBe(true);
  });

  it('pack options: padding 1, maxChartSize 4094, blockAlign, texelsPerUnit = 1/texelSize', () => {
    const pack = godotPackOptions(0.2);
    expect(pack.padding).toBe(1);
    expect(pack.maxChartSize).toBe(4094); // 4096 - 2 for atlas padding
    expect(pack.blockAlign).toBe(true);
    expect(pack.texelsPerUnit).toBe(1 / 0.2);
  });
});

describe('unwrapMesh', () => {
  it('unwraps a unit quad with the Godot output contract', async () => {
    const q = quad();
    const result = await unwrapMesh({ ...q, texelSize: 0.25 });
    expect(result.indexCount).toBe(6);
    expect(result.vertexCount).toBeGreaterThanOrEqual(4);
    expect(result.sizeHint[0]).toBeGreaterThan(0);
    expect(result.sizeHint[1]).toBeGreaterThan(0);
    // xref maps back into the input vertices
    for (let i = 0; i < result.vertexCount; i++) {
      expect(result.vertexMap[i]).toBeLessThan(4);
      // UVs normalized by the atlas dims
      expect(result.uv[i * 2]).toBeGreaterThanOrEqual(0);
      expect(result.uv[i * 2]).toBeLessThanOrEqual(1);
      expect(result.uv[i * 2 + 1]).toBeGreaterThanOrEqual(0);
      expect(result.uv[i * 2 + 1]).toBeLessThanOrEqual(1);
    }
  });

  it('splits UV seams: a shared-corner cube unwraps to more vertices than it has', async () => {
    // Classic 8-corner cube: 12 triangles sharing vertices. Chart cuts
    // duplicate corners at UV seams, so the output must exceed 8.
    const corners = [
      0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, // bottom ring (z=0)
      0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, // top ring (z=1)
    ];
    const positions = new Float32Array(corners);
    const normals = new Float32Array(8 * 3); // flat normals; xatlas only charts with them
    normals.fill(0);
    // +Z, -Z, +X, -X, +Y, -Y (CCW from outside), indices into 0..7
    const faces: number[][] = [
      [4, 5, 6, 4, 6, 7], // +Z
      [1, 0, 3, 1, 3, 2], // -Z
      [5, 1, 2, 5, 2, 6], // +X
      [0, 4, 7, 0, 7, 3], // -X
      [7, 6, 2, 7, 2, 3], // +Y
      [0, 1, 5, 0, 5, 4], // -Y
    ];
    const indices = new Uint32Array(faces.flat());
    const result = await unwrapMesh({ positions, normals, indices, texelSize: 0.5 });
    expect(result.indexCount).toBe(36);
    expect(result.vertexCount).toBeGreaterThan(8);
    // xref still maps back into the 8 input corners
    for (let i = 0; i < result.vertexCount; i++) {
      expect(result.vertexMap[i]).toBeLessThan(8);
    }
  });

  it('throws for texelSize <= 0 (ERR_FAIL_COND)', async () => {
    const q = quad();
    await expect(unwrapMesh({ ...q, texelSize: 0 })).rejects.toThrow(RangeError);
    await expect(unwrapMesh({ ...q, texelSize: -1 })).rejects.toThrow(RangeError);
  });
});

describe('unwrapSoup', () => {
  it('rebuilds the soup with uv2 attached (xref expansion)', async () => {
    const q = quad();
    const soup = await unwrapSoup(q.positions, q.normals, 0.25, q.indices);
    expect(soup.triangleCount).toBe(2);
    expect(soup.positions.length).toBe(18);
    expect(soup.uv2.length).toBe(12);
    // xatlas re-indexes freely, so assert via membership: every soup corner
    // is one of the original quad corners, with its original normal.
    const corners = new Set(
      Array.from({ length: 4 }, (_, i) => Array.from(q.positions.slice(i * 3, i * 3 + 3)).join(',')),
    );
    for (let i = 0; i < 6; i++) {
      const p = Array.from(soup.positions.slice(i * 3, i * 3 + 3)).join(',');
      expect(corners.has(p)).toBe(true);
      expect(Array.from(soup.normals.slice(i * 3, i * 3 + 3))).toEqual([0, 0, 1]);
      // uv2 in 0..1 per corner
      expect(soup.uv2[i * 2]).toBeGreaterThanOrEqual(0);
      expect(soup.uv2[i * 2]).toBeLessThanOrEqual(1);
      expect(soup.uv2[i * 2 + 1]).toBeGreaterThanOrEqual(0);
      expect(soup.uv2[i * 2 + 1]).toBeLessThanOrEqual(1);
    }
  });
});

describe('unwrapForLightmap — the importer\'s path (ImporterMesh::lightmap_unwrap_cached)', () => {
  /** A unit quad in xy facing +z, plus one degenerate triangle (two corners coincide). */
  const quadWithSliver = () => {
    const q = quad();
    const positions = new Float32Array([...q.positions, 2, 2, 0, 2, 2, 0, 2, 3, 0]);
    const normals = new Float32Array([...q.normals, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const indices = new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6]);
    return { positions, normals, indices };
  };

  it('with the identity basis it is the bare callback plus its rebuild (unwrapSoup)', async () => {
    const q = quad();
    const a = await unwrapForLightmap({ ...q, texelSize: 0.25 });
    const b = await unwrapSoup(q.positions, q.normals, 0.25, q.indices);
    expect(a.positions).toEqual(b.positions);
    expect(a.normals).toEqual(b.normals);
    expect(a.uv2).toEqual(b.uv2);
    expect(a.sizeHint).toEqual(b.sizeHint);
    expect(a.droppedTriangles).toBe(0);
  });

  it('keeps only the scale: a node scaled ×2 gets twice the texels, unscaled output positions', async () => {
    // An 8×8 quad: big enough that padding and block alignment do not dominate.
    const big = { positions: new Float32Array(quad().positions.map((v) => v * 8)), normals: quad().normals, indices: quad().indices };
    const small = await unwrapForLightmap({ ...big, texelSize: 0.1 });
    const scaled = await unwrapForLightmap({ ...big, texelSize: 0.1, basis: [2, 0, 0, 0, 2, 0, 0, 0, 2] });
    // 80 texels a side unscaled, about 160 scaled (plus xatlas' own margin).
    expect(small.sizeHint[0]).toBeGreaterThan(70);
    expect(scaled.sizeHint[0]).toBeGreaterThan(small.sizeHint[0] * 1.8);
    expect(scaled.sizeHint[1]).toBeGreaterThan(small.sizeHint[1] * 1.8);
    // …but the soup carries the ORIGINAL vertices — the bake works in the mesh's own space.
    expect(scaled.positions).toEqual(small.positions);
    expect(scaled.triangleCount).toBe(2);
  });

  it('of a rotated basis only the column lengths matter', async () => {
    const q = quad();
    // Columns of length 3 and 2, rotated 90° about z (x ↔ y).
    const rotated = await unwrapForLightmap({ ...q, texelSize: 0.25, basis: [0, 3, 0, 2, 0, 0, 0, 0, 1] });
    const straight = await unwrapForLightmap({ ...q, texelSize: 0.25, basis: [3, 0, 0, 0, 2, 0, 0, 0, 1] });
    expect(rotated.sizeHint).toEqual(straight.sizeHint);
    expect(rotated.positions).toEqual(straight.positions);
  });

  it('drops degenerate triangles before xatlas, and rebuilds the rest from the original vertices', async () => {
    const input = quadWithSliver();
    const result = await unwrapForLightmap({ ...input, texelSize: 0.25 });
    expect(result.droppedTriangles).toBe(1);
    expect(result.triangleCount).toBe(2);
    expect(result.positions.length).toBe(2 * 9);
    // Normals are the originals, untouched (the importer re-adds `v.normal`).
    expect(result.normals.slice(0, 9)).toEqual(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]));
    for (let i = 0; i < 6; i++) {
      expect(result.uv2[i * 2]).toBeGreaterThanOrEqual(0);
      expect(result.uv2[i * 2]).toBeLessThanOrEqual(1);
    }
  });

  it('the filter is on squared edge length against FLT_EPSILON, after the scale', async () => {
    // A sliver whose corners are 0.005–0.011 apart: kept at scale 1 (0.005² > ε)…
    const q = quad();
    const input = {
      positions: new Float32Array([...q.positions, 2, 2, 0, 2.005, 2, 0, 2, 2.01, 0]),
      normals: new Float32Array([...q.normals, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
      indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 5, 6]),
    };
    expect((await unwrapForLightmap({ ...input, texelSize: 0.25 })).droppedTriangles).toBe(0);
    // …and dropped once the node scales x and y by 0.01 (0.00005² < ε), while the unit quad survives (0.01² > ε).
    const squashed = await unwrapForLightmap({ ...input, texelSize: 0.25, basis: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 1] });
    expect(squashed.droppedTriangles).toBe(1);
    expect(squashed.triangleCount).toBe(2);
  });

  it('a mesh left with nothing fails with a reason instead of unwrapping garbage', async () => {
    const input = quadWithSliver();
    input.indices = new Uint32Array([4, 5, 6]); // the sliver alone: all of it degenerate
    await expect(unwrapForLightmap({ ...input, texelSize: 0.25 })).rejects.toThrow(/every one of the mesh's 1 triangle\(s\) is degenerate/);
    // The same mesh squashed flat in y: the quad collapses with it.
    const q = quad();
    await expect(unwrapForLightmap({ ...q, texelSize: 0.25, basis: [1, 0, 0, 0, 0, 0, 0, 0, 1] })).rejects.toThrow(/degenerate after its scale/);
  });

  it('fails the way the importer does on bad input', async () => {
    const q = quad();
    await expect(unwrapForLightmap({ ...q, texelSize: 0 })).rejects.toThrow(RangeError);
    await expect(unwrapForLightmap({ ...q, texelSize: 0.25, normals: new Float32Array(3) })).rejects.toThrow(/normals length 3 does not match positions/);
    await expect(unwrapForLightmap({ ...q, texelSize: 0.25, basis: [1, 2, 3] })).rejects.toThrow(/basis must be 9 numbers/);
    await expect(unwrapForLightmap({ ...q, texelSize: 0.25, indices: new Uint32Array([0, 1, 9]) })).rejects.toThrow(/indexes vertex 9 of 4/);
  });
});
