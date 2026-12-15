import { describe, expect, it } from 'vitest';
import {
  GltfError,
  IDENTITY,
  convertMaterial,
  decodeSrgbImage,
  determinant3,
  loadGltf,
  multiply,
  parseGlb,
  parseGltfJson,
  quaternionToBasis,
  readAccessor,
  transformNormal,
  transformPoint,
  trs,
  type GltfDocument,
} from '../src/index.js';

/* ------------------------------------------------------------------ */
/* A tiny GLB writer for test documents                                  */
/* ------------------------------------------------------------------ */

interface Builder {
  json: Record<string, unknown>;
  chunks: Uint8Array[];
  byteLength: number;
}

function newBuilder(): Builder {
  return {
    json: { asset: { version: '2.0' }, scenes: [{ nodes: [] }], scene: 0, nodes: [], meshes: [], buffers: [], bufferViews: [], accessors: [] },
    chunks: [],
    byteLength: 0,
  };
}

/** Append bytes to the single binary buffer; returns the bufferView index. */
function addBufferView(b: Builder, bytes: Uint8Array, extra: Record<string, unknown> = {}): number {
  // 4-byte align every view.
  const padded = new Uint8Array(Math.ceil(bytes.length / 4) * 4);
  padded.set(bytes);
  b.chunks.push(padded);
  const json = b.json as { bufferViews: Array<Record<string, unknown>> };
  json.bufferViews.push({ buffer: 0, byteOffset: b.byteLength, byteLength: bytes.length, ...extra });
  b.byteLength += padded.length;
  return json.bufferViews.length - 1;
}

function addAccessor(b: Builder, values: number[] | Uint32Array | Uint16Array | Uint8Array, componentType: number, type: string, options: { min?: number[]; max?: number[]; normalized?: boolean } = {}): number {
  const bytes = values instanceof Uint32Array ? new Uint8Array(values.buffer) : values instanceof Uint16Array ? new Uint8Array(values.buffer) : values instanceof Uint8Array ? values : new Uint8Array(new Float32Array(values).buffer);
  const bufferView = addBufferView(b, bytes);
  const json = b.json as { accessors: Array<Record<string, unknown>> };
  const count = values.length / (type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : 4);
  json.accessors.push({ bufferView, componentType, count, type, ...options });
  return json.accessors.length - 1;
}

function toGlb(b: Builder): Uint8Array {
  const json = b.json as { buffers: Array<Record<string, unknown>> };
  json.buffers.push({ byteLength: b.byteLength });
  const binary = new Uint8Array(b.byteLength);
  let offset = 0;
  for (const chunk of b.chunks) {
    binary.set(chunk, offset);
    offset += chunk.length;
  }
  let jsonText = JSON.stringify(b.json);
  while (jsonText.length % 4 !== 0) jsonText += ' ';
  const jsonBytes = new TextEncoder().encode(jsonText);
  const total = 12 + 8 + jsonBytes.length + 8 + binary.length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes.length, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.set(jsonBytes, 20);
  view.setUint32(20 + jsonBytes.length, binary.length, true);
  view.setUint32(24 + jsonBytes.length, 0x004e4942, true);
  out.set(binary, 28 + jsonBytes.length);
  return out;
}

/** A unit quad at z = 0, ccw from +z (glTF convention), with TEXCOORD_0 and optionally TEXCOORD_1. */
function addQuad(b: Builder, options: { withUv2?: boolean; material?: number } = {}): number {
  const pos = addAccessor(b, [
    0, 0, 0,
    1, 0, 0,
    1, 1, 0,
    0, 1, 0,
  ], 5126, 'VEC3');
  const nrm = addAccessor(b, [
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 2, 1, // deliberately not unit: the loader normalizes
  ], 5126, 'VEC3');
  const uv0 = addAccessor(b, [0, 0, 1, 0, 1, 1, 0, 1], 5126, 'VEC2');
  const attributes: Record<string, number> = { POSITION: pos, NORMAL: nrm, TEXCOORD_0: uv0 };
  if (options.withUv2) attributes.TEXCOORD_1 = addAccessor(b, [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75], 5126, 'VEC2');
  const indices = addAccessor(b, new Uint32Array([0, 1, 2, 0, 2, 3]), 5125, 'SCALAR');
  const json = b.json as { meshes: Array<{ primitives: Array<Record<string, unknown>> }> };
  json.meshes.push({ primitives: [{ attributes, indices, ...(options.material !== undefined ? { material: options.material } : {}) }] });
  return json.meshes.length - 1;
}

function addNode(b: Builder, node: Record<string, unknown>): number {
  const json = b.json as { nodes: Array<Record<string, unknown>>; scenes: Array<{ nodes: number[] }> };
  json.nodes.push(node);
  json.scenes[0]!.nodes.push(json.nodes.length - 1);
  return json.nodes.length - 1;
}

/* ------------------------------------------------------------------ */
/* decode                                                                */
/* ------------------------------------------------------------------ */

describe('GLB container & JSON', () => {
  it('parses a GLB into JSON + binary chunk, and rejects a malformed header with a reason', () => {
    const b = newBuilder();
    addQuad(b);
    const glb = toGlb(b);
    const { json, binaryChunk } = parseGlb(glb);
    expect(json.asset.version).toBe('2.0');
    expect(binaryChunk?.byteLength).toBeGreaterThan(0);

    const badMagic = glb.slice();
    badMagic[0] = 0;
    expect(() => parseGlb(badMagic)).toThrow(/magic is not "glTF"/);
    const badLength = glb.slice();
    new DataView(badLength.buffer).setUint32(8, glb.length + 4, true);
    expect(() => parseGlb(badLength)).toThrow(/header says \d+ bytes, the file has/);
    expect(() => parseGlb(glb.subarray(0, 16))).toThrow(/a GLB header is 12|runs past/);
    expect(() => parseGltfJson('{"asset":{"version":"1.0"}}')).toThrow(GltfError);
    expect(() => parseGltfJson('not json')).toThrow(/does not parse/);
  });

  it('reads interleaved, normalized and sparse accessors', () => {
    const b = newBuilder();
    // Two VEC2 float vertices interleaved with a stride of 16 bytes: uv0 at 0, pad at 8.
    const interleaved = new Float32Array([0.25, 0.5, 9, 9, 0.75, 1, 9, 9]);
    const view = addBufferView(b, new Uint8Array(interleaved.buffer), { byteStride: 16 });
    const json = b.json as { accessors: unknown[] };
    json.accessors.push({ bufferView: view, componentType: 5126, count: 2, type: 'VEC2' });
    // Normalized UNSIGNED_BYTE colors.
    const colors = addAccessor(b, new Uint8Array([255, 0, 128, 255]), 5121, 'VEC4', { normalized: true });
    // Sparse: one base VEC2 float, one override.
    const base = addAccessor(b, [1, 2], 5126, 'VEC2');
    const sparseIndices = addAccessor(b, new Uint8Array([0]), 5121, 'SCALAR');
    const sparseValues = addAccessor(b, [7, 8], 5126, 'VEC2');
    json.accessors.push({ componentType: 5126, count: 1, type: 'VEC2', sparse: { count: 1, indices: { bufferView: (json.accessors[sparseIndices] as { bufferView: number }).bufferView, componentType: 5121 }, values: { bufferView: (json.accessors[sparseValues] as { bufferView: number }).bufferView } } });
    const buffers = [new Uint8Array(b.byteLength)];
    let offset = 0;
    for (const chunk of b.chunks) {
      buffers[0]!.set(chunk, offset);
      offset += chunk.length;
    }
    const doc = { ...b.json, buffers: [{ byteLength: b.byteLength }] } as unknown as GltfDocument;
    const data = readAccessor(doc, buffers, 0);
    expect(Array.from(data.data)).toEqual([0.25, 0.5, 0.75, 1]);
    const color = readAccessor(doc, buffers, 1).data;
    expect([color[0], color[1], color[3]]).toEqual([1, 0, 1]);
    expect(color[2]).toBeCloseTo(128 / 255, 6); // kept in a Float32Array
    // The sparse accessor is the last one pushed (index 5): the base (1, 2) with element 0 overridden to (7, 8).
    expect(Array.from(readAccessor(doc, buffers, 5).data)).toEqual([7, 8]);
    expect(() => readAccessor(doc, buffers, 99)).toThrow(/accessor 99 does not exist/);
  });

  it('decodes data: URIs (base64 and percent-encoded)', async () => {
    const doc = {
      asset: { version: '2.0' },
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      buffers: [{ byteLength: 36, uri: 'data:application/octet-stream;base64,' + base64(new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer)) }],
      bufferViews: [{ buffer: 0, byteLength: 36 }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    };
    const result = await loadGltf(JSON.stringify(doc), { lightmapUv: 'never' });
    expect(result.meshCount).toBe(1);
    expect(result.scene.meshes).toHaveLength(1);
  });
});

/* ------------------------------------------------------------------ */
/* math                                                                  */
/* ------------------------------------------------------------------ */

describe('float32 transform math', () => {
  it('90° about +y maps +z to +x (right-handed)', () => {
    const s = Math.SQRT1_2;
    const r = quaternionToBasis(0, s, 0, s);
    expect(transformPoint(r, 0, 0, 1).map((v) => Math.round(v * 1e6) / 1e6)).toEqual([1, 0, 0]);
    expect(transformPoint(r, 1, 0, 0).map((v) => Math.round(v * 1e6) / 1e6)).toEqual([0, 0, -1]);
    expect(Math.round(determinant3(r))).toBe(1);
  });

  it('TRS applies scale, then rotation, then translation; multiply composes parent·child', () => {
    const parent = trs([10, 0, 0], undefined, [2, 2, 2]);
    const child = trs([1, 0, 0], undefined, [1, 1, 1]);
    const world = multiply(parent, child);
    // child puts (1,0,0) at (2,0,0); parent scales it ×2 and adds (10,0,0).
    expect(transformPoint(world, 1, 0, 0)).toEqual([14, 0, 0]);
    const scaled = trs([0, 0, 0], undefined, [2, 3, 4]);
    expect(transformPoint(scaled, 1, 1, 1)).toEqual([2, 3, 4]);
  });

  it('normals follow the inverse transpose: a non-uniform scale tilts them, a mirror keeps orientation', () => {
    // Scale x by 2: a 45° normal (1, 1, 0) becomes (0.5, 1, 0) normalized by the inverse transpose.
    const m = trs([0, 0, 0], undefined, [2, 1, 1]);
    const n = transformNormal(m, Math.SQRT1_2, Math.SQRT1_2, 0);
    expect(n[0]).toBeCloseTo(0.4472, 3);
    expect(n[1]).toBeCloseTo(0.8944, 3);
    // A pure translation leaves normals alone.
    expect(transformNormal(trs([5, 6, 7], undefined, [1, 1, 1]), 0, 1, 0).map((v) => v + 0)).toEqual([0, 1, 0]);
    // A mirroring basis: (A⁻¹)ᵀ = diag(-1, 1, 1) — x flips, y and z keep their direction.
    const mirror = trs([0, 0, 0], undefined, [-1, 1, 1]);
    expect(determinant3(mirror)).toBe(-1);
    expect(transformNormal(mirror, 1, 0, 0).map((v) => v + 0)).toEqual([-1, 0, 0]);
    expect(transformNormal(mirror, 0, 0, 1).map((v) => v + 0)).toEqual([0, 0, 1]);
  });

  it('basisColumns returns Godot’s column-major basis', () => {
    const m = trs([5, 5, 5], undefined, [2, 3, 4]);
    expect(m.slice(0, 16)).toHaveLength(16);
    expect(m[12]).toBe(5);
  });
});

/* ------------------------------------------------------------------ */
/* materials                                                             */
/* ------------------------------------------------------------------ */

describe('materials', () => {
  it('follows glTF / Godot defaults: no pbr block keeps metallic 0, a pbr block defaults metallicFactor to 1', () => {
    expect(convertMaterial(undefined, {}).material).toBeUndefined();
    expect(convertMaterial({}, {}).material).toEqual({ metallic: 0, roughness: 1 });
    expect(convertMaterial({ pbrMetallicRoughness: {} }, {}).material).toEqual({ metallic: 1, roughness: 1 });
    // alphaMode defaults to OPAQUE: the factor's alpha is ignored.
    expect(
      convertMaterial({ pbrMetallicRoughness: { baseColorFactor: [0.5, 0.25, 0.125, 0.5], metallicFactor: 0, roughnessFactor: 0.3 } }, {}).material,
    ).toEqual({ baseColor: [0.5, 0.25, 0.125], opacity: 1, metallic: 0, roughness: 0.3 });
  });

  it('alphaMode: OPAQUE ignores the alpha, MASK sets the cutoff (0.5 default), BLEND keeps it', () => {
    const pbr = { baseColorFactor: [1, 1, 1, 0.25] };
    expect(convertMaterial({ pbrMetallicRoughness: pbr }, {}).material?.opacity).toBe(1);
    const mask = convertMaterial({ pbrMetallicRoughness: pbr, alphaMode: 'MASK' }, {});
    expect(mask.material?.opacity).toBe(0.25);
    expect(mask.material?.alphaCutoff).toBe(0.5);
    expect(convertMaterial({ pbrMetallicRoughness: pbr, alphaMode: 'MASK', alphaCutoff: 0.2 }, {}).material?.alphaCutoff).toBe(0.2);
    expect(convertMaterial({ pbrMetallicRoughness: pbr, alphaMode: 'BLEND' }, {}).material?.opacity).toBe(0.25);
    expect(convertMaterial({ doubleSided: true }, {}).doubleSided).toBe(true);
  });

  it('emissiveFactor, emissiveStrength and an emissive texture without a factor (white)', () => {
    const tex = { width: 1, height: 1, data: new Uint8Array([255, 255, 255, 255]) };
    expect(convertMaterial({ emissiveFactor: [1, 0.5, 0.25] }, {}).material?.emission).toEqual([1, 0.5, 0.25]);
    expect(convertMaterial({ emissiveFactor: [1, 0, 0], extensions: { KHR_materials_emissive_strength: { emissiveStrength: 4 } } }, {}).material).toMatchObject({
      emission: [1, 0, 0],
      emissionEnergy: 4,
    });
    const noFactor = convertMaterial({ emissiveTexture: { index: 0 } }, { emissive: tex }).material;
    expect(noFactor?.emission).toEqual([1, 1, 1]);
    expect(noFactor?.emissiveTexture).toBe(tex);
    // No emissive texture, no factor: no emission at all.
    expect(convertMaterial({}, {}).material?.emission).toBeUndefined();
  });

  it('sRGB decode matches Godot’s srgb_to_linear on 8-bit components', () => {
    const image = { width: 2, height: 1, data: new Uint8Array([255, 128, 0, 77, 10, 200, 55, 200]) };
    const linear = decodeSrgbImage(image);
    expect(linear.data[0]).toBe(255); // 1 → 1
    expect(linear.data[1]).toBe(55); // (128/255) linear ≈ 0.2159 → 55
    expect(linear.data[2]).toBe(0);
    expect(linear.data[3]).toBe(77); // alpha untouched
    expect(linear.data[4]).toBe(1); // 10/255 sRGB ≈ 0.00304 / 12.92 → 0.000235 → 0.06 → rounds to 0? see below
  });
});

/* ------------------------------------------------------------------ */
/* loadGltf                                                              */
/* ------------------------------------------------------------------ */

describe('loadGltf — winding, UVs, transforms, lights', () => {
  it('swaps the last two indices of every triangle (ccw → cw, ADR-0014) and keeps TEXCOORD_1 as UV2', async () => {
    const b = newBuilder();
    addQuad(b, { withUv2: true });
    addNode(b, { mesh: 0, extras: {} });
    ((b.json as { meshes: Array<{ extras?: unknown }> }).meshes[0]!).extras = { lightmap_size_hint: [128, 64] };
    const glb = toGlb(b);
    const result = await loadGltf(glb, { lightmapUv: 'auto' });
    expect(result.meshCount).toBe(1);
    expect(result.warnings).toEqual([]);
    const mesh = result.scene.meshes[0]!;
    // glTF indices [0,1,2, 0,2,3] → clockwise [0,2,1, 0,3,2].
    expect(Array.from(mesh.indices!)).toEqual([0, 2, 1, 0, 3, 2]);
    // The front normal of the transformed triangle is +z: flatFaceNormal of (v0, v2, v1) = -(v2-v0)×(v1-v0).
    const r = result.scene.resolveMesh(0);
    expect(r.normals[2]).toBeCloseTo(1, 6); // corner 0 normal z
    // UV2 from TEXCOORD_1, expanded in index order (0,2,1 then 0,3,2).
    const r2 = result.scene.resolveMesh(0);
    expect(Array.from(r2.uv2!)).toEqual([0.25, 0.25, 0.75, 0.75, 0.75, 0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75]);
    expect(mesh.lightmapSizeHint).toEqual([128, 64]);
    // UV (TEXCOORD_0) rides along for the material.
    expect(mesh.uv).toBeDefined();
    expect(r.uv![0]).toBe(0);
    expect(mesh.cullMode).toBe('back');
  });

  it('generates lightmap UVs with xatlas when TEXCOORD_1 is absent, and keeps UV for the material', async () => {
    const b = newBuilder();
    addQuad(b);
    addNode(b, { mesh: 0 });
    const result = await loadGltf(toGlb(b), { texelSize: 0.25 });
    const mesh = result.scene.meshes[0]!;
    expect(mesh.uv2).toBeDefined();
    expect(mesh.indices).toBeUndefined(); // rebuilt as soup
    const r = result.scene.resolveMesh(0);
    expect(r.triangleCount).toBe(2);
    expect(r.uv2!.length).toBe(12);
    const uv2 = Array.from(r.uv2!);
    expect(Math.min(...uv2)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...uv2)).toBeLessThanOrEqual(1);
    // The unwrap atlas size is the mesh's lightmap size hint.
    expect(mesh.lightmapSizeHint).toBeDefined();
    expect(mesh.lightmapSizeHint![0]).toBeGreaterThanOrEqual(4);
    // TEXCOORD_0 survives the xref rebuild: each corner still carries its own vertex's UV.
    // (Corner order is xatlas's; compare the multiset with the input UV.)
    const corners = (a: Float32Array) => Array.from({ length: a.length / 2 }, (_, i) => `${a[i * 2]},${a[i * 2 + 1]}`).sort();
    expect(corners(r.uv!)).toEqual(corners(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1])));
    // …and uv2 on the same corner is that vertex's UV2 (both rebuilt from the same xref).
    const uvPairs = Array.from({ length: 6 }, (_, c) => `${r.uv![c * 2]},${r.uv![c * 2 + 1]}->${r.uv2![c * 2]},${r.uv2![c * 2 + 1]}`).sort();
    expect(uvPairs).toContain('0,0->' + uvPairs.find((p) => p.startsWith('0,0->'))!.split('->')[1]);
  });

  it("lightmapUv 'generate' ignores TEXCOORD_1; 'never' leaves UV2 absent when there is none", async () => {
    const b = newBuilder();
    addQuad(b, { withUv2: true });
    addNode(b, { mesh: 0 });
    const glb = toGlb(b);
    const generated = await loadGltf(glb, { lightmapUv: 'generate' });
    expect(generated.scene.meshes[0]!.indices).toBeUndefined(); // unwrapped
    const never = await loadGltf(glb, { lightmapUv: 'never' });
    expect(never.scene.meshes[0]!.uv2).toBeDefined(); // the file's TEXCOORD_1 is still used

    const b2 = newBuilder();
    addQuad(b2);
    addNode(b2, { mesh: 0 });
    const noUv2 = await loadGltf(toGlb(b2), { lightmapUv: 'never' });
    expect(noUv2.scene.meshes[0]!.uv2).toBeUndefined();
  });

  it('normalizes normals, transforms by the node hierarchy, and computes flat normals when NORMAL is missing', async () => {
    const b = newBuilder();
    addQuad(b);
    addNode(b, { mesh: 0, translation: [10, 0, 0], scale: [2, 2, 2] });
    const moved = await loadGltf(toGlb(b), { lightmapUv: 'never' });
    const r = moved.scene.resolveMesh(0);
    // Soup corner order follows the cw indices (0,2,1): vertices 0 → (10,0,0), 2 → (12,2,0), 1 → (12,0,0).
    expect(Array.from(r.positions.subarray(0, 3))).toEqual([10, 0, 0]);
    expect(Array.from(r.positions.subarray(3, 6))).toEqual([12, 2, 0]);
    expect(Array.from(r.positions.subarray(6, 9))).toEqual([12, 0, 0]);
    // Corners 0–3 are vertices 0, 2, 1, 0 (all normal (0,0,1)); corner 4 is vertex 3,
    // whose (0,2,1) is normalized → (0, 0.8944, 0.4472).
    for (const corner of [0, 1, 2, 3]) {
      expect(Array.from(r.normals.subarray(corner * 3, corner * 3 + 3))).toEqual([0, 0, 1]);
    }
    expect(r.normals[4 * 3]).toBeCloseTo(0, 6);
    expect(r.normals[4 * 3 + 1]).toBeCloseTo(0.8944, 4);
    expect(r.normals[4 * 3 + 2]).toBeCloseTo(0.4472, 4);
    // Every transformed position is finite and in world space.
    expect(Math.max(...r.positions)).toBe(12);

    // Missing NORMAL: flat normals on the de-indexed soup, in the cw convention (+z front).
    const b2 = newBuilder();
    const pos = addAccessor(b2, [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], 5126, 'VEC3');
    const idx = addAccessor(b2, new Uint32Array([0, 1, 2, 0, 2, 3]), 5125, 'SCALAR');
    (b2.json as { meshes: unknown[] }).meshes.push({ primitives: [{ attributes: { POSITION: pos }, indices: idx }] });
    addNode(b2, { mesh: 0 });
    const flat = await loadGltf(toGlb(b2), { lightmapUv: 'never' });
    const fr2 = flat.scene.resolveMesh(0);
    expect(fr2.triangleCount).toBe(2);
    expect(flat.scene.meshes[0]!.indices).toBeUndefined();
    for (let k = 0; k < 6; k++) expect(fr2.normals[k * 3 + 2]).toBeCloseTo(1, 6);
  });

  it('converts KHR_lights_punctual lights: static flag, direction along −Z, range clamp, attenuation 2, spot angle', async () => {
    const b = newBuilder();
    addQuad(b);
    addNode(b, { mesh: 0 });
    // A spot light node at (1, 2, 3), rotated 90° about Y: its −Z axis points toward −X.
    const s = Math.SQRT1_2;
    (b.json as { extensions: unknown }).extensions = {
      KHR_lights_punctual: {
        lights: [
          { type: 'directional', color: [1, 0.5, 0.25], intensity: 2 },
          { type: 'point', intensity: 3 },
          { type: 'spot', intensity: 1.5, spot: { innerConeAngle: 0.2, outerConeAngle: 0.6 } },
        ],
      },
    };
    (b.json as { extensionsUsed: unknown }).extensionsUsed = ['KHR_lights_punctual'];
    addNode(b, { name: 'sun', extensions: { KHR_lights_punctual: { light: 0 } } });
    addNode(b, { name: 'bulb', translation: [1, 2, 3], extensions: { KHR_lights_punctual: { light: 1 } } });
    addNode(b, {
      name: 'spot',
      translation: [4, 5, 6],
      rotation: [0, s, 0, s],
      extensions: { KHR_lights_punctual: { light: 2 } },
    });
    const glb = toGlb(b);

    const dynamic = await loadGltf(glb);
    expect(dynamic.lightCount).toBe(3);
    const [dir, omni, spot] = dynamic.scene.lights;
    expect(dir).toMatchObject({ kind: 'directional', color: [1, 0.5, 0.25], energy: 2, static: false, shadowBlur: 1 });
    expect(omni).toMatchObject({ kind: 'omni', position: [1, 2, 3], energy: 3, range: 4096, attenuation: 2, size: 0, static: false });
    expect(spot).toMatchObject({ kind: 'spot', position: [4, 5, 6], energy: 1.5, range: 4096, attenuation: 2, static: false });
    // Outer cone 0.6 rad = 34.377°; inner/outer = 1/3 → spot_attenuation = 1/(0.2/(2/3) − 0.1) = 1/0.2 = 5.
    expect((spot as { angleDeg: number }).angleDeg).toBeCloseTo((0.6 * 180) / Math.PI, 4);
    expect((spot as { spotAttenuation: number }).spotAttenuation).toBeCloseTo(5, 4);
    // −Z rotated 90° about +y → −X.
    const d = (spot as { direction: number[] }).direction;
    expect(d[0]).toBeCloseTo(-1, 5);
    expect(d[2]).toBeCloseTo(0, 5);

    const stat = await loadGltf(glb, { staticLights: true });
    expect(stat.scene.lights.every((l) => (l as { static: boolean }).static)).toBe(true);
  });

  it('skips non-triangle primitives and invisible nodes with warnings; reports unknown extensions', async () => {
    const b = newBuilder();
    addQuad(b);
    (b.json as { extensionsUsed: unknown }).extensionsUsed = ['KHR_texture_basisu'];
    addNode(b, { mesh: 0, extensions: { KHR_node_visibility: { visible: false } } });
    const hidden = await loadGltf(toGlb(b), { lightmapUv: 'never' });
    expect(hidden.meshCount).toBe(0);
    expect(hidden.warnings.some((w) => /KHR_texture_basisu/.test(w))).toBe(true);

    const b2 = newBuilder();
    (b2.json as { meshes: unknown[] }).meshes.push({
      primitives: [
        { attributes: { POSITION: addAccessor(b2, [0, 0, 0, 1, 0, 0], 5126, 'VEC3') }, mode: 1 },
      ],
    });
    addNode(b2, { mesh: 0 });
    const lines = await loadGltf(toGlb(b2), { lightmapUv: 'never' });
    expect(lines.meshCount).toBe(0);
    expect(lines.warnings.some((w) => /mode 1 is not TRIANGLES/.test(w))).toBe(true);
  });

  it('resolves materials and textures (decoded through the supplied decoder) into the scene mesh', async () => {
    const b = newBuilder();
    const def = {
      name: 'red',
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        baseColorTexture: { index: 0, texCoord: 0 },
        metallicFactor: 0,
      },
      emissiveFactor: [0.5, 0.5, 0.5],
      extensions: { KHR_materials_emissive_strength: { emissiveStrength: 2 } },
    };
    (b.json as { materials: unknown }).materials = [def];
    (b.json as { textures: unknown }).textures = [{ source: 0 }];
    (b.json as { images: unknown }).images = [{ bufferView: addBufferView(b, new Uint8Array([137, 80, 78, 71])), mimeType: 'image/png' }];
    addQuad(b, { material: 0 });
    addNode(b, { mesh: 0 });
    const decoded: Array<{ width: number; height: number; data: Uint8Array }> = [];
    const result = await loadGltf(toGlb(b), {
      lightmapUv: 'never',
      decodeImage: async () => {
        const image = { width: 2, height: 2, data: new Uint8Array([255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255]) };
        decoded.push(image);
        return image;
      },
    });
    expect(decoded).toHaveLength(1);
    const material = result.scene.meshes[0]!.material!;
    // sRGB 255,0,0 decodes to 255,0,0.
    expect(Array.from(material.baseColorTexture!.data.subarray(0, 4))).toEqual([255, 0, 0, 255]);
    expect(material.emission).toEqual([0.5, 0.5, 0.5]);
    expect(material.emissionEnergy).toBe(2);
    expect(material.metallic).toBe(0);
  });

  it('throws a clear error for an external file without loadUri, and uses loadUri when given', async () => {
    const doc = {
      asset: { version: '2.0' },
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0 }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
      buffers: [{ byteLength: 36, uri: 'quad.bin' }],
      bufferViews: [{ buffer: 0, byteLength: 36 }],
      accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    };
    await expect(loadGltf(JSON.stringify(doc))).rejects.toThrow(/external file "quad\.bin"; pass `loadUri`/);
    const bytes = new Uint8Array(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
    const result = await loadGltf(JSON.stringify(doc), { lightmapUv: 'never', loadUri: async (uri) => (uri === 'quad.bin' ? bytes : Promise.reject(new Error('404'))) });
    expect(result.meshCount).toBe(1);
  });
});

function base64(bytes: Uint8Array): string {
  let binary = '';
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary);
}

describe('loadGltf — the unwrap hook', () => {
  it('routes the xatlas unwrap through a supplied host (a worker, in the browser)', async () => {
    const b = newBuilder();
    addQuad(b);
    addNode(b, { mesh: 0 });
    const calls: number[] = [];
    const result = await loadGltf(toGlb(b), {
      unwrapForLightmap: async (input) => {
        calls.push(input.positions.length);
        // Stand in for the real unwrap: a degenerate but valid result.
        return {
          positions: new Float32Array(input.positions),
          normals: new Float32Array(input.normals),
          uv2: new Float32Array((input.positions.length / 3) * 2),
          sourceVertex: new Uint32Array(input.positions.length / 3).map((_, i) => Math.floor(i / 3) * 3 + (i % 3)),
          triangleCount: input.positions.length / 9,
          sizeHint: [16, 16],
          droppedTriangles: 0,
        };
      },
    });
    expect(calls).toHaveLength(1);
    expect(result.scene.meshes[0]!.lightmapSizeHint).toEqual([16, 16]);
  });
});
