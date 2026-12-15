/**
 * Write a `BakeScene` as a glTF binary (GLB) — the demo's "same scene
 * through @lightmapper/io" and the round-trip fixture of its tests.
 *
 * Not part of `@lightmapper/io`: a minimal exporter that emits what this
 * repo's bake inputs carry — triangle soups (positions, normals, the
 * material UV as TEXCOORD_0, the lightmap UV as TEXCOORD_1), PBR material
 * factors, emission (with `KHR_materials_emissive_strength`), per-mesh
 * `extras.lightmap_size_hint`, and `KHR_lights_punctual` lights — and
 * nothing else. Textures are not embedded (the fixture has none; a
 * material with one is exported without it, and the caller is warned).
 */

import type { BakeScene, ColorRgb, SceneLight } from '@lightmapper/core';

export interface GltfExportOptions {
  /** Emit the lightmap UV as TEXCOORD_1. Default true. */
  includeUv2?: boolean;
  /** Emit the scene's lights (`KHR_lights_punctual`). Default true. */
  includeLights?: boolean;
  /** Emit each mesh's `lightmapSizeHint` as `extras.lightmap_size_hint`. Default true. */
  includeLightmapSizeHints?: boolean;
  /** Receives what the format could not carry. */
  warnings?: string[];
}

const COMPONENT_FLOAT = 5126;
const COMPONENT_UINT = 5125;
const ARRAY_BUFFER = 34962;
const ELEMENT_ARRAY_BUFFER = 34963;

interface Writer {
  chunks: Uint8Array[];
  byteLength: number;
  bufferViews: Array<Record<string, unknown>>;
  accessors: Array<Record<string, unknown>>;
}

function align4(w: Writer): void {
  const pad = (4 - (w.byteLength % 4)) % 4;
  if (pad > 0) {
    w.chunks.push(new Uint8Array(pad));
    w.byteLength += pad;
  }
}

function addBufferView(w: Writer, bytes: Uint8Array, target: number): number {
  align4(w);
  w.chunks.push(bytes);
  w.bufferViews.push({ buffer: 0, byteOffset: w.byteLength, byteLength: bytes.length, target });
  w.byteLength += bytes.length;
  return w.bufferViews.length - 1;
}

function addAccessor(w: Writer, view: number, componentType: number, count: number, type: string, min?: number[], max?: number[]): number {
  w.accessors.push({ bufferView: view, componentType, count, type, ...(min ? { min, max } : {}) });
  return w.accessors.length - 1;
}

/** The quaternion (x, y, z, w) of a rotation matrix given by its three columns, each a vec3. */
function quaternionFromColumns(x: ColorRgb, y: ColorRgb, z: ColorRgb): [number, number, number, number] {
  const m00 = x[0], m10 = x[1], m20 = x[2];
  const m01 = y[0], m11 = y[1], m21 = y[2];
  const m02 = z[0], m12 = z[1], m22 = z[2];
  const trace = m00 + m11 + m22;
  let w: number, qx: number, qy: number, qz: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  return [qx, qy, qz, w];
}

/** An orthonormal basis whose −Z column is `direction` (the direction a light travels). */
function lightRotation(direction: ColorRgb): [number, number, number, number] {
  const length = Math.hypot(direction[0], direction[1], direction[2]) || 1;
  const f: ColorRgb = [direction[0] / length, direction[1] / length, direction[2] / length]; // the travel direction
  const z: ColorRgb = [-f[0], -f[1], -f[2]]; // local +Z
  const up: ColorRgb = Math.abs(z[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
  let x: ColorRgb = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]];
  const xl = Math.hypot(x[0], x[1], x[2]) || 1;
  x = [x[0] / xl, x[1] / xl, x[2] / xl];
  const y: ColorRgb = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return quaternionFromColumns(x, y, z);
}

/** The glTF node of one light: `KHR_lights_punctual` reference, placement, and the light itself. */
function lightDefinition(light: SceneLight): { node: Record<string, unknown>; definition: Record<string, unknown> } {
  const color = light.color ?? [1, 1, 1];
  const intensity = light.energy ?? 1;
  switch (light.kind) {
    case 'directional':
      return {
        node: { rotation: [...lightRotation(light.direction)] },
        definition: { type: 'directional', color: [...color], intensity },
      };
    case 'omni':
      return {
        node: { translation: [...light.position] },
        definition: { type: 'point', color: [...color], intensity, ...(Number.isFinite(light.range) ? { range: light.range } : {}) },
      };
    case 'spot': {
      const outer = ((light.angleDeg ?? 45) * Math.PI) / 180;
      // GLTFLight::from_node's inverse of the "line of best fit".
      const attenuation = light.spotAttenuation ?? 1;
      const ratio = attenuation !== 0 ? Math.max(0, 1 - 0.2 / (0.1 + 1 / attenuation)) : 1;
      const inner = Math.min(outer * ratio, outer * 0.999999);
      return {
        node: { translation: [...light.position], rotation: [...lightRotation(light.direction)] },
        definition: { type: 'spot', color: [...color], intensity, ...(Number.isFinite(light.range) ? { range: light.range } : {}), spot: { innerConeAngle: inner, outerConeAngle: outer } },
      };
    }
  }
}

/**
 * Serialize `scene` to GLB bytes.
 *
 * Meshes are emitted as indexed soups with the source's clockwise-front
 * triangles re-expressed counter-clockwise (`k+1` and `k+2` swapped), as
 * the format requires; the loader converts them back (ADR-0014).
 */
export function sceneToGlb(scene: BakeScene, options: GltfExportOptions = {}): Uint8Array<ArrayBuffer> {
  const warnings = options.warnings ?? [];
  const includeUv2 = options.includeUv2 !== false;
  const includeLights = options.includeLights !== false;
  const includeHints = options.includeLightmapSizeHints !== false;

  const w: Writer = { chunks: [], byteLength: 0, bufferViews: [], accessors: [] };
  const nodes: Array<Record<string, unknown>> = [];
  const meshes: Array<Record<string, unknown>> = [];
  const materials: Array<Record<string, unknown>> = [];

  const resolved = scene.resolveMeshes();
  const inputs = scene.meshes;
  for (const [i, mesh] of resolved.entries()) {
    const input = inputs[i]!;
    const vertexCount = mesh.positions.length / 3;
    // glTF requires counter-clockwise front faces: swap the last two corners of every triangle.
    const indices = new Uint32Array(vertexCount);
    for (let k = 0; k < vertexCount; k += 3) {
      indices[k] = k;
      indices[k + 1] = k + 2;
      indices[k + 2] = k + 1;
    }
    const positionsBytes = new Uint8Array(mesh.positions.buffer, mesh.positions.byteOffset, mesh.positions.byteLength);
    const normalBytes = new Uint8Array(mesh.normals.buffer, mesh.normals.byteOffset, mesh.normals.byteLength);
    const min: number[] = [Infinity, Infinity, Infinity];
    const max: number[] = [-Infinity, -Infinity, -Infinity];
    for (let v = 0; v < vertexCount; v++) {
      for (let c = 0; c < 3; c++) {
        const value = mesh.positions[v * 3 + c]!;
        if (value < min[c]!) min[c] = value;
        if (value > max[c]!) max[c] = value;
      }
    }
    const attributes: Record<string, number> = {
      POSITION: addAccessor(w, addBufferView(w, new Uint8Array(positionsBytes), ARRAY_BUFFER), COMPONENT_FLOAT, vertexCount, 'VEC3', min, max),
      NORMAL: addAccessor(w, addBufferView(w, new Uint8Array(normalBytes), ARRAY_BUFFER), COMPONENT_FLOAT, vertexCount, 'VEC3'),
    };
    if (mesh.uv !== undefined) {
      const uvBytes = new Uint8Array(mesh.uv.buffer, mesh.uv.byteOffset, mesh.uv.byteLength);
      attributes.TEXCOORD_0 = addAccessor(w, addBufferView(w, new Uint8Array(uvBytes), ARRAY_BUFFER), COMPONENT_FLOAT, vertexCount, 'VEC2');
    }
    if (includeUv2 && mesh.uv2 !== undefined) {
      const uv2Bytes = new Uint8Array(mesh.uv2.buffer, mesh.uv2.byteOffset, mesh.uv2.byteLength);
      attributes.TEXCOORD_1 = addAccessor(w, addBufferView(w, new Uint8Array(uv2Bytes), ARRAY_BUFFER), COMPONENT_FLOAT, vertexCount, 'VEC2');
    }
    const index = addAccessor(w, addBufferView(w, new Uint8Array(indices.buffer), ELEMENT_ARRAY_BUFFER), COMPONENT_UINT, indices.length, 'SCALAR');

    // Material (one per mesh; the fixture shares none).
    const material = input.material ?? {};
    const materialJson: Record<string, unknown> = {
      name: `material_${i}`,
      pbrMetallicRoughness: {
        baseColorFactor: [...(material.baseColor ?? [1, 1, 1]), material.opacity ?? 1],
        metallicFactor: material.metallic ?? 0,
        roughnessFactor: material.roughness ?? 1,
      },
    };
    if (material.baseColorTexture !== undefined) {
      warnings.push(`Mesh ${i}: the material's base color texture is not exported (the demo's exporter carries factors only).`);
    }
    if (material.alphaCutoff !== undefined) {
      materialJson.alphaMode = 'MASK';
      materialJson.alphaCutoff = material.alphaCutoff;
    } else if ((material.opacity ?? 1) < 1) {
      materialJson.alphaMode = 'BLEND';
    }
    if (material.emission !== undefined) {
      const energy = material.emissionEnergy ?? 1;
      const e: ColorRgb = [material.emission[0] * energy, material.emission[1] * energy, material.emission[2] * energy];
      const peak = Math.max(e[0], e[1], e[2]);
      if (peak > 0) {
        materialJson.emissiveFactor = [e[0] / peak, e[1] / peak, e[2] / peak];
        if (peak !== 1) {
          materialJson.extensions = { KHR_materials_emissive_strength: { emissiveStrength: peak } };
        }
      }
    }
    materials.push(materialJson);

    const meshJson: Record<string, unknown> = {
      name: `mesh_${i}`,
      primitives: [{ attributes, indices: index, material: materials.length - 1 }],
    };
    if (includeHints && input.lightmapSizeHint !== undefined) {
      meshJson.extras = { lightmap_size_hint: [input.lightmapSizeHint[0], input.lightmapSizeHint[1]] };
    }
    meshes.push(meshJson);
    nodes.push({ name: `node_${i}`, mesh: meshes.length - 1 });
  }

  const lights: Array<Record<string, unknown>> = [];
  if (includeLights) {
    for (const light of scene.lights) {
      const { node, definition } = lightDefinition(light);
      lights.push(definition);
      nodes.push({ ...node, extensions: { KHR_lights_punctual: { light: lights.length - 1 } } });
    }
  }

  const extensionsUsed = ['KHR_lights_punctual'];
  if (materials.some((m) => (m.extensions as { KHR_materials_emissive_strength?: unknown } | undefined)?.KHR_materials_emissive_strength !== undefined)) {
    extensionsUsed.push('KHR_materials_emissive_strength');
  }

  const json = {
    asset: { version: '2.0', generator: 'lightmapper-web demo exporter (M6)' },
    scene: 0,
    scenes: [{ name: 'bake scene', nodes: nodes.map((_, i) => i) }],
    nodes,
    meshes,
    materials,
    ...(lights.length > 0 ? { extensions: { KHR_lights_punctual: { lights } } } : {}),
    extensionsUsed,
    buffers: [{ byteLength: w.byteLength }],
    bufferViews: w.bufferViews,
    accessors: w.accessors,
  };

  const binary = new Uint8Array(w.byteLength + ((4 - (w.byteLength % 4)) % 4));
  let offset = 0;
  for (const chunk of w.chunks) {
    binary.set(chunk, offset);
    offset += chunk.length;
  }
  let jsonText = JSON.stringify(json);
  while (jsonText.length % 4 !== 0) jsonText += ' ';
  const jsonBytes = new TextEncoder().encode(jsonText);
  const total = 12 + 8 + jsonBytes.length + 8 + binary.length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true); // 'glTF'
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes.length, true);
  view.setUint32(16, 0x4e4f534a, true); // 'JSON'
  out.set(jsonBytes, 20);
  view.setUint32(20 + jsonBytes.length, binary.length, true);
  view.setUint32(24 + jsonBytes.length, 0x004e4942, true); // 'BIN\0'
  out.set(binary, 28 + jsonBytes.length);
  return out;
}

/** Copy a scene's lights onto another scene (the round-trip test's way back to the exact same light setup). */
export function copyLights(from: BakeScene, to: BakeScene): void {
  for (const light of from.lights) {
    switch (light.kind) {
      case 'directional':
        to.addDirectionalLight(light);
        break;
      case 'omni':
        to.addOmniLight(light);
        break;
      case 'spot':
        to.addSpotLight(light);
        break;
    }
  }
}
