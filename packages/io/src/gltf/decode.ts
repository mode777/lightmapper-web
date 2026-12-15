/**
 * glTF 2.0 binary plumbing: the GLB container, buffer resolution and
 * accessor decoding (glTF 2.0 Specification §4.4, §3.6, §3.7.2, §3.7.3.2).
 *
 * Not a port. Godot's equivalents are `GLTFDocument::_parse_buffers` /
 * `_parse_buffer_views` / `GLTFAccessor::decode` (modules/gltf) — consulted
 * for the conventions that reach the bake (which attributes become UV and
 * UV2, the index order), re-implemented for this repo's typed arrays.
 */

/** The glTF JSON, typed only as far as this loader reads it. Unknown members are ignored. */
export interface GltfDocument {
  asset: { version: string; generator?: string; copyright?: string; [extra: string]: unknown };
  scene?: number;
  scenes: Array<{ name?: string; nodes: number[]; [extra: string]: unknown }>;
  nodes: GltfNode[];
  meshes: GltfMesh[];
  materials?: GltfMaterial[];
  textures?: Array<{ source?: number; sampler?: number; name?: string; extensions?: Record<string, unknown> }>;
  images?: Array<{ bufferView?: number; uri?: string; mimeType?: string; name?: string }>;
  samplers?: Array<{ wrapS?: number; wrapT?: number; magFilter?: number; minFilter?: number }>;
  buffers: Array<{ byteLength: number; uri?: string }>;
  bufferViews: GltfBufferView[];
  accessors: GltfAccessor[];
  skins?: GltfSkin[];
  extensionsUsed?: string[];
  extensions?: { KHR_lights_punctual?: { lights: GltfLight[] }; [name: string]: unknown };
  [extra: string]: unknown;
}

export interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  /** In bytes; only meaningful for vertex attributes. */
  byteStride?: number;
  target?: number;
}

export interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: string;
  normalized?: boolean;
  sparse?: {
    count: number;
    indices: { bufferView: number; byteOffset?: number; componentType: number };
    values: { bufferView: number; byteOffset?: number };
  };
  name?: string;
}

export interface GltfTextureInfo {
  index: number;
  /** The TEXCOORD set the texture is looked up through. */
  texCoord?: number;
  extensions?: Record<string, unknown>;
}

export interface GltfMaterial {
  name?: string;
  pbrMetallicRoughness?: {
    baseColorFactor?: number[];
    baseColorTexture?: GltfTextureInfo;
    metallicFactor?: number;
    roughnessFactor?: number;
    metallicRoughnessTexture?: GltfTextureInfo;
  };
  normalTexture?: GltfTextureInfo & { scale?: number };
  occlusionTexture?: GltfTextureInfo & { strength?: number };
  emissiveTexture?: GltfTextureInfo;
  emissiveFactor?: number[];
  alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff?: number;
  doubleSided?: boolean;
  extensions?: Record<string, unknown>;
  [extra: string]: unknown;
}

/** A glTF mesh: named groups of primitives, as in the file. */
export interface GltfMesh {
  name?: string;
  primitives: GltfPrimitive[];
  [extra: string]: unknown;
}

export interface GltfPrimitive {
  attributes: Record<string, number>;
  indices?: number;
  material?: number;
  /** 4 = TRIANGLES, the only mode the lightmapper bakes. */
  mode?: number;
  targets?: unknown[];
  extensions?: Record<string, unknown>;
  [extra: string]: unknown;
}

export interface GltfSkin {
  name?: string;
  joints: number[];
  inverseBindMatrices?: number;
  skeleton?: number;
}

export interface GltfLight {
  type: 'directional' | 'point' | 'spot';
  color?: number[];
  intensity?: number;
  range?: number;
  spot?: { innerConeAngle?: number; outerConeAngle?: number };
  name?: string;
}

export interface GltfNode {
  name?: string;
  mesh?: number;
  skin?: number;
  camera?: number;
  children?: number[];
  /** Column-major 4×4, as in the file. */
  matrix?: number[];
  translation?: number[];
  /** Unit quaternion (x, y, z, w). */
  rotation?: number[];
  scale?: number[];
  extensions?: Record<string, unknown>;
  [extra: string]: unknown;
}

export type GltfComponentType = 5120 | 5121 | 5122 | 5123 | 5125 | 5126;

const COMPONENT_BYTES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COMPONENTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

export class GltfError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfError';
  }
}

/* -------------------------------------------------------------------- */
/* Container                                                             */
/* -------------------------------------------------------------------- */

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a; // 'JSON'
const CHUNK_BIN = 0x004e4942; // 'BIN\0'

/**
 * Split a GLB into its JSON and (optional) binary chunk (§4.4.1). Every
 * length is checked, so a truncated or non-GLB file fails here with a
 * reason instead of somewhere in an accessor.
 */
export function parseGlb(bytes: Uint8Array): { json: GltfDocument; binaryChunk: Uint8Array | null } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 20) {
    throw new GltfError(`GLB: the file is ${bytes.byteLength} bytes; a GLB header is 12`);
  }
  const magic = view.getUint32(0, true);
  if (magic !== GLB_MAGIC) {
    throw new GltfError('GLB: the magic is not "glTF" — not a binary glTF file');
  }
  const version = view.getUint32(4, true);
  if (version !== 2) {
    throw new GltfError(`GLB: version ${version} is not 2`);
  }
  const length = view.getUint32(8, true);
  if (length !== bytes.byteLength) {
    throw new GltfError(`GLB: the header says ${length} bytes, the file has ${bytes.byteLength}`);
  }
  let offset = 12;
  let json: GltfDocument | null = null;
  let binaryChunk: Uint8Array | null = null;
  while (offset < length) {
    if (offset + 8 > length) {
      throw new GltfError(`GLB: a chunk header at byte ${offset} runs past the end`);
    }
    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const start = offset + 8;
    if (start + chunkLength > length) {
      throw new GltfError(`GLB: a chunk at byte ${offset} runs past the end`);
    }
    const chunk = bytes.subarray(start, start + chunkLength);
    if (chunkType === CHUNK_JSON) {
      if (json !== null) throw new GltfError('GLB: two JSON chunks');
      const text = new TextDecoder().decode(chunk);
      try {
        json = JSON.parse(text) as GltfDocument;
      } catch (error) {
        throw new GltfError(`GLB: the JSON chunk does not parse (${error instanceof Error ? error.message : String(error)})`);
      }
    } else if (chunkType === CHUNK_BIN) {
      if (binaryChunk !== null) throw new GltfError('GLB: two BIN chunks');
      binaryChunk = chunk;
    } // unknown chunk types are ignored (§4.4.2.4)
    offset = start + chunkLength;
  }
  if (json === null) {
    throw new GltfError('GLB: no JSON chunk');
  }
  return { json, binaryChunk };
}

/** Parse the JSON of a `.gltf` file. */
export function parseGltfJson(text: string): GltfDocument {
  let json: GltfDocument;
  try {
    json = JSON.parse(text) as GltfDocument;
  } catch (error) {
    throw new GltfError(`glTF: the JSON does not parse (${error instanceof Error ? error.message : String(error)})`);
  }
  validateDocument(json);
  return json;
}

/** The structural checks every later step relies on. */
export function validateDocument(json: GltfDocument): void {
  if (typeof json !== 'object' || json === null) {
    throw new GltfError('glTF: the document is not an object');
  }
  if (json.asset?.version !== '2.0') {
    throw new GltfError(`glTF: asset.version ${JSON.stringify(json.asset?.version)} is not "2.0"`);
  }
  for (const key of ['scenes', 'nodes', 'meshes', 'bufferViews', 'accessors', 'buffers'] as const) {
    if (!Array.isArray(json[key])) {
      throw new GltfError(`glTF: "${key}" is missing or not an array`);
    }
  }
}

/** Decode a `data:` URI's bytes (base64 or percent-encoded), `null` for anything else. */
export function decodeDataUri(uri: string): Uint8Array | null {
  const match = /^data:([^,]*),(.*)$/s.exec(uri);
  if (match === null) return null;
  if (/;base64$/i.test(match[1]!)) {
    const binary = atob(match[2]!);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }
  return new TextEncoder().encode(decodeURIComponent(match[2]!));
}

/**
 * The file's buffers, in order (§4.4.3 / §4.3.1): the GLB's BIN chunk for
 * buffer 0 when it has no URI, a `data:` URI, or — through `loadUri` — an
 * external file.
 */
export async function resolveBuffers(
  json: GltfDocument,
  binaryChunk: Uint8Array | null,
  loadUri: (uri: string) => Promise<Uint8Array>,
): Promise<Uint8Array[]> {
  const buffers: Uint8Array[] = [];
  for (const [i, buffer] of json.buffers.entries()) {
    let bytes: Uint8Array;
    if (buffer.uri === undefined) {
      if (i !== 0 || binaryChunk === null) {
        throw new GltfError(`glTF: buffer ${i} has no URI and there is no GLB binary chunk for it`);
      }
      bytes = binaryChunk;
    } else {
      const embedded = decodeDataUri(buffer.uri);
      bytes = embedded ?? (await loadUri(buffer.uri));
    }
    if (bytes.byteLength < buffer.byteLength) {
      throw new GltfError(`glTF: buffer ${i} declares ${buffer.byteLength} bytes, got ${bytes.byteLength}`);
    }
    buffers.push(bytes);
  }
  return buffers;
}

/* -------------------------------------------------------------------- */
/* Accessors                                                             */
/* -------------------------------------------------------------------- */

/** A decoded accessor: `count` elements of `components` numbers each. */
export interface AccessorData {
  count: number;
  components: number;
  /** Floats (integers converted, normalized accessors scaled); `Uint32Array` for JOINTS_n. */
  data: Float32Array | Uint32Array;
}

/** The components per element of an accessor `type` (§3.7.2.1). */
export function accessorComponents(type: string): number {
  const components = TYPE_COMPONENTS[type];
  if (components === undefined) {
    throw new GltfError(`glTF: unknown accessor type ${JSON.stringify(type)}`);
  }
  return components;
}

function readComponent(view: DataView, byteOffset: number, componentType: number): number {
  switch (componentType) {
    case 5120:
      return view.getInt8(byteOffset);
    case 5121:
      return view.getUint8(byteOffset);
    case 5122:
      return view.getInt16(byteOffset, true);
    case 5123:
      return view.getUint16(byteOffset, true);
    case 5125:
      return view.getUint32(byteOffset, true);
    case 5126:
      return view.getFloat32(byteOffset, true);
    default:
      throw new GltfError(`glTF: unknown accessor componentType ${componentType}`);
  }
}

/** §3.7.3.2 "normalized": an integer's value as a float in the type's full range. */
function normalized(component: number, componentType: number): number {
  switch (componentType) {
    case 5120:
      return Math.max(-1, component / 127);
    case 5121:
      return component / 255;
    case 5122:
      return Math.max(-1, component / 32767);
    case 5123:
      return component / 65535;
    case 5125:
      return component / 4294967295;
    default:
      return component;
  }
}

/** A `DataView` over one buffer view, with its absolute byte offset. */
function bufferViewRange(json: GltfDocument, buffers: Uint8Array[], index: number, what: string): { view: DataView; start: number; length: number } {
  const bufferView = json.bufferViews[index];
  if (bufferView === undefined) {
    throw new GltfError(`glTF: ${what} names bufferView ${index}, which does not exist`);
  }
  const bytes = buffers[bufferView.buffer];
  if (bytes === undefined) {
    throw new GltfError(`glTF: ${what} names buffer ${bufferView.buffer}, which does not exist`);
  }
  const start = bufferView.byteOffset ?? 0;
  if (start + bufferView.byteLength > bytes.byteLength) {
    throw new GltfError(
      `glTF: bufferView ${index} spans bytes ${start}…${start + bufferView.byteLength} of a ${bytes.byteLength}-byte buffer`,
    );
  }
  return {
    view: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength),
    start,
    length: bufferView.byteLength,
  };
}

/**
 * Read an accessor into a flat array of `count × components` numbers
 * (§3.7): interleaved buffer views (`byteStride`) and sparse accessors
 * included. Integers come back as floats — scaled for a `normalized`
 * accessor — except with `integers`, which is for JOINTS_n.
 */
export function readAccessor(json: GltfDocument, buffers: Uint8Array[], index: number, options: { integers?: boolean } = {}): AccessorData {
  const accessor = json.accessors[index];
  if (accessor === undefined) {
    throw new GltfError(`glTF: accessor ${index} does not exist`);
  }
  if (COMPONENT_BYTES[accessor.componentType] === undefined) {
    throw new GltfError(`glTF: accessor ${index} has unknown componentType ${accessor.componentType}`);
  }
  const components = accessorComponents(accessor.type);
  const count = accessor.count;
  const integers = options.integers === true;
  const data = integers ? new Uint32Array(count * components) : new Float32Array(count * components);
  const size = COMPONENT_BYTES[accessor.componentType]!;
  const convert = (component: number): number =>
    integers ? component : accessor.normalized === true ? normalized(component, accessor.componentType) : component;

  try {
    if (accessor.bufferView !== undefined) {
      const { view, start } = bufferViewRange(json, buffers, accessor.bufferView, `accessor ${index}`);
      const elementSize = components * size;
      const stride = json.bufferViews[accessor.bufferView!]?.byteStride ?? elementSize;
      const base = start + (accessor.byteOffset ?? 0);
      for (let e = 0; e < count; e++) {
        for (let c = 0; c < components; c++) {
          data[e * components + c] = convert(readComponent(view, base + e * stride + c * size, accessor.componentType));
        }
      }
    }
    const sparse = accessor.sparse;
    if (sparse !== undefined) {
      const { view: indexView, start: indexStart } = bufferViewRange(json, buffers, sparse.indices.bufferView, `accessor ${index} sparse indices`);
      const { view: valueView, start: valueStart } = bufferViewRange(json, buffers, sparse.values.bufferView, `accessor ${index} sparse values`);
      const indexBase = indexStart + (sparse.indices.byteOffset ?? 0);
      const valueBase = valueStart + (sparse.values.byteOffset ?? 0);
      for (let i = 0; i < sparse.count; i++) {
        const element = readComponent(indexView, indexBase + i * COMPONENT_BYTES[sparse.indices.componentType]!, sparse.indices.componentType);
        if (element >= count) {
          throw new GltfError(`glTF: accessor ${index} sparse index ${element} is out of range (count ${count})`);
        }
        for (let c = 0; c < components; c++) {
          data[element * components + c] = convert(readComponent(valueView, valueBase + i * components * size + c * size, accessor.componentType));
        }
      }
    }
  } catch (error) {
    if (error instanceof GltfError) throw error;
    throw new GltfError(`glTF: accessor ${index} reads past its buffer (${error instanceof Error ? error.message : String(error)})`);
  }
  return { count, components, data };
}
