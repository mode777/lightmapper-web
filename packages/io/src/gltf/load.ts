/**
 * glTF 2.0 → `BakeScene`: the front door of `@lightmapper/io` (M6).
 *
 * Provenance (conventions): Godot's glTF importer and scene importer —
 *   modules/gltf/gltf_document.cpp `_parse_meshes` (the ccw→cw index swap,
 *   TEXCOORD_0/1 → UV/UV2, `_decode_accessor_as_vec3`), `_parse_materials`;
 *   scene/3d/lightmap_gi.cpp `_bake` (world-space transform of positions and
 *   normals, `lightmap_size_hint`); editor/import/3d/resource_importer_scene.cpp
 *   (`lightmap_unwrap_cached` for meshes without UV2, default
 *   `lightmap_texel_size` 0.2) — all @
 *   67421f36e5069e62573c44beb8dd2f8f91e065b0. License: MIT (Godot Engine
 *   contributors; see NOTICE.md).
 *
 * Not a line-by-line port — a loader that maps a glTF node graph onto the
 * bake's `BakeScene` API:
 *
 *  - **Winding (ADR-0014).** glTF triangles are counter-clockwise from the
 *    front; every triangle's last two indices are swapped, exactly as
 *    `GLTFDocument::_parse_meshes` does ("Swap around indices, convert ccw
 *    to cw for front face").
 *  - **One mesh per primitive.** Godot imports a glTF mesh as one
 *    ImporterMesh with a surface per primitive and unwraps the surfaces
 *    together; here every triangle primitive becomes its own `MeshInput`
 *    and, when lightmap UVs are generated, its own unwrap atlas — so each
 *    gets a tightly sized lightmap hint instead of one shared atlas's size.
 *  - **UV2.** `TEXCOORD_1` is the lightmap UV when the primitive has it;
 *    otherwise `@lightmapper/unwrap`'s `unwrapForLightmap` generates it
 *    with the node's world scale (Godot's `lightmap_unwrap_cached`). The
 *    unwrap's atlas size becomes the mesh's `lightmapSizeHint` — Godot's
 *    `set_lightmap_size_hint(Size2(size_x, size_y))`.
 *  - **Lightmap size hints** for meshes that keep the file's `TEXCOORD_1`:
 *    Godot's is 0×0 → 64×64 (LightmapGI's fallback); this loader also
 *    honours `extras.lightmap_size_hint: [w, h]` on the mesh (a PORT
 *    addition — it is how an export of this repo's own scene keeps its
 *    per-mesh sizes through a round trip).
 *  - **Lights** (`KHR_lights_punctual`): converted as `GLTFLight::to_node`
 *    does — see `lights.ts`. Godot leaves them at Light3D's default bake
 *    mode (dynamic: probes and bounces only); `staticLights: true` makes
 *    them static, which is what a lightmap bake normally wants.
 *  - **Materials**: see `materials.ts`.
 *  - **What is skipped**, with a warning: non-triangle primitives, targets
 *    (morph), camera nodes. Skins are not applied — a skinned mesh bakes
 *    in its bind pose (Godot renders the rest pose too when importing,
 *    which is what the lightmapper sees).
 */

import { BakeScene, flatFaceNormal, type MeshInput } from '@lightmapper/core';
import { unwrapForLightmap, type LightmapUnwrapped, type LightmapUnwrapInput } from '@lightmapper/unwrap';
import {
  GltfError,
  accessorComponents,
  parseGlb,
  parseGltfJson,
  readAccessor,
  resolveBuffers,
  validateDocument,
  type GltfDocument,
  type GltfMaterial,
  type GltfNode,
  type GltfMesh,
  type GltfPrimitive,
} from './decode.js';
import { addLightToScene, placeLight } from './lights.js';
import { browserImageDecoder, convertMaterial, TextureLookup, type ConvertedMaterial, type ImageDecoder } from './materials.js';
import { IDENTITY, basisColumns, multiply, transformNormal, transformPoint, trs, type Mat4 } from './math.js';

const fr = Math.fround;

export interface GltfImportOptions {
  /**
   * World units per lightmap texel for generated UVs (Godot's scene import
   * `meshes/lightmap_texel_size`, default 0.2, clamped to ≥ 0.001).
   */
  texelSize?: number;
  /**
   * Lightmap UVs: 'auto' (default) keeps the file's `TEXCOORD_1` where a
   * primitive has one and generates the rest with xatlas; 'generate' always
   * generates (ignoring `TEXCOORD_1`); 'never' never generates — a primitive
   * without `TEXCOORD_1` is then added without UV2 and a bake would refuse it.
   */
  lightmapUv?: 'auto' | 'generate' | 'never';
  /**
   * Bake the imported lights as static (`BAKE_STATIC`), so they are part of
   * the lightmap. Default false: Godot's glTF importer leaves lights at
   * Light3D's default (dynamic — probes and bounces only).
   */
  staticLights?: boolean;
  /** Image decoder for PNG/JPEG/WebP textures. Default: the browser's `createImageBitmap`. */
  decodeImage?: ImageDecoder;
  /**
   * Load an external file the document references by URI (a `.bin` buffer,
   * a texture beside a `.gltf`). Default: only `data:` URIs are understood.
   */
  loadUri?: (uri: string) => Promise<Uint8Array>;
  /** Probe placement for the resulting scene (Godot `GenerateProbes`). Default 'disabled' — Godot's 8 endpoint probes. */
  generateProbes?: import('@lightmapper/core').GenerateProbesMode;
  /**
   * Host the xatlas unwrap somewhere else (a worker: `new UnwrapWorker()
   * .unwrapForLightmap`). Default: `unwrapForLightmap` in-process.
   */
  unwrapForLightmap?: (input: LightmapUnwrapInput) => Promise<LightmapUnwrapped>;
}

export interface GltfImport {
  scene: BakeScene;
  /** Triangle primitives added as meshes. */
  meshCount: number;
  /** Lights added (`KHR_lights_punctual`). */
  lightCount: number;
  /** Everything the loader could not honour as written. */
  warnings: string[];
  /** `extensionsUsed` of the document (so a caller can tell what was ignored). */
  extensionsUsed: string[];
}

/** Godot's scene import default `meshes/lightmap_texel_size`. */
const DEFAULT_TEXEL_SIZE = 0.2;

function defaultDecodeImage(): ImageDecoder {
  return browserImageDecoder();
}

function toBytes(data: ArrayBuffer | Uint8Array | string): { bytes?: Uint8Array; text?: string } {
  if (typeof data === 'string') return { text: data };
  if (data instanceof Uint8Array) return { bytes: data };
  return { bytes: new Uint8Array(data) };
}

/**
 * Load a GLB or `.gltf` document into a `BakeScene`.
 *
 * `data`: the GLB's bytes, a `.gltf` file's UTF-8 bytes, or the `.gltf`
 * JSON text. External resources need `loadUri`; embedded `data:` URIs and
 * GLB binary chunks need nothing.
 */
export async function loadGltf(data: ArrayBuffer | Uint8Array | string, options: GltfImportOptions = {}): Promise<GltfImport> {
  const { bytes, text } = toBytes(data);
  let json: GltfDocument;
  let binaryChunk: Uint8Array | null = null;
  if (text !== undefined) {
    json = parseGltfJson(text);
  } else if (bytes!.byteLength >= 4 && new DataView(bytes!.buffer, bytes!.byteOffset, 4).getUint32(0, true) === 0x46546c67) {
    ({ json, binaryChunk } = parseGlb(bytes!));
    validateDocument(json);
  } else {
    json = parseGltfJson(new TextDecoder().decode(bytes!));
  }

  const texelSize = Math.max(0.001, options.texelSize ?? DEFAULT_TEXEL_SIZE);
  if (!Number.isFinite(texelSize)) {
    throw new RangeError(`loadGltf: texelSize ${options.texelSize} is not a finite number`);
  }
  const lightmapUv = options.lightmapUv ?? 'auto';
  const warnings: string[] = [];
  const loadUri: (uri: string) => Promise<Uint8Array> =
    options.loadUri ??
    (async (uri: string): Promise<Uint8Array> => {
      throw new GltfError(`glTF: the document references the external file "${uri}"; pass \`loadUri\` to load it`);
    });

  const buffers = await resolveBuffers(json, binaryChunk, loadUri);
  const textures = new TextureLookup(json, buffers, options.decodeImage ?? defaultDecodeImage(), loadUri, warnings);

  // Materials, each with its textures resolved once.
  const materialDefs = json.materials ?? [];
  const materials: Array<{ converted: ConvertedMaterial; secondaryTexCoord: number }> = [];
  for (let i = 0; i < materialDefs.length; i++) {
    const def: GltfMaterial = materialDefs[i]!;
    const pbr = def.pbrMetallicRoughness;
    const [baseColor, metallicRoughness, emissive] = await Promise.all([
      textures.get(pbr?.baseColorTexture, 'srgb'),
      textures.get(pbr?.metallicRoughnessTexture, 'linear'),
      textures.get(def.emissiveTexture, 'srgb'),
    ]);
    const converted = convertMaterial(def, { baseColor, metallicRoughness, emissive });
    // Godot's rule: the material's textures share one UV set (the base
    // color's); a texture naming another one warns and is looked up in the
    // primary set here. Occlusion on another set is Godot's one exception —
    // it moves the mesh's secondary set.
    for (const [what, info] of [
      ['metallic-roughness', pbr?.metallicRoughnessTexture],
      ['normal', def.normalTexture],
      ['emissive', def.emissiveTexture],
      ['occlusion', def.occlusionTexture],
    ] as const) {
      const set = info?.texCoord;
      if (info !== undefined && set !== undefined && set !== converted.texCoord && what !== 'occlusion') {
        warnings.push(
          `Material "${def.name ?? i}" looks its ${what} texture up through TEXCOORD_${set}, its base color through TEXCOORD_${converted.texCoord}; this loader samples all textures through the base color's UV set.`,
        );
      }
    }
    const occlusionSet = def.occlusionTexture?.texCoord;
    const secondaryTexCoord = occlusionSet !== undefined && occlusionSet !== converted.texCoord ? occlusionSet : 1;
    materials.push({ converted, secondaryTexCoord });
  }
  const defaultConverted: ConvertedMaterial = { material: undefined, texCoord: 0, alphaMode: 'OPAQUE', doubleSided: false };

  const scene = new BakeScene();
  const visitCache = new Set<number>();
  let meshCount = 0;
  let lightCount = 0;

  const readVec = (index: number, components: number, what: string): Float32Array => {
    const accessor = readAccessor(json, buffers, index);
    if (accessor.components !== components) {
      throw new GltfError(`glTF: ${what} (accessor ${index}) has ${accessor.components} components per element, expected ${components} (${accessor.components}/${components})`);
    }
    if (!(accessor.data instanceof Float32Array)) {
      throw new GltfError(`glTF: ${what} (accessor ${index}) did not decode to floats`);
    }
    return accessor.data;
  };

  const readTexcoord = (attributes: Record<string, number>, set: number): Float32Array | undefined => {
    const index = attributes[`TEXCOORD_${set}`];
    if (index === undefined) return undefined;
    return readVec(index, 2, `TEXCOORD_${set}`);
  };

  const addPrimitive = async (mesh: GltfMesh, primitive: GltfPrimitive, world: Mat4, what: string): Promise<void> => {
    if (primitive.mode !== undefined && primitive.mode !== 4) {
      warnings.push(`${what}: primitive mode ${primitive.mode} is not TRIANGLES — skipped.`);
      return;
    }
    if (primitive.targets !== undefined) {
      warnings.push(`${what}: morph targets are ignored (the mesh is taken in its base shape).`);
    }
    const attributes = primitive.attributes ?? {};
    if (attributes.POSITION === undefined) {
      throw new GltfError(`glTF: ${what} has no POSITION attribute`);
    }
    const materialIndex = primitive.material;
    const { converted, secondaryTexCoord } =
      materialIndex !== undefined
        ? (materials[materialIndex] ?? (() => { throw new GltfError(`glTF: ${what} names material ${materialIndex}, which does not exist`); })())
        : { converted: defaultConverted, secondaryTexCoord: 1 };

    const positionAccessor = readAccessor(json, buffers, attributes.POSITION);
    if (positionAccessor.components !== 3 || !(positionAccessor.data instanceof Float32Array)) {
      throw new GltfError(`glTF: ${what} POSITION is not a float vec3 accessor`);
    }
    const localPositions = positionAccessor.data;
    const vertexCount = localPositions.length / 3;

    let localNormals: Float32Array;
    let flatNormals = false;
    if (attributes.NORMAL !== undefined) {
      localNormals = readVec(attributes.NORMAL, 3, `${what} NORMAL`);
      if (localNormals.length !== localPositions.length) {
        throw new GltfError(`glTF: ${what} NORMAL has ${localNormals.length / 3} vertices, POSITION ${vertexCount}`);
      }
    } else {
      // glTF §3.7.2.1: "When normals are not specified, client implementations MUST calculate flat normals" —
      // which needs the vertices un-shared, one per triangle corner.
      flatNormals = true;
      localNormals = new Float32Array(localPositions.length);
    }

    // Indices, ccw → cw (ADR-0014; GLTFDocument::_parse_meshes).
    let indices: Uint32Array;
    if (primitive.indices !== undefined) {
      const accessor = json.accessors[primitive.indices];
      if (accessor === undefined || accessorComponents(accessor.type) !== 1) {
        throw new GltfError(`glTF: ${what} indices (accessor ${primitive.indices}) is not a SCALAR accessor`);
      }
      if (accessor.componentType !== 5121 && accessor.componentType !== 5123 && accessor.componentType !== 5125) {
        throw new GltfError(`glTF: ${what} indices have componentType ${accessor.componentType}; expected an unsigned integer type`);
      }
      const raw = readAccessor(json, buffers, primitive.indices, { integers: true });
      indices = raw.data as Uint32Array;
      if (indices.length % 3 !== 0) {
        throw new GltfError(`glTF: ${what} index count ${indices.length} is not a multiple of 3`);
      }
      for (let k = 0; k < indices.length; k += 3) {
        const a = indices[k + 1]!;
        indices[k + 1] = indices[k + 2]!;
        indices[k + 2] = a;
      }
    } else {
      if (vertexCount % 3 !== 0) {
        throw new GltfError(`glTF: ${what} is non-indexed with ${vertexCount} vertices — not a multiple of 3`);
      }
      indices = new Uint32Array(vertexCount);
      for (let k = 0; k < vertexCount; k += 3) {
        indices[k] = k;
        indices[k + 1] = k + 2;
        indices[k + 2] = k + 1;
      }
    }
    for (let i = 0; i < indices.length; i++) {
      if (indices[i]! >= vertexCount) {
        throw new GltfError(`glTF: ${what} index ${indices[i]} is out of range (vertex count ${vertexCount})`);
      }
    }

    let uv = readTexcoord(attributes, converted.texCoord);
    let uv2 = readTexcoord(attributes, secondaryTexCoord);
    if (uv !== undefined && uv.length !== vertexCount * 2) {
      throw new GltfError(`glTF: ${what} TEXCOORD_${converted.texCoord} has ${uv.length / 2} vertices, POSITION ${vertexCount}`);
    }
    if (uv2 !== undefined && uv2.length !== vertexCount * 2) {
      throw new GltfError(`glTF: ${what} TEXCOORD_${secondaryTexCoord} has ${uv2.length / 2} vertices, POSITION ${vertexCount}`);
    }
    let positions = localPositions;
    let normals = localNormals;
    let cornerUv = uv;
    let cornerUv2 = uv2;
    let indicesOut: Uint32Array | undefined = indices;
    if (flatNormals) {
      // Expand to soup: one vertex per corner, its face's flat normal.
      const corners = indices.length;
      const expandedPositions = new Float32Array(corners * 3);
      const expandedNormals = new Float32Array(corners * 3);
      const expandedUv = uv !== undefined ? new Float32Array(corners * 2) : undefined;
      const expandedUv2 = uv2 !== undefined ? new Float32Array(corners * 2) : undefined;
      for (let t = 0; t < corners / 3; t++) {
        const i0 = indices[t * 3]!;
        const i1 = indices[t * 3 + 1]!;
        const i2 = indices[t * 3 + 2]!;
        // The cw-front flat normal of the (already swapped) triangle — the same expression the bake computes.
        const n = flatFaceNormal(
          positions[i0 * 3]!, positions[i0 * 3 + 1]!, positions[i0 * 3 + 2]!,
          positions[i1 * 3]!, positions[i1 * 3 + 1]!, positions[i1 * 3 + 2]!,
          positions[i2 * 3]!, positions[i2 * 3 + 1]!, positions[i2 * 3 + 2]!,
        );
        for (let k = 0; k < 3; k++) {
          const src = indices[t * 3 + k]!;
          const dst = t * 3 + k;
          expandedPositions.set(positions.subarray(src * 3, src * 3 + 3), dst * 3);
          expandedNormals[dst * 3] = n[0];
          expandedNormals[dst * 3 + 1] = n[1];
          expandedNormals[dst * 3 + 2] = n[2];
          if (expandedUv !== undefined) expandedUv.set(uv!.subarray(src * 2, src * 2 + 2), dst * 2);
          if (expandedUv2 !== undefined) expandedUv2.set(uv2!.subarray(src * 2, src * 2 + 2), dst * 2);
        }
      }
      positions = expandedPositions;
      normals = expandedNormals;
      cornerUv = expandedUv;
      cornerUv2 = expandedUv2;
      indicesOut = undefined;
    }
    let outPositions: Float32Array;
    let outNormals: Float32Array;
    // An exactly-identity world transform copies nothing: `xform` would add
    // +0 to every component, which only matters for signed zeros — and it
    // keeps an export/import round trip bit-exact.
    const identityWorld = world.every((value, i) => value === IDENTITY[i]!);
    let outUv: Float32Array | undefined = cornerUv;
    let outUv2: Float32Array | undefined = cornerUv2;
    let lightmapSizeHint: [number, number] | undefined;

    const wantUnwrap =
      lightmapUv === 'generate' || (lightmapUv === 'auto' && cornerUv2 === undefined);
    if (wantUnwrap) {
      // Godot's lightmap_unwrap_cached: local vertices, the node's scale for
      // the chart density, output rebuilt in the mesh's own space.
      const unwrapped = await (options.unwrapForLightmap ?? unwrapForLightmap)({
        positions,
        normals,
        indices: indicesOut,
        texelSize,
        basis: basisColumns(world),
      });
      const corners = unwrapped.triangleCount * 3;
      outPositions = new Float32Array(corners * 3);
      outNormals = new Float32Array(corners * 3);
      outUv = cornerUv !== undefined ? new Float32Array(corners * 2) : undefined;
      for (let c = 0; c < corners; c++) {
        const src = unwrapped.sourceVertex[c]!;
        if (cornerUv !== undefined) outUv!.set(cornerUv.subarray(src * 2, src * 2 + 2), c * 2);
      }
      // Transform to world space, as LightmapGI::_bake does.
      if (identityWorld) {
        outPositions = unwrapped.positions;
        outNormals = unwrapped.normals;
      } else {
        for (let c = 0; c < corners; c++) {
          const p = transformPoint(world, unwrapped.positions[c * 3]!, unwrapped.positions[c * 3 + 1]!, unwrapped.positions[c * 3 + 2]!);
          outPositions.set(p, c * 3);
          const n = transformNormal(world, unwrapped.normals[c * 3]!, unwrapped.normals[c * 3 + 1]!, unwrapped.normals[c * 3 + 2]!);
          outNormals.set(n, c * 3);
        }
      }
      outUv2 = unwrapped.uv2;
      indicesOut = undefined;
      lightmapSizeHint = unwrapped.sizeHint;
    } else {
      if (identityWorld) {
        outPositions = positions;
        outNormals = normals;
      } else {
        const corners = positions.length / 3;
        outPositions = new Float32Array(corners * 3);
        outNormals = new Float32Array(corners * 3);
        for (let c = 0; c < corners; c++) {
          const p = transformPoint(world, positions[c * 3]!, positions[c * 3 + 1]!, positions[c * 3 + 2]!);
          outPositions.set(p, c * 3);
          const n = transformNormal(world, normals[c * 3]!, normals[c * 3 + 1]!, normals[c * 3 + 2]!);
          outNormals.set(n, c * 3);
        }
      }
      outUv = cornerUv;
      outUv2 = cornerUv2;
      // `extras.lightmap_size_hint` (this loader's addition — see the header).
      const hint = (mesh as { extras?: { lightmap_size_hint?: unknown } }).extras?.lightmap_size_hint;
      if (
        Array.isArray(hint) &&
        hint.length === 2 &&
        Number.isInteger(hint[0]) &&
        Number.isInteger(hint[1]) &&
        (hint[0] as number) > 0 &&
        (hint[1] as number) > 0
      ) {
        lightmapSizeHint = [hint[0] as number, hint[1] as number];
      }
    }

    const input: MeshInput = {
      positions: outPositions,
      normals: outNormals,
      indices: indicesOut,
      uv2: outUv2,
      uv: outUv,
      material: converted.material,
      cullMode: converted.doubleSided ? 'none' : 'back',
    };
    if (lightmapSizeHint !== undefined) input.lightmapSizeHint = lightmapSizeHint;
    scene.addMesh(input);
    meshCount++;
  };

  const visit = async (nodeIndex: number, parentWorld: Mat4): Promise<void> => {
    if (visitCache.has(nodeIndex)) {
      throw new GltfError(`glTF: node ${nodeIndex} is reached twice (a cycle or a shared child)`);
    }
    const node = json.nodes[nodeIndex];
    if (node === undefined) {
      throw new GltfError(`glTF: node ${nodeIndex} does not exist`);
    }
    visitCache.add(nodeIndex);
    const local: Mat4 = node.matrix !== undefined ? node.matrix.slice(0, 16) : trs(node.translation, node.rotation, node.scale);
    if (local.length < 16 || local.some((v) => !Number.isFinite(v))) {
      throw new GltfError(`glTF: node ${nodeIndex} (${node.name ?? 'unnamed'}) has an invalid transform`);
    }
    const world = parentWorld === IDENTITY ? local : multiply(parentWorld, local);
    const visibility = node.extensions?.KHR_node_visibility as { visible?: boolean } | undefined;
    if (visibility?.visible === false) {
      return;
    }
    const name = node.name ?? `node ${nodeIndex}`;
    if (node.mesh !== undefined) {
      const mesh = json.meshes[node.mesh];
      if (mesh === undefined) {
        throw new GltfError(`glTF: node ${nodeIndex} (${name}) names mesh ${node.mesh}, which does not exist`);
      }
      if (node.skin !== undefined) {
        warnings.push(`Mesh node "${name}" is skinned; it bakes in its bind pose.`);
      }
      for (const [p, primitive] of mesh.primitives.entries()) {
        await addPrimitive(mesh, primitive, world, `mesh "${mesh.name ?? node.mesh}" primitive ${p}`);
      }
    }
    const lightIndex = (node.extensions?.KHR_lights_punctual as { light?: number } | undefined)?.light;
    if (lightIndex !== undefined) {
      const definition = json.extensions?.KHR_lights_punctual?.lights?.[lightIndex];
      if (definition === undefined) {
        throw new GltfError(`glTF: node ${nodeIndex} (${name}) references light ${lightIndex}, which does not exist`);
      }
      addLightToScene(scene, placeLight(node, definition, world), options.staticLights === true);
      lightCount++;
    }
    for (const child of node.children ?? []) {
      await visit(child, world);
    }
  };

  const roots: number[] =
    json.scene !== undefined && json.scenes[json.scene]?.nodes !== undefined
      ? json.scenes[json.scene]!.nodes
      : (() => {
          const child = new Set<number>();
          for (const node of json.nodes) for (const c of node.children ?? []) child.add(c);
          return json.nodes.map((_, i) => i).filter((i) => !child.has(i));
        })();
  for (const root of roots) {
    await visit(root, IDENTITY);
  }
  if (options.generateProbes !== undefined) {
    scene.generateProbes(options.generateProbes);
  }
  for (const extension of json.extensionsUsed ?? []) {
    if (!['KHR_lights_punctual', 'KHR_materials_emissive_strength', 'KHR_node_visibility'].includes(extension)) {
      warnings.push(`Extension "${extension}" is not interpreted by this loader.`);
    }
  }
  return { scene, meshCount, lightCount, warnings, extensionsUsed: [...(json.extensionsUsed ?? [])] };
}
