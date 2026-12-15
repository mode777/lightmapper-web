/**
 * `@lightmapper/io` — glTF 2.0 input for the WebGPU port of Godot's
 * lightmapper (M6): a GLB or `.gltf` document becomes a `BakeScene` with
 * Godot's import conventions (clockwise-front winding, `TEXCOORD_1` or an
 * xatlas unwrap for lightmap UVs, `KHR_lights_punctual` lights, glTF
 * materials as `GltfLikeMaterial`s).
 */

export {
  GltfError,
  accessorComponents,
  decodeDataUri,
  parseGlb,
  parseGltfJson,
  readAccessor,
  resolveBuffers,
  validateDocument,
  type AccessorData,
  type GltfAccessor,
  type GltfBufferView,
  type GltfDocument,
  type GltfLight,
  type GltfMaterial,
  type GltfMesh,
  type GltfNode,
  type GltfPrimitive,
  type GltfSkin,
  type GltfTextureInfo,
} from './gltf/decode.js';
export {
  browserImageDecoder,
  convertMaterial,
  decodeSrgbImage,
  TextureLookup,
  type ConvertedMaterial,
  type DecodedImage,
  type ImageDecoder,
} from './gltf/materials.js';
export { addLightToScene, placeLight, type ConvertedLight } from './gltf/lights.js';
export {
  IDENTITY,
  basisColumns,
  determinant3,
  multiply,
  quaternionToBasis,
  transformNormal,
  transformPoint,
  trs,
  type Mat4,
} from './gltf/math.js';
export { loadGltf, type GltfImport, type GltfImportOptions } from './gltf/load.js';
