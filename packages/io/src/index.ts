/**
 * `@lightmapper/io` — glTF 2.0 input for the WebGPU port of Godot's
 * lightmapper: a GLB or `.gltf` document becomes a `BakeScene` with
 * Godot's import conventions (clockwise-front winding, `TEXCOORD_1` or an
 * xatlas unwrap for lightmap UVs, `KHR_lights_punctual` lights, glTF
 * materials as `GltfLikeMaterial`s).
 *
 * The root entry point is the loader API (ADR-0025); the low-level
 * document decoder, material converter and transform helpers are internal.
 */

export { GltfError } from './gltf/decode.js';
export { parseRadianceHdr, type RadianceHdrImage } from './hdr.js';
export {
  browserImageDecoder,
  type DecodedImage,
  type ImageDecoder,
} from './gltf/materials.js';
export { loadGltf, type GltfImport, type GltfImportOptions } from './gltf/load.js';
