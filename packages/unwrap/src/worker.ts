/**
 * Worker entry for @lightmapper/unwrap — runs the xatlas wasm off the
 * main thread (ARCHITECTURE §5: unwrap runs in a Web Worker with
 * transferable typed arrays).
 *
 * Message protocol:
 *   -> { type: 'unwrap', id, input: UnwrapInput }
 *   <- { type: 'result', id, result }              (transferable buffers)
 *   -> { type: 'unwrap-lightmap', id, input: LightmapUnwrapInput }
 *   <- { type: 'lightmap', id, result }            (transferable buffers)
 *   <- { type: 'error', id, message }
 */

import { unwrapForLightmap, unwrapMesh, type LightmapUnwrapInput, type UnwrapInput } from './index.js';

export interface UnwrapRequestMessage {
  type: 'unwrap';
  id: number;
  input: UnwrapInput;
}

export interface LightmapUnwrapRequestMessage {
  type: 'unwrap-lightmap';
  id: number;
  input: LightmapUnwrapInput;
}

export type UnwrapResponseMessage =
  | {
      type: 'result';
      id: number;
      result: {
        uv: Float32Array;
        vertexMap: Uint32Array;
        indices: Uint32Array;
        vertexCount: number;
        indexCount: number;
        sizeHint: [number, number];
      };
    }
  | {
      type: 'lightmap';
      id: number;
      result: {
        positions: Float32Array;
        normals: Float32Array;
        uv2: Float32Array;
        sourceVertex: Uint32Array;
        triangleCount: number;
        sizeHint: [number, number];
        droppedTriangles: number;
      };
    }
  | { type: 'error'; id: number; message: string };

export async function handleRequest(input: UnwrapInput) {
  return unwrapMesh(input);
}

self.addEventListener('message', async (event: MessageEvent<UnwrapRequestMessage | LightmapUnwrapRequestMessage>) => {
  const data = event.data;
  if (data?.type !== 'unwrap' && data?.type !== 'unwrap-lightmap') {
    return;
  }
  try {
    let response: UnwrapResponseMessage;
    let transfer: ArrayBuffer[] = [];
    if (data.type === 'unwrap') {
      const result = await handleRequest(data.input);
      response = {
        type: 'result',
        id: data.id,
        result: {
          uv: result.uv,
          vertexMap: result.vertexMap,
          indices: result.indices,
          vertexCount: result.vertexCount,
          indexCount: result.indexCount,
          sizeHint: result.sizeHint,
        },
      };
      if (response.type === 'result') {
        transfer = [response.result.uv.buffer as ArrayBuffer, response.result.vertexMap.buffer as ArrayBuffer, response.result.indices.buffer as ArrayBuffer];
      }
    } else {
      const result = await unwrapForLightmap(data.input);
      response = {
        type: 'lightmap',
        id: data.id,
        result: {
          positions: result.positions,
          normals: result.normals,
          uv2: result.uv2,
          sourceVertex: result.sourceVertex,
          triangleCount: result.triangleCount,
          sizeHint: result.sizeHint,
          droppedTriangles: result.droppedTriangles,
        },
      };
      if (response.type === 'lightmap') {
        transfer = [
          response.result.positions.buffer as ArrayBuffer,
          response.result.normals.buffer as ArrayBuffer,
          response.result.uv2.buffer as ArrayBuffer,
          response.result.sourceVertex.buffer as ArrayBuffer,
        ];
      }
    }
    (self as unknown as Worker).postMessage(response, transfer);
  } catch (error) {
    const response: UnwrapResponseMessage = {
      type: 'error',
      id: data.id,
      message: error instanceof Error ? error.message : String(error),
    };
    (self as unknown as Worker).postMessage(response);
  }
});
