/**
 * Main-thread handle for the unwrap worker (browser only).
 *
 * Usage:
 *   const worker = new UnwrapWorker();
 *   const result = await worker.unwrapMesh({ ... });
 *   const soup = await worker.unwrapForLightmap({ ... });   // the importer's path
 *   worker.dispose();   // or reuse across meshes/bakes
 */

import type { LightmapUnwrapped, LightmapUnwrapInput, UnwrapInput, UnwrapResult } from './index.js';
import type { LightmapUnwrapRequestMessage, UnwrapRequestMessage, UnwrapResponseMessage } from './worker.js';

type Pending = { resolve: (result: UnwrapResult | LightmapUnwrapped) => void; reject: (error: Error) => void };

export class UnwrapWorker {
  private worker: Worker;
  private nextId = 1;
  private readonly pending = new Map<number, Pending>();

  constructor() {
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker.addEventListener('message', (event: MessageEvent<UnwrapResponseMessage>) => {
      const data = event.data;
      const entry = data && this.pending.get(data.id);
      if (entry === undefined) {
        return;
      }
      this.pending.delete(data.id);
      if (data.type === 'result' || data.type === 'lightmap') {
        entry.resolve(data.result);
      } else {
        entry.reject(new Error(data.message));
      }
    });
    // A failed script load (a bundler that did not emit the worker, a wasm
    // asset that did not arrive) never produces a message — without this
    // every pending unwrap would hang forever.
    this.worker.addEventListener('error', (event) => {
      this.failAll(new Error(`unwrap worker: ${event.message || 'failed to load'}`));
    });
    this.worker.addEventListener('messageerror', () => {
      // Fail every pending request; the worker is in an unknown state.
      this.failAll(new Error('unwrap worker: message error'));
    });
  }

  /** Unwrap one mesh in the worker (input arrays are transferred in). */
  unwrapMesh(input: UnwrapInput): Promise<UnwrapResult> {
    return this.post({ type: 'unwrap', id: this.nextId++, input }, input.indices ? [input.indices.buffer as ArrayBuffer] : []) as Promise<UnwrapResult>;
  }

  /** Unwrap one mesh the way Godot's importer does (`unwrapForLightmap`), off the main thread. */
  unwrapForLightmap(input: LightmapUnwrapInput): Promise<LightmapUnwrapped> {
    return this.post({ type: 'unwrap-lightmap', id: this.nextId++, input }, []) as Promise<LightmapUnwrapped>;
  }

  private post(request: UnwrapRequestMessage | LightmapUnwrapRequestMessage, transfer: ArrayBuffer[]): Promise<UnwrapResult | LightmapUnwrapped> {
    return new Promise<UnwrapResult | LightmapUnwrapped>((resolve, reject) => {
      this.pending.set(request.id, { resolve, reject });
      this.worker.postMessage(request, transfer);
    });
  }

  dispose(): void {
    this.failAll(new Error('unwrap worker: disposed'));
    this.worker.terminate();
  }

  private failAll(error: Error): void {
    for (const [, entry] of this.pending) {
      entry.reject(error);
    }
    this.pending.clear();
  }
}
