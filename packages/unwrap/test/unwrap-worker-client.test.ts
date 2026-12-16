import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { UnwrapWorker } from '../src/index.js';
import type { LightmapUnwrapRequestMessage, UnwrapRequestMessage } from '../src/worker.js';

/**
 * UnwrapWorker must never leave a request pending: a worker that fails to
 * load, throws at top level, or gets a message error produces no reply, so
 * those paths need explicit rejection (browser-only class; a fake Worker
 * stands in here — the accel worker's client is tested the same way).
 */

class FakeWorker extends EventTarget {
  terminated = false;
  posted: Array<{ message: unknown; transfer: unknown[] }> = [];
  postMessage(message: unknown, transfer: unknown[] = []): void {
    this.posted.push({ message, transfer });
  }
  terminate(): void {
    this.terminated = true;
  }
  /** Deliver a worker reply the way the real Worker would. */
  reply(data: unknown): void {
    this.dispatchEvent(new MessageEvent('message', { data }));
  }
}

const g = globalThis as unknown as { Worker: unknown };
let original: unknown;
let worker: FakeWorker;

beforeEach(() => {
  original = g.Worker;
  worker = new FakeWorker();
  g.Worker = class {
    constructor() {
      return worker;
    }
  };
});

afterEach(() => {
  g.Worker = original;
});

const soup = {
  positions: new Float32Array(9),
  normals: new Float32Array(9),
  uv2: new Float32Array(6),
  sourceVertex: new Uint32Array(3),
  triangleCount: 1,
  sizeHint: [8, 8] as [number, number],
  droppedTriangles: 0,
};

describe('UnwrapWorker — no path may hang', () => {
  it('posts the importer request and resolves with the soup', async () => {
    const host = new UnwrapWorker();
    const pending = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2 });
    const request = worker.posted[0]!.message as LightmapUnwrapRequestMessage;
    expect(request.type).toBe('unwrap-lightmap');
    expect(request.input.texelSize).toBe(0.2);
    worker.reply({ type: 'lightmap', id: 1, result: soup });
    await expect(pending).resolves.toEqual(soup);
  });

  it('posts the bare callback request, transferring the index buffer', async () => {
    const host = new UnwrapWorker();
    const indices = new Uint32Array([0, 1, 2]);
    const pending = host.unwrapMesh({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2, indices });
    const request = worker.posted[0]!.message as UnwrapRequestMessage;
    expect(request.type).toBe('unwrap');
    expect(worker.posted[0]!.transfer).toEqual([indices.buffer]);
    const result = { uv: new Float32Array(2), vertexMap: new Uint32Array(1), indices: new Uint32Array(3), vertexCount: 1, indexCount: 3, sizeHint: [1, 1] as [number, number] };
    worker.reply({ type: 'result', id: 1, result });
    await expect(pending).resolves.toEqual(result);
  });

  it('rejects on an error reply', async () => {
    const host = new UnwrapWorker();
    const pending = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0 });
    worker.reply({ type: 'error', id: 1, message: 'Texel size must be greater than 0.' });
    await expect(pending).rejects.toThrow('Texel size must be greater than 0.');
  });

  it('rejects on a script-load failure (no message at all) — a worker the bundler did not emit', async () => {
    const host = new UnwrapWorker();
    const pending = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2 });
    worker.dispatchEvent(new Event('error'));
    await expect(pending).rejects.toThrow(/unwrap worker: failed to load/);
  });

  it('rejects on a message error and on dispose, and ignores unknown ids', async () => {
    const host = new UnwrapWorker();
    const a = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2 });
    const b = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2 });
    worker.reply({ type: 'error', id: 99, message: 'stale' }); // ignored
    worker.dispatchEvent(new Event('messageerror'));
    await expect(a).rejects.toThrow(/message error/);
    await expect(b).rejects.toThrow(/message error/);
    const c = host.unwrapForLightmap({ positions: new Float32Array(9), normals: new Float32Array(9), texelSize: 0.2 });
    host.dispose();
    await expect(c).rejects.toThrow(/disposed/);
    expect(worker.terminated).toBe(true);
  });
});
