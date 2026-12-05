import { describe, expect, it } from 'vitest';
import selfCheckSource from '../../../tools/selfcheck/m3-direct-light.js?raw';
import { BakeScene, blitMeshesIntoAtlas, f16ToF32 } from '../src/index.js';

/**
 * `tools/selfcheck/m3-direct-light.js` is the analytic self-check that
 * `tools/verify-demo-remote.py --stage m3` evaluates inside the demo page on
 * the software-WebGPU verification box — a three-minute round trip per
 * attempt. It cannot run in CI (it needs a GPU), but it CAN be executed
 * against a stub bake here, so a typo in the harness fails in seconds
 * instead of after a remote run. This pins that the harness runs end to
 * end and reports the structure the Python side reads.
 */

const SCENES = [
  'directionalFloor',
  'directionalShadow',
  'spot',
  'omniRange',
  'transparent',
  'lightMasks',
  'upFacingShadow',
  'downFacingNoShadow',
  'softShadow',
];

/** A bake that packs the real atlas layout but computes nothing (all lightmaps read as zero). */
function stubBake(): (scene: BakeScene, options: Record<string, unknown>) => Promise<unknown> {
  return async (scene: BakeScene, options: { quality?: string }) => {
    const meshes = scene.resolveMeshes();
    const layout = blitMeshesIntoAtlas(
      meshes.map((m) => ({ width: m.lightmapSizeHint![0], height: m.lightmapSizeHint![1] })),
      { maxTextureSize: 1024, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 },
    );
    if (!layout.ok) throw new Error('stub bake: atlas layout failed');
    const [W, H] = layout.atlasSize;
    const zeros = () => {
      const data = new Uint16Array(W * H * 4);
      for (let i = 3; i < data.length; i += 4) data[i] = 0x3c00; // alpha = 1 everywhere (f16)
      return { width: W, height: H, data };
    };
    return {
      ok: true,
      atlasSize: layout.atlasSize,
      atlasSlices: layout.atlasSlices,
      rayCount: options.quality === 'medium' ? 128 : 32,
      meshRects: layout.slots.map((slot, i) => ({
        slice: slot.slice,
        offset: [slot.offset[0] / W, slot.offset[1] / H],
        scale: [meshes[i].lightmapSizeHint![0] / W, meshes[i].lightmapSizeHint![1] / H],
      })),
      lightmap: Array.from({ length: layout.atlasSlices }, zeros),
      lightSource: Array.from({ length: layout.atlasSlices }, zeros),
      destroy: () => undefined,
    };
  };
}

/**
 * Evaluate the self-check exactly the way CDP's `Runtime.evaluate` does —
 * as a script whose completion value is the promise it returns — but in
 * this realm, so the Float32Arrays it builds pass BakeScene's instanceof
 * check (a separate realm, as `vm.runInNewContext` would give, fails it).
 */
function evaluateSelfCheck(): Promise<string> {
  const indirectEval = eval as (source: string) => Promise<string>;
  return indirectEval(selfCheckSource);
}

/** A fake device that only knows the `uncapturederror` event. */
function fakeEventDevice(): { device: unknown; fire: (message: string) => void; listeners: number } {
  let listener: ((event: { error: Error }) => void) | null = null;
  const listeners = { count: 0 };
  const device = {
    addEventListener: (type: string, fn: (event: { error: Error }) => void) => {
      if (type === 'uncapturederror') {
        listener = fn;
        listeners.count++;
      }
    },
    removeEventListener: (type: string) => {
      if (type === 'uncapturederror') {
        listener = null;
        listeners.count--;
      }
    },
  };
  return {
    device,
    listeners: listeners.count,
    fire: (message: string) => listener?.({ error: new Error(message) }),
  };
}

async function runSelfCheck(bake: ReturnType<typeof stubBake>, device: unknown = undefined): Promise<Record<string, unknown>> {
  const g = globalThis as unknown as { window?: unknown };
  const previous = g.window;
  const hook: Record<string, unknown> = { BakeScene, bakeDirectLight: bake, f16ToF32 };
  if (device !== undefined) {
    hook.getDevice = () => device;
  }
  g.window = { __lightmapperDebug: hook };
  try {
    return JSON.parse(await evaluateSelfCheck()) as Record<string, unknown>;
  } finally {
    if (previous === undefined) delete g.window;
    else g.window = previous;
  }
}

describe('tools/selfcheck/m3-direct-light.js — harness runs end to end (stub bake)', () => {
  it('is a single awaitable expression that resolves to a JSON report', async () => {
    const report = await runSelfCheck(stubBake());
    expect(Object.keys(report).sort()).toEqual(['fixture', 'gpuErrors', 'scenes']);
    // No autorun result in the page → the fixture part reports why it skipped.
    expect(report.fixture).toEqual({ skipped: expect.stringMatching(/no autorun result/) });
    // No device on the hook → nothing to listen with, and nothing heard.
    expect(report.gpuErrors).toEqual([]);
  });

  it('listens for uncaptured GPU errors while the micro-scenes bake and reports every one', async () => {
    const fake = fakeEventDevice();
    let fired = 0;
    const bake = stubBake();
    const firing: ReturnType<typeof stubBake> = async (scene, options) => {
      // One error per bake, raised outside any driver error scope.
      fake.fire(`out of memory #${++fired}\n    while allocating [Buffer "x"]`);
      return bake(scene, options);
    };
    const report = await runSelfCheck(firing, fake.device);
    expect(fired).toBe(Object.keys(report.scenes as object).length);
    expect(report.gpuErrors).toEqual(
      Array.from({ length: fired }, (_, i) => `out of memory #${i + 1}`), // first line only
    );
    // The listener is removed again (one add, one remove).
    expect(fake.listeners).toBe(0);
  });

  it('checks the nine micro-scenes and reports the fields the Python verdict reads', async () => {
    const report = await runSelfCheck(stubBake());
    const scenes = report.scenes as Record<string, Record<string, unknown>>;
    expect(Object.keys(scenes).sort()).toEqual([...SCENES].sort());

    for (const name of SCENES) {
      const scene = scenes[name]!;
      expect(scene.error, `${name}: harness error`).toBeUndefined();
      expect(scene.note, `${name}: note`).toEqual(expect.any(String));
      expect(scene.atlas, `${name}: atlas`).toEqual([expect.any(Number), expect.any(Number)]);
      expect(scene.rayCount, `${name}: rayCount`).toBeGreaterThan(0);

      const lightmap = scene.lightmap as Record<string, number>;
      // Every scene must reach its texels: the rect/uv→world walk finds them.
      expect(lightmap.checked, `${name}: texels checked`).toBeGreaterThan(100);
      expect(lightmap.skipped).toBeGreaterThan(0);
      // The stub bakes zeros. Every scene but one expects light somewhere, so
      // its texels must show up as mismatches; upFacingShadow expects exactly
      // zeros, which a zero bake satisfies.
      if (name === 'upFacingShadow') {
        expect(lightmap.mismatches, `${name}: zero bake IS the expectation`).toBe(0);
        expect(scene.ok).toBe(true);
      } else {
        expect(lightmap.mismatches, `${name}: mismatches against a zero bake`).toBeGreaterThan(0);
        expect(scene.ok).toBe(false);
      }
      expect(lightmap).toHaveProperty('maxRel');
      expect(lightmap).toHaveProperty('maxAbs');
    }

    // The light-mask scene compares both textures.
    const masks = scenes.lightMasks!;
    expect(masks.ok).toBe(false);
    expect((masks.lightSource as Record<string, number>).checked).toBeGreaterThan(100);
    expect((masks.lightSource as Record<string, number>).mismatches).toBeGreaterThan(0);

    // The soft-shadow scene carries its Monte-Carlo comparison.
    const penumbra = scenes.softShadow!.penumbra as Record<string, unknown>;
    expect(penumbra.tolerance).toBe(0.22);
    expect(penumbra.exact).toBeGreaterThan(0);
    expect(Array.isArray(penumbra.profile)).toBe(true);
    expect((penumbra.profile as unknown[]).length).toBeGreaterThan(60); // the transition band
    // Each profile entry: [y, x, world x, expected penumbra, got penumbra].
    for (const entry of penumbra.profile as number[][]) {
      expect(entry).toHaveLength(5);
      expect(entry[3]).toBeGreaterThanOrEqual(0);
      expect(entry[3]).toBeLessThanOrEqual(1);
    }
    expect(typeof penumbra.meanDev).toBe('number');
  });

  it('reports a scene whose bake throws instead of failing the whole run', async () => {
    const report = await runSelfCheck(async () => {
      throw new Error('device lost');
    });
    const scenes = report.scenes as Record<string, { error?: string; note: string }>;
    expect(Object.keys(scenes).sort()).toEqual([...SCENES].sort());
    for (const name of SCENES) {
      expect(scenes[name]!.error).toContain('device lost');
      expect(scenes[name]!.note.length).toBeGreaterThan(0);
    }
  });

  it('fails loudly when the page has no debug hook', async () => {
    const g = globalThis as unknown as { window?: unknown };
    const previous = g.window;
    g.window = {};
    try {
      expect(JSON.parse(await evaluateSelfCheck())).toEqual({ error: expect.stringContaining('no debug hook') });
    } finally {
      if (previous === undefined) delete g.window;
      else g.window = previous;
    }
  });
});
