/**
 * Demo shell: WebGPU capability probe + the milestone stage runners.
 *
 * "Run M2 stage" bakes the fixture scene's G-buffer (raster split passes +
 * unocclude) and shows the position / normal / unocclude atlas slices.
 * "Run M3 stage" continues with the primary kernel and shows the direct
 * lightmap (docs/ROADMAP.md): per texel, every light with Halton texel
 * anti-aliasing, Vogel-disk soft shadows and transparency, dispatched in
 * region chunks with progress + cancel. Indirect light, denoising and seam
 * blending follow in M4/M5; the full Cornell bake lands in M6.
 */

import {
  BakeScene,
  QUALITY_RAY_COUNT,
  bakeDirectLight,
  bakeGBuffer,
  drawRgba8ToCanvas,
  f16ToF32,
  lightStats,
  lightToPreview,
  normalToPreview,
  positionToPreview,
  unoccludeToPreview,
  type BakeDirectLightOptions,
  type BakeDirectLightResult,
  type BakeGBufferResult,
  type BakeQuality,
} from '@lightmapper/core';
import { fixtureScene } from './fixture.js';

let webgpuDevice: GPUDevice | null = null;

/**
 * Debug hook for tools/verify-demo-remote.py (analytic self-checks on
 * software WebGPU). Harmless otherwise: the bake it exposes runs on the
 * probe's device.
 */
(window as unknown as { __lightmapperDebug: unknown }).__lightmapperDebug = {
  f16ToF32,
  BakeScene,
  /** The probe's device (null until the capability probe finished). */
  getDevice: () => webgpuDevice,
  bakeDirectLight: (scene: BakeScene, options: Omit<BakeDirectLightOptions, 'device'> = {}) =>
    bakeDirectLight(scene, { device: webgpuDevice ?? undefined, ...options }),
};

const ERROR_MESSAGES: Record<string, string> = {
  noWebGPU: 'WebGPU is not available in this browser.',
  noAdapter: 'No WebGPU adapter was returned.',
  deviceRequestFailed: 'GPUDevice creation failed.',
  noMeshes: 'The fixture scene has no meshes (bug).',
  meshMissingUv2: 'A fixture mesh is missing UV2 (bug).',
  lightmapTooSmall: 'A lightmap size computed to zero.',
  textureExceedsDeviceLimit: 'Atlas exceeds the device texture size limit.',
  textureExceedsMaxSize: 'Atlas exceeds the configured maximum size.',
  atlasTooSmall: 'Atlas packing failed (atlas too small).',
  deviceLost: 'The GPU device was lost during the bake.',
  aborted: 'Bake cancelled.',
};

function setText(id: string, html: string): void {
  const el = document.getElementById(id);
  if (el) el.innerHTML = html;
}

function fmtBytes(n: number): string {
  if (n % (1024 * 1024) === 0) return `${n / (1024 * 1024)} MiB`;
  if (n % 1024 === 0) return `${n / 1024} KiB`;
  return `${n} B`;
}

interface ProbeRow {
  name: string;
  value: string;
}

function limitsTable(rows: ProbeRow[]): string {
  return `<table>${rows.map((r) => `<tr><td>${r.name}</td><td>${r.value}</td></tr>`).join('')}</table>`;
}

/* ------------------------------------------------------------------ */
/* WebGPU capability probe                                             */
/* ------------------------------------------------------------------ */

async function runProbe(): Promise<void> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    setText(
      'probe',
      `<p><span class="status-err">WebGPU is not available in this browser.</span></p>
       <p class="hint">Try a recent Chrome/Edge (113+), or Safari 18+ / iOS 18+. On Linux you may need
       <code>chrome://flags/#enable-unsafe-webgpu</code>. Headless/CI recipes are documented in
       docs/ROADMAP.md §Verification.</p>`,
    );
    return;
  }

  let adapter: GPUAdapter | null = null;
  try {
    adapter = await navigator.gpu.requestAdapter();
  } catch {
    adapter = null;
  }
  if (!adapter) {
    setText(
      'probe',
      `<p><span class="status-warn">WebGPU exists but no adapter was returned</span> (possible on GPU-less machines or blocklisted drivers).</p>`,
    );
    return;
  }

  let device: GPUDevice | null = null;
  try {
    device = await adapter.requestDevice();
  } catch {
    device = null;
  }
  if (!device) {
    setText('probe', `<p><span class="status-err">Adapter found but device creation failed.</span></p>`);
    return;
  }
  webgpuDevice = device;
  for (const id of ['run-m2', 'run-m3']) {
    document.getElementById(id)?.removeAttribute('disabled');
  }
  setText('m2-status', 'Ready — click Run M2 stage.');
  setText('m3-status', 'Ready — click Run M3 stage.');

  const info = adapter.info;
  const limits = device.limits;
  const rows: ProbeRow[] = [
    { name: 'adapter', value: `${info.vendor || '?'} / ${info.architecture || '?'} ${info.device || ''}`.trim() },
    { name: 'maxTextureDimension2D', value: String(limits.maxTextureDimension2D) },
    { name: 'maxStorageBuffersPerShaderStage', value: String(limits.maxStorageBuffersPerShaderStage) },
    { name: 'maxStorageBufferBindingSize', value: fmtBytes(limits.maxStorageBufferBindingSize) },
    { name: 'maxColorAttachmentBytesPerSample', value: String(limits.maxColorAttachmentBytesPerSample) },
    { name: 'float32-filterable', value: adapter.features.has('float32-filterable') ? 'yes' : 'no (panorama → rgba16f, ADR-0006)' },
  ];

  setText(
    'probe',
    `<p><span class="status-ok">WebGPU is working.</span></p>${limitsTable(rows)}`,
  );

  // A real (tiny) render pass: clear the canvas to teal.
  const canvas = document.getElementById('clear-canvas') as HTMLCanvasElement;
  const context = canvas.getContext('webgpu');
  if (!context) return;
  context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: 'opaque' });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: context.getCurrentTexture().createView(),
        clearValue: { r: 0.16, g: 0.72, b: 0.6, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      },
    ],
  });
  pass.end();
  device.queue.submit([encoder.finish()]);
}

/* ------------------------------------------------------------------ */
/* Shared stage-runner plumbing                                        */
/* ------------------------------------------------------------------ */

/** Fraction of texels with position alpha ≥ 0.5 (raster coverage). */
function coverage(position: Float32Array): number {
  let covered = 0;
  for (let i = 3; i < position.length; i += 4) {
    if (position[i] >= 0.5) covered++;
  }
  return position.length > 0 ? covered / (position.length / 4) : 0;
}

/** Fraction of texels where the unocclude kernel pushed (mask = 1). */
function unoccludedMask(unocclude: Float32Array): number {
  let masked = 0;
  for (let i = 0; i < unocclude.length; i += 4) {
    if (unocclude[i] > 0.5) masked++;
  }
  return unocclude.length > 0 ? masked / (unocclude.length / 4) : 0;
}

function addSliceView(
  container: HTMLElement,
  title: string,
  image: { width: number; height: number; data: Uint8Array<ArrayBuffer> },
): void {
  const block = document.createElement('div');
  block.className = 'slice-view';
  const label = document.createElement('p');
  label.textContent = title;
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 320;
  const ctx = canvas.getContext('2d');
  if (ctx) drawRgba8ToCanvas(ctx, image);
  block.append(label, canvas);
  container.append(block);
}

interface StageUi {
  output: HTMLElement;
  status: HTMLElement;
  button: HTMLButtonElement;
  cancelButton?: HTMLButtonElement;
}

function stageUi(stage: 'm2' | 'm3'): StageUi | null {
  const output = document.getElementById(`${stage}-output`);
  const status = document.getElementById(`${stage}-status`);
  const button = document.getElementById(`run-${stage}`) as HTMLButtonElement | null;
  if (!output || !status || !button) return null;
  return {
    output,
    status,
    button,
    cancelButton: (document.getElementById(`cancel-${stage}`) as HTMLButtonElement | null) ?? undefined,
  };
}

function reportFailure(ui: StageUi, result: { ok: false; error: string }): void {
  ui.status.innerHTML = `<span class="status-err">Bake failed: ${ERROR_MESSAGES[result.error] ?? result.error}</span>`;
}

function reportThrow(ui: StageUi, error: unknown): void {
  const message = error instanceof Error ? error.message : String(error);
  ui.status.innerHTML = `<span class="status-err">Bake threw: ${message}</span>`;
  if (error instanceof Error && error.stack) {
    console.error(error);
  }
}

/* ------------------------------------------------------------------ */
/* M2 stage runner                                                     */
/* ------------------------------------------------------------------ */

async function runM2Stage(): Promise<void> {
  const ui = stageUi('m2');
  if (!ui) return;
  ui.button.setAttribute('disabled', 'true');
  ui.output.textContent = '';
  ui.status.textContent = 'Baking G-buffer…';

  const t0 = performance.now();
  try {
    const result: BakeGBufferResult = await bakeGBuffer(fixtureScene(), {
      device: webgpuDevice ?? undefined,
      atlasMaxSize: 1024,
      bias: 0.01,
      denoise: { strength: 1, range: 8 },
      onProgress: (fraction, message) => {
        ui.status.textContent = `${message} (${Math.round(fraction * 100)}%)`;
        return true;
      },
    });

    if (!result.ok) {
      reportFailure(ui, result);
      return;
    }

    const ms = Math.round(performance.now() - t0);
    // Debug hook for tools/verify-demo-remote.py (analytic self-checks
    // against the fixture geometry). Harmless otherwise.
    (window as unknown as { __lightmapperLastGBuffer: BakeGBufferResult }).__lightmapperLastGBuffer = result;
    result.destroy(); // readbacks stay valid; free the GPU side
    ui.status.innerHTML =
      `<span class="status-ok">G-buffer baked in ${ms} ms.</span> ` +
      `Atlas ${result.atlasSize[0]}×${result.atlasSize[1]} × ${result.atlasSlices} slice(s), ` +
      `${result.meshRects.length} mesh(es).`;

    for (let slice = 0; slice < result.atlasSlices; slice++) {
      const heading = document.createElement('h3');
      const cov = coverage(result.position[slice].data);
      const mask = unoccludedMask(result.unocclude[slice].data);
      heading.textContent =
        `Atlas slice ${slice} — coverage ${(cov * 100).toFixed(1)}%, ` +
        `unoccluded ${(mask * 100).toFixed(1)}%`;
      ui.output.append(heading);
      const row = document.createElement('div');
      row.className = 'slice-row';
      addSliceView(row, 'position (bounds-normalized RGB)', positionToPreview(result.position[slice], result.bounds));
      addSliceView(row, 'normal (0.5·n+0.5)', normalToPreview(result.normal[slice]));
      addSliceView(row, 'unocclude mask (red)', unoccludeToPreview(result.unocclude[slice]));
      ui.output.append(row);
    }
  } catch (error) {
    reportThrow(ui, error);
  } finally {
    ui.button.removeAttribute('disabled');
  }
}

/* ------------------------------------------------------------------ */
/* M3 stage runner                                                     */
/* ------------------------------------------------------------------ */

let cancelRequested = false;
/** The success variant of the bake result (the readbacks). */
type DirectLightSuccess = Extract<BakeDirectLightResult, { ok: true }>;
/** The last successful bake's readbacks — they outlive `destroy()` and feed the live exposure slider. */
let lastDirectLight: DirectLightSuccess | null = null;

function m3Quality(): BakeQuality {
  const select = document.getElementById('m3-quality') as HTMLSelectElement | null;
  const value = select?.value ?? 'medium';
  return value in QUALITY_RAY_COUNT ? (value as BakeQuality) : 'medium';
}

/** Draw every atlas slice of a bake, tone-mapped at `exposure` (1 − e^(−x·exposure)). */
function renderM3Output(ui: StageUi, result: DirectLightSuccess, exposure: number): void {
  ui.output.textContent = '';
  for (let slice = 0; slice < result.atlasSlices; slice++) {
    const stats = lightStats(result.lightmap[slice]);
    const heading = document.createElement('h3');
    heading.textContent =
      `Atlas slice ${slice} — lit ${(stats.lit * 100).toFixed(1)}% of the atlas, ` +
      `mean ${stats.mean.toFixed(2)}, max ${stats.max.toFixed(2)} (HDR), NaN texels ${stats.nan}`;
    heading.className = stats.nan > 0 ? 'status-err' : '';
    ui.output.append(heading);
    const row = document.createElement('div');
    row.className = 'slice-row';
    addSliceView(row, `direct lightmap — 1 − e^(−x·${exposure.toFixed(1)})`, lightToPreview(result.lightmap[slice], exposure));
    ui.output.append(row);
  }
}

async function runM3Stage(): Promise<void> {
  const ui = stageUi('m3');
  if (!ui) return;
  ui.button.setAttribute('disabled', 'true');
  ui.cancelButton?.removeAttribute('disabled');
  ui.output.textContent = '';
  ui.status.textContent = 'Baking direct light…';
  cancelRequested = false;
  lastDirectLight = null;

  const exposure = Number((document.getElementById('m3-exposure') as HTMLInputElement | null)?.value ?? 1);
  const quality = m3Quality();

  const t0 = performance.now();
  try {
    const result: BakeDirectLightResult = await bakeDirectLight(fixtureScene(), {
      device: webgpuDevice ?? undefined,
      atlasMaxSize: 1024,
      bias: 0.01,
      denoise: { strength: 1, range: 8 },
      quality,
      onProgress: (fraction, message) => {
        ui.status.textContent = `${message} (${Math.round(fraction * 100)}%)`;
        return !cancelRequested; // cooperative cancel at the next region boundary
      },
    });

    if (!result.ok) {
      reportFailure(ui, result);
      return;
    }

    const ms = Math.round(performance.now() - t0);
    // Debug hook for tools/verify-demo-remote.py. Harmless otherwise.
    (window as unknown as { __lightmapperLastDirectLight: BakeDirectLightResult }).__lightmapperLastDirectLight = result;
    result.destroy(); // readbacks stay valid; free the GPU side
    ui.status.innerHTML =
      `<span class="status-ok">Direct light baked in ${ms} ms.</span> ` +
      `Atlas ${result.atlasSize[0]}×${result.atlasSize[1]} × ${result.atlasSlices} slice(s), ` +
      `${result.rayCount} rays per texel (${quality}).`;
    lastDirectLight = result;
    renderM3Output(ui, result, exposure);
  } catch (error) {
    reportThrow(ui, error);
  } finally {
    ui.button.removeAttribute('disabled');
    ui.cancelButton?.setAttribute('disabled', 'true');
  }
}

/* ------------------------------------------------------------------ */
/* Wiring                                                              */
/* ------------------------------------------------------------------ */

function wireRunner(stage: 'm2' | 'm3'): void {
  const run = stage === 'm2' ? runM2Stage : runM3Stage;
  document.getElementById(`run-${stage}`)?.addEventListener('click', () => void run());
  if (stage === 'm3') {
    document.getElementById('cancel-m3')?.addEventListener('click', () => {
      cancelRequested = true;
      const status = document.getElementById('m3-status');
      if (status) status.textContent = 'Cancelling at the next region boundary…';
    });
    // The exposure is a display setting: re-tone-map the last bake's readbacks
    // instead of baking again (coalesced to one render per animation frame).
    const exposure = document.getElementById('m3-exposure') as HTMLInputElement | null;
    const exposureOut = document.getElementById('m3-exposure-out');
    let frameRequested = false;
    exposure?.addEventListener('input', () => {
      if (exposureOut) exposureOut.textContent = Number(exposure.value).toFixed(1);
      if (frameRequested) return;
      frameRequested = true;
      requestAnimationFrame(() => {
        frameRequested = false;
        const result = lastDirectLight;
        const ui = stageUi('m3');
        if (result && ui && exposure) renderM3Output(ui, result, Number(exposure.value));
      });
    });
  }
}

/**
 * Headless verification hook (tools/verify-demo-remote.py): `?autorun`
 * runs the M2 stage, `?autorun=m3` the M3 stage, as soon as the capability
 * probe has a device (software-WebGPU verification box). `quality=low|…`
 * picks the M3 ray count.
 */
function autorunStage(): 'm2' | 'm3' | null {
  if (typeof location === 'undefined') return null;
  const match = /[?&]autorun(?:=([^&]*))?/.exec(location.search);
  if (match === null) return null;
  return match[1] === 'm3' ? 'm3' : 'm2';
}

function wireAutorun(): void {
  const stage = autorunStage();
  if (stage === null) return;
  if (stage === 'm3') {
    const quality = new URLSearchParams(location.search).get('quality');
    const select = document.getElementById('m3-quality') as HTMLSelectElement | null;
    if (select && quality !== null && quality in QUALITY_RAY_COUNT) {
      select.value = quality;
    }
  }
  const run = stage === 'm2' ? runM2Stage : runM3Stage;
  const tryRun = (attempt: number): void => {
    if (webgpuDevice !== null) {
      void run();
    } else if (attempt < 40) {
      setTimeout(() => tryRun(attempt + 1), 250);
    }
  };
  setTimeout(() => tryRun(0), 250);
}

void runProbe();
wireRunner('m2');
wireRunner('m3');
wireAutorun();
