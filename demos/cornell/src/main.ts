/**
 * Demo shell: WebGPU capability probe + the milestone stage runners.
 *
 * "Run M2 stage" bakes the fixture scene's G-buffer (raster split passes +
 * unocclude) and shows the position / normal / unocclude atlas slices.
 * "Run M3 stage" continues with the primary kernel and shows the direct
 * lightmap (docs/ROADMAP.md): per texel, every light with Halton texel
 * anti-aliasing, Vogel-disk soft shadows and transparency, dispatched in
 * region chunks with progress + cancel.
 * "Run M4 stage" continues with the secondary kernel (path-traced bounces,
 * region × ray chunks) and the light-probe kernel, and shows the indirect
 * light on its own, the baked lightmap and the probes as a top-down map.
 * "Run M5 stage" runs the whole bake through the finishing passes — JNLM
 * denoiser, dilate, seam blend — and shows the finished lightmap next to
 * the un-finished one, with tone-mapped PNG and rgbah downloads, and loads
 * PNG exports of a native Godot bake beside ours (difference view); the
 * full Cornell bake UI lands in M6.
 */

import {
  NATIVE_DIFFERENCE_GAIN,
  BakeScene,
  QUALITY_RAY_COUNT,
  bakeDirectLight,
  bakeGBuffer,
  bakeIndirectLight,
  bakeLightmap,
  compareWithNative,
  drawRgba8ToCanvas,
  f16ToF32,
  indirectLightToPreview,
  lightExportToPreview,
  lightStats,
  lightToPngBlob,
  lightToPreview,
  normalToPreview,
  positionToPreview,
  shadowmaskToPngBlob,
  shadowmaskToPreview,
  unoccludeToPreview,
  type BakeDirectLightOptions,
  type BakeDirectLightResult,
  type BakeGBufferOptions,
  type BakeGBufferResult,
  type BakeIndirectLightOptions,
  type BakeIndirectLightResult,
  type BakeLightmapOptions,
  type BakeLightmapResult,
  type BakeQuality,
  type Rgba8Image,
} from '@lightmapper/core';
import { finishingScene, fixtureScene } from './fixture.js';
import { m6 } from './m6.js';
import { sceneToGlb, copyLights } from './gltf-export.js';
import { loadGltf } from '@lightmapper/io';
import { createAccelerationStructures, blitMeshesIntoAtlas } from '@lightmapper/core';
import { DEFAULT_ORBIT, orbitView, projectToPixel } from './viewer/math.js';
import { addDownloadRow, addSliceView, downloadBlob, fmtBytes, setText } from './ui.js';
import { PROBE_DIRECTIONS, drawProbeLayer, groupProbesByY, probeAt, probeRadiance, type ProbeDirectionKey } from './probes.js';

let webgpuDevice: GPUDevice | null = null;

/**
 * Debug hook for tools/verify-demo-remote.py (analytic self-checks on
 * software WebGPU). Harmless otherwise: the bakes it exposes run on the
 * probe's device.
 */
(window as unknown as { __lightmapperDebug: unknown }).__lightmapperDebug = {
  f16ToF32,
  BakeScene,
  /** The probe's device (null until the capability probe finished). */
  getDevice: () => webgpuDevice,
  bakeDirectLight: (scene: BakeScene, options: Omit<BakeDirectLightOptions, 'device'> = {}) =>
    bakeDirectLight(scene, { device: webgpuDevice ?? undefined, ...options }),
  bakeIndirectLight: (scene: BakeScene, options: Omit<BakeIndirectLightOptions, 'device'> = {}) =>
    bakeIndirectLight(scene, { device: webgpuDevice ?? undefined, ...options }),
  bakeGBuffer: (scene: BakeScene, options: Omit<BakeGBufferOptions, 'device'> = {}) =>
    bakeGBuffer(scene, { device: webgpuDevice ?? undefined, ...options }),
  bakeLightmap: (scene: BakeScene, options: Omit<BakeLightmapOptions, 'device'> = {}) =>
    bakeLightmap(scene, { device: webgpuDevice ?? undefined, ...options }),
  /** The M6 card: its bake, its scene, its viewer (the demo's own entry points). */
  m6,
  /** glTF in and out, for the round-trip check. */
  loadGltf,
  sceneToGlb,
  copyLights,
  fixtureScene,
  blitMeshesIntoAtlas,
  createAccelerationStructures,
  orbitView,
  projectToPixel,
  DEFAULT_ORBIT,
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
  const setBadge = (text: string, ok: boolean): void => {
    const badge = document.getElementById('gpu-badge');
    if (badge === null) return;
    badge.textContent = text;
    badge.classList.toggle('is-ready', ok);
    badge.classList.toggle('is-error', !ok);
  };

  if (!('gpu' in navigator) || !navigator.gpu) {
    setBadge('WebGPU unavailable', false);
    setText(
      'probe',
      `<p><span class="status-err">WebGPU is not available in this browser.</span></p>
       <p class="hint">Try a recent Chrome/Edge (113+), or Safari 18+ / iOS 18+. On Linux you may need
       <code>chrome://flags/#enable-unsafe-webgpu</code>. Headless/CI recipes are documented in
       docs/PORTING_PLAYBOOK.md §7.</p>`,
    );
    setText('m6-status', '<span class="status-err">The bake needs WebGPU: this browser does not have it (see above).</span>');
    return;
  }

  let adapter: GPUAdapter | null = null;
  try {
    adapter = await navigator.gpu.requestAdapter();
  } catch {
    adapter = null;
  }
  if (!adapter) {
    setBadge('No WebGPU adapter', false);
    setText(
      'probe',
      `<p><span class="status-warn">WebGPU exists but no adapter was returned</span> (possible on GPU-less machines or blocklisted drivers).</p>`,
    );
    setText('m6-status', '<span class="status-err">No WebGPU adapter: the bake cannot run on this machine.</span>');
    return;
  }

  let device: GPUDevice | null = null;
  try {
    device = await adapter.requestDevice();
  } catch {
    device = null;
  }
  if (!device) {
    setBadge('WebGPU error', false);
    setText('probe', `<p><span class="status-err">Adapter found but device creation failed.</span></p>`);
    setText('m6-status', '<span class="status-err">The GPU device could not be created: the bake cannot run.</span>');
    return;
  }
  webgpuDevice = device;
  for (const id of ['run-m2', 'run-m3', 'run-m4', 'run-m5']) {
    document.getElementById(id)?.removeAttribute('disabled');
  }
  m6.attach(device);
  setText('m2-status', 'Ready — click Run M2 stage.');
  setText('m3-status', 'Ready — click Run M3 stage.');
  setText('m4-status', 'Ready — click Run M4 stage.');
  setText('m5-status', 'Ready — click Run M5 stage.');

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

  setBadge('WebGPU ready', true);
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

interface StageUi {
  output: HTMLElement;
  status: HTMLElement;
  button: HTMLButtonElement;
  cancelButton?: HTMLButtonElement;
}

function stageUi(stage: 'm2' | 'm3' | 'm4' | 'm5'): StageUi | null {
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

/** The quality preset selected for a stage's `<select id="{stage}-quality">` (default medium). */
function stageQuality(stage: 'm3' | 'm4' | 'm5'): BakeQuality {
  const select = document.getElementById(`${stage}-quality`) as HTMLSelectElement | null;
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
  const quality = stageQuality('m3');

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
/* M4 stage runner                                                     */
/* ------------------------------------------------------------------ */

/** The success variant of the bake result (the readbacks). */
type IndirectLightSuccess = Extract<BakeIndirectLightResult, { ok: true }>;
/** The last successful bake's readbacks — they outlive `destroy()` and feed the live display controls. */
let lastIndirectLight: IndirectLightSuccess | null = null;
let cancelM4 = false;

function selectValue<T extends string>(id: string, allowed: readonly T[], fallback: T): T {
  const select = document.getElementById(id) as HTMLSelectElement | null;
  const value = select?.value as T | undefined;
  return value !== undefined && allowed.includes(value) ? value : fallback;
}

function m4Bounces(): number {
  const input = document.getElementById('m4-bounces') as HTMLInputElement | null;
  const value = Number(input?.value ?? 3);
  return Number.isInteger(value) && value >= 0 && value <= 16 ? value : 3;
}

function m4Exposure(): number {
  return Number((document.getElementById('m4-exposure') as HTMLInputElement | null)?.value ?? 1);
}

/** Draw every atlas slice of a bake at `exposure`: direct, indirect-only and total. */
function renderM4Output(ui: StageUi, result: IndirectLightSuccess, exposure: number): void {
  ui.output.textContent = '';
  for (let slice = 0; slice < result.atlasSlices; slice++) {
    const total = lightStats(result.lightmap[slice]);
    const heading = document.createElement('h3');
    heading.textContent =
      `Atlas slice ${slice} — lit ${(total.lit * 100).toFixed(1)}% of the atlas, ` +
      `mean ${total.mean.toFixed(2)}, max ${total.max.toFixed(2)} (HDR, direct + indirect), NaN texels ${total.nan}`;
    heading.className = total.nan > 0 ? 'status-err' : '';
    ui.output.append(heading);
    const row = document.createElement('div');
    row.className = 'slice-row';
    addSliceView(row, `direct light only — 1 − e^(−x·${exposure.toFixed(1)})`, lightToPreview(result.directLight[slice], exposure));
    addSliceView(row, `indirect light only (total − direct) — 1 − e^(−x·${exposure.toFixed(1)})`, indirectLightToPreview(result.lightmap[slice], result.directLight[slice], exposure));
    addSliceView(row, `baked lightmap (direct + indirect) — 1 − e^(−x·${exposure.toFixed(1)})`, lightToPreview(result.lightmap[slice], exposure));
    ui.output.append(row);
  }
}

/** The probe overlay: one lattice level of probes, colored toward the selected direction. */
function renderM4Probes(ui: StageUi, result: IndirectLightSuccess): void {
  const probes = result.probes;
  if (probes === null) {
    const note = document.createElement('p');
    note.className = 'hint';
    note.textContent = 'The scene has no light probes.';
    ui.output.append(note);
    return;
  }
  const layers = groupProbesByY(probes.positions);
  const layerSlider = document.getElementById('m4-probe-layer') as HTMLInputElement | null;
  const layerOut = document.getElementById('m4-probe-layer-out');
  if (layerSlider) {
    // The probe count changes between bakes; keep the slider in range.
    layerSlider.max = String(Math.max(0, layers.length - 1));
    if (Number(layerSlider.value) > layers.length - 1) layerSlider.value = layerSlider.max;
  }
  const layerIndex = Math.min(Number(layerSlider?.value ?? 0), layers.length - 1);
  const layer = layers[layerIndex]!;
  if (layerOut) layerOut.textContent = `${layerIndex + 1}/${layers.length}`;
  const dirKey = selectValue('m4-probe-dir', Object.keys(PROBE_DIRECTIONS) as ProbeDirectionKey[], 'up');
  const dir = PROBE_DIRECTIONS[dirKey];
  const exposure = m4Exposure();

  const heading = document.createElement('h3');
  heading.textContent =
    `Light probes — ${probes.positions.length / 3} in total, level ${layerIndex + 1} of ${layers.length} ` +
    `(y = ${layer.y.toFixed(2)}, ${layer.probes.length} probes). Color: light arriving from ${dirKey}.`;
  ui.output.append(heading);

  const canvas = document.createElement('canvas');
  canvas.width = 440;
  canvas.height = 520;
  canvas.className = 'probe-map';
  drawProbeLayer(canvas, probes, layer, dir, exposure);
  const block = document.createElement('div');
  block.className = 'probe-block';
  const hover = document.createElement('p');
  hover.className = 'probe-hover';
  hover.textContent = 'Move the pointer over a probe to read its spherical-harmonic coefficients.';
  canvas.addEventListener('mousemove', (event) => {
    const probe = probeAt(canvas, probes, layer, event.clientX, event.clientY);
    if (probe < 0) {
      hover.textContent = 'Move the pointer over a probe to read its spherical-harmonic coefficients.';
      return;
    }
    const p = probes.positions;
    const l0 = Array.from(probes.sh9.subarray(probe * 27, probe * 27 + 3));
    const r = probeRadiance(probes, probe, dir);
    const f = (v: number) => v.toFixed(3);
    hover.textContent =
      `Probe ${probe} at (${f(p[probe * 3]!)}, ${f(p[probe * 3 + 1]!)}, ${f(p[probe * 3 + 2]!)}) — ` +
      `L0 = (${l0.map(f).join(', ')}); radiance toward ${dirKey} of a white diffuse surface = (${r.map(f).join(', ')}).`;
  });
  canvas.addEventListener('mouseleave', () => {
    hover.textContent = 'Move the pointer over a probe to read its spherical-harmonic coefficients.';
  });
  block.append(canvas, hover);
  ui.output.append(block);
}

function renderM4(ui: StageUi): void {
  const result = lastIndirectLight;
  if (result === null) return;
  renderM4Output(ui, result, m4Exposure());
  renderM4Probes(ui, result);
}

async function runM4Stage(): Promise<void> {
  const ui = stageUi('m4');
  if (!ui) return;
  ui.button.setAttribute('disabled', 'true');
  ui.cancelButton?.removeAttribute('disabled');
  ui.output.textContent = '';
  ui.status.textContent = 'Baking indirect light and light probes…';
  cancelM4 = false;
  lastIndirectLight = null;

  const exposure = m4Exposure();
  const quality = stageQuality('m4');
  const bounces = m4Bounces();

  const t0 = performance.now();
  try {
    const result: BakeIndirectLightResult = await bakeIndirectLight(fixtureScene(), {
      device: webgpuDevice ?? undefined,
      atlasMaxSize: 1024,
      bias: 0.01,
      denoise: { strength: 1, range: 8 },
      quality,
      bounces,
      onProgress: (fraction, message) => {
        ui.status.textContent = `${message} (${Math.round(fraction * 100)}%)`;
        return !cancelM4; // cooperative cancel at the next region / ray-chunk boundary
      },
    });

    if (!result.ok) {
      reportFailure(ui, result);
      return;
    }

    const ms = Math.round(performance.now() - t0);
    // Debug hook for tools/verify-demo-remote.py. Harmless otherwise.
    (window as unknown as { __lightmapperLastIndirectLight: BakeIndirectLightResult }).__lightmapperLastIndirectLight = result;
    result.destroy(); // readbacks stay valid; free the GPU side
    const probeCount = result.probes === null ? 0 : result.probes.positions.length / 3;
    ui.status.innerHTML =
      `<span class="status-ok">Indirect light baked in ${ms} ms.</span> ` +
      `Atlas ${result.atlasSize[0]}×${result.atlasSize[1]} × ${result.atlasSlices} slice(s), ` +
      `${result.rayCount} rays per texel, ${bounces} bounce(s); ${probeCount} light probes × ${result.probeRayCount} rays.`;
    lastIndirectLight = result;
    renderM4(ui);
  } catch (error) {
    reportThrow(ui, error);
  } finally {
    ui.button.removeAttribute('disabled');
    ui.cancelButton?.setAttribute('disabled', 'true');
  }
}

/* ------------------------------------------------------------------ */
/* M5 stage runner                                                     */
/* ------------------------------------------------------------------ */

/** The success variant of the bake result (the readbacks). */
type LightmapSuccess = Extract<BakeLightmapResult, { ok: true }>;
/** The last successful bake's readbacks — they outlive `destroy()` and feed the live display controls. */
let lastLightmap: LightmapSuccess | null = null;
let cancelM5 = false;

function m5Checked(id: string): boolean {
  return (document.getElementById(id) as HTMLInputElement | null)?.checked ?? false;
}

function m5Exposure(): number {
  return Number((document.getElementById('m5-exposure') as HTMLInputElement | null)?.value ?? 4);
}

function m5Bounces(): number {
  const input = document.getElementById('m5-bounces') as HTMLInputElement | null;
  const value = Number(input?.value ?? 3);
  return Number.isInteger(value) && value >= 0 && value <= 16 ? value : 3;
}

/** A native export loaded beside the last bake. */
interface NativeExport {
  name: string;
  bitmap: ImageBitmap;
}

/**
 * Native exports of the same scene, in atlas-slice order: the file at
 * position s is shown beside slice s of the current or the next bake whose
 * atlas has its size; the exposure slider re-renders them with it.
 */
let nativeBakes: Array<NativeExport | undefined> = [];
/** The bytes of each loaded bitmap — decoding is the expensive part. */
const nativeBytes = new Map<ImageBitmap, Rgba8Image>();

function nativeStatus(text: string): void {
  const el = document.getElementById('m5-native-status');
  if (el) el.textContent = text;
}

/** The bytes of an image as its file stores them (no colour conversion, no premultiplication). */
function rgba8Of(bitmap: ImageBitmap): Rgba8Image {
  let bytes = nativeBytes.get(bitmap);
  if (bytes === undefined) {
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('2D canvas context unavailable');
    ctx.drawImage(bitmap, 0, 0);
    const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
    bytes = { width: bitmap.width, height: bitmap.height, data: new Uint8Array(data.buffer as ArrayBuffer) };
    nativeBytes.set(bitmap, bytes);
  }
  return bytes;
}

/** Load the chosen files as native exports and show them beside the last bake (or the next one). */
async function onNativeFiles(): Promise<void> {
  const input = document.getElementById('m5-native') as HTMLInputElement | null;
  const files = input?.files ? Array.from(input.files) : [];
  for (const export_ of nativeBakes) export_?.bitmap.close();
  nativeBakes = [];
  const problems: string[] = [];
  for (const [i, file] of files.entries()) {
    try {
      const bitmap = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      nativeBytes.delete(bitmap);
      nativeBakes[i] = { name: file.name, bitmap };
    } catch (error) {
      problems.push(`${file.name}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  const loaded = nativeBakes.filter((export_): export_ is NativeExport => export_ !== undefined).length;
  const result = lastLightmap;
  nativeStatus(
    problems.length > 0
      ? problems.join(' · ')
      : loaded === 0
        ? ''
        : result === null
          ? `${loaded} native export(s) loaded — they will be shown beside the next bake.`
          : `${loaded} native export(s) loaded, shown beside ours.`,
  );
  const ui = stageUi('m5');
  if (result && ui) renderM5(ui, result, m5Exposure());
}

/** Draw every atlas slice: the un-finished lightmap next to the finished one, the shadowmask if any, and downloads. */
function renderM5(ui: StageUi, result: LightmapSuccess, exposure: number): void {
  ui.output.textContent = '';
  for (const warning of result.warnings) {
    const note = document.createElement('p');
    note.className = 'hint status-warn';
    note.textContent = `Warning: ${warning}`;
    ui.output.append(note);
  }
  const f = (v: number) => v.toFixed(2);
  for (let slice = 0; slice < result.atlasSlices; slice++) {
    const raw = lightStats(result.rawLightmap[slice]!);
    const finished = lightStats(result.lightmap[slice]!);
    const heading = document.createElement('h3');
    heading.textContent =
      `Atlas slice ${slice} — lit ${(finished.lit * 100).toFixed(1)}% of the atlas, mean raw ${f(raw.mean)} → finished ${f(finished.mean)} (HDR), ` +
      `NaN texels raw ${raw.nan} / finished ${finished.nan}`;
    heading.className = raw.nan + finished.nan > 0 ? 'status-err' : '';
    ui.output.append(heading);
    const row = document.createElement('div');
    row.className = 'slice-row';
    addSliceView(row, `un-finished lightmap (direct + bounces) — 1 − e^(−x·${exposure.toFixed(1)})`, lightToPreview(result.rawLightmap[slice]!, exposure));
    addSliceView(row, `finished lightmap (denoised, dilated, seams blended) — 1 − e^(−x·${exposure.toFixed(1)})`, lightToPreview(result.lightmap[slice]!, exposure));
    if (result.shadowmasks !== null) {
      addSliceView(row, 'shadowmask of the dynamic light (r8: black = shadowed, white = lit)', shadowmaskToPreview(result.shadowmasks[slice]!));
    }
    ui.output.append(row);
    // Beside a native export of the same slice: both clipped to 0–1 as an
    // 8-bit export clips them, then their difference.
    const native = nativeBakes[slice];
    if (native !== undefined && (native.bitmap.width !== result.atlasSize[0] || native.bitmap.height !== result.atlasSize[1])) {
      const note = document.createElement('p');
      note.className = 'hint status-warn';
      note.textContent =
        `“${native.name}” is ${native.bitmap.width}×${native.bitmap.height}, the atlas is ` +
        `${result.atlasSize[0]}×${result.atlasSize[1]} — not compared.`;
      ui.output.append(note);
    } else if (native !== undefined) {
      const comparison = compareWithNative(result.lightmap[slice]!, rgba8Of(native.bitmap));
      const compareRow = document.createElement('div');
      compareRow.className = 'slice-row';
      addSliceView(compareRow, `native bake “${native.name}” (8-bit export, linear 0–1) — 1 − e^(−x·${exposure.toFixed(1)})`, lightExportToPreview(rgba8Of(native.bitmap), exposure));
      addSliceView(compareRow, 'ours, clipped to 0–1 like an 8-bit export — the same view', lightExportToPreview(comparison.clipped, exposure));
      addSliceView(compareRow, `|ours − native| × ${NATIVE_DIFFERENCE_GAIN} (black = equal)`, comparison.difference);
      ui.output.append(compareRow);
      const stats = document.createElement('p');
      stats.className = 'hint';
      stats.textContent =
        `Against “${native.name}”: mean |Δ| ${comparison.meanAbs.toFixed(2)} / 255 over ${comparison.litTexels} lit texels, ` +
        `largest ${comparison.maxAbs} / 255. Everything above 1.0 is clipped on both sides.`;
      ui.output.append(stats);
    }
    addDownloadRow(ui.output, [
      {
        label: `Download slice ${slice}: PNG (tone-mapped, exposure ${exposure.toFixed(1)})`,
        save: async () => downloadBlob(await lightToPngBlob(result.lightmap[slice]!, exposure), `lightmap-slice${slice}-exposure${exposure.toFixed(1)}.png`),
      },
      {
        label: `Download slice ${slice}: rgbah (.bin, HDR half floats)`,
        save: async () => downloadBlob(new Blob([result.lightmap[slice]!.data], { type: 'application/octet-stream' }), `lightmap-slice${slice}-rgbah.bin`),
      },
      ...(result.shadowmasks === null
        ? []
        : [
            {
              label: `Download shadowmask ${slice}: PNG`,
              save: async () => downloadBlob(await shadowmaskToPngBlob(result.shadowmasks![slice]!), `shadowmask-slice${slice}.png`),
            },
          ]),
    ]);
  }
}

async function runM5Stage(): Promise<void> {
  const ui = stageUi('m5');
  if (!ui) return;
  ui.button.setAttribute('disabled', 'true');
  ui.cancelButton?.removeAttribute('disabled');
  ui.output.textContent = '';
  ui.status.textContent = 'Baking the lightmap (all passes)…';
  cancelM5 = false;
  lastLightmap = null;

  const exposure = m5Exposure();
  const quality = stageQuality('m5');
  const bounces = m5Bounces();
  const denoise = m5Checked('m5-denoise');
  const shadowmask = m5Checked('m5-shadowmask');

  const t0 = performance.now();
  try {
    const result: BakeLightmapResult = await bakeLightmap(finishingScene({ seams: m5Checked('m5-seams'), dynamicLight: shadowmask }), {
      device: webgpuDevice ?? undefined,
      atlasMaxSize: 1024,
      bias: 0.01,
      denoise: denoise ? { strength: 1, range: 8 } : null,
      quality,
      bounces,
      bakeShadowmask: shadowmask,
      blendSeamsDebug: m5Checked('m5-debug'),
      onProgress: (fraction, message) => {
        ui.status.textContent = `${message} (${Math.round(fraction * 100)}%)`;
        return !cancelM5; // cooperative cancel at the next region / slice boundary
      },
    });

    if (!result.ok) {
      reportFailure(ui, result);
      return;
    }

    const ms = Math.round(performance.now() - t0);
    // Debug hook for tools/verify-demo-remote.py. Harmless otherwise.
    (window as unknown as { __lightmapperLastLightmap: BakeLightmapResult }).__lightmapperLastLightmap = result;
    result.destroy(); // readbacks stay valid; free the GPU side
    const probeCount = result.probes === null ? 0 : result.probes.positions.length / 3;
    ui.status.innerHTML =
      `<span class="status-ok">Lightmap baked in ${ms} ms.</span> ` +
      `Atlas ${result.atlasSize[0]}×${result.atlasSize[1]} × ${result.atlasSlices} slice(s), ` +
      `${result.rayCount} rays per texel, ${bounces} bounce(s), denoiser ${denoise ? 'on' : 'off'}; ` +
      `${probeCount} light probes × ${result.probeRayCount} rays` +
      (result.shadowmasks === null ? '' : ', shadowmask baked') +
      (result.warnings.length > 0 ? `, ${result.warnings.length} warning(s)` : '') +
      '.';
    lastLightmap = result;
    renderM5(ui, result, exposure);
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

function wireRunner(stage: 'm2' | 'm3' | 'm4' | 'm5'): void {
  const run = stage === 'm2' ? runM2Stage : stage === 'm3' ? runM3Stage : stage === 'm4' ? runM4Stage : runM5Stage;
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
  if (stage === 'm4') {
    document.getElementById('cancel-m4')?.addEventListener('click', () => {
      cancelM4 = true;
      const status = document.getElementById('m4-status');
      if (status) status.textContent = 'Cancelling at the next region or ray-chunk boundary…';
    });
    const bounces = document.getElementById('m4-bounces') as HTMLInputElement | null;
    const bouncesOut = document.getElementById('m4-bounces-out');
    bounces?.addEventListener('input', () => {
      if (bouncesOut) bouncesOut.textContent = bounces.value;
    });
    // Exposure, probe level and probe direction are display settings: redraw
    // the last bake's readbacks instead of baking again.
    const redraw = (): void => renderM4Coalesced();
    for (const id of ['m4-exposure', 'm4-probe-layer', 'm4-probe-dir']) {
      document.getElementById(id)?.addEventListener('input', redraw);
    }
    const exposure = document.getElementById('m4-exposure') as HTMLInputElement | null;
    exposure?.addEventListener('input', () => {
      const out = document.getElementById('m4-exposure-out');
      if (out) out.textContent = Number(exposure.value).toFixed(1);
    });
  }
  if (stage === 'm5') {
    document.getElementById('cancel-m5')?.addEventListener('click', () => {
      cancelM5 = true;
      const status = document.getElementById('m5-status');
      if (status) status.textContent = 'Cancelling at the next region or slice boundary…';
    });
    // Exposure is a display setting: re-tone-map the last bake's readbacks
    // instead of baking again (coalesced to one render per animation frame).
    document.getElementById('m5-native')?.addEventListener('change', () => void onNativeFiles());
    const exposure = document.getElementById('m5-exposure') as HTMLInputElement | null;
    exposure?.addEventListener('input', () => {
      const out = document.getElementById('m5-exposure-out');
      if (out) out.textContent = Number(exposure.value).toFixed(1);
      if (m5FrameRequested) return;
      m5FrameRequested = true;
      requestAnimationFrame(() => {
        m5FrameRequested = false;
        const result = lastLightmap;
        const ui = stageUi('m5');
        if (result && ui) renderM5(ui, result, m5Exposure());
      });
    });
  }
}

let m5FrameRequested = false;

let m4FrameRequested = false;
function renderM4Coalesced(): void {
  if (m4FrameRequested) return;
  m4FrameRequested = true;
  requestAnimationFrame(() => {
    m4FrameRequested = false;
    const ui = stageUi('m4');
    if (ui) renderM4(ui);
  });
}

/**
 * Headless verification hook (tools/verify-demo-remote.py): `?autorun`
 * runs the M2 stage, `?autorun=m3` the M3 stage, `?autorun=m4` the M4
 * stage, `?autorun=m5` the M5 stage and `?autorun=m6` the M6 bake card, as
 * soon as the capability probe has a device (software-WebGPU verification
 * box). `quality=low|…` picks the ray-count preset and `bounces=N` the
 * bounce count; the M5 checkboxes follow `denoise=0|1`, `seams=0|1`,
 * `shadowmask=0|1` and `debug=0|1`; `scene=procedural|gltf-uv2|gltf-unwrap`
 * picks the M6 scene.
 */
function autorunStage(): 'm2' | 'm3' | 'm4' | 'm5' | 'm6' | null {
  if (typeof location === 'undefined') return null;
  const match = /[?&]autorun(?:=([^&]*))?/.exec(location.search);
  if (match === null) return null;
  return match[1] === 'm3' ? 'm3' : match[1] === 'm4' ? 'm4' : match[1] === 'm5' ? 'm5' : match[1] === 'm6' ? 'm6' : 'm2';
}

function wireAutorun(): void {
  const stage = autorunStage();
  if (stage === null) return;
  const params = new URLSearchParams(location.search);
  const quality = params.get('quality');
  if (stage !== 'm2' && quality !== null && quality in QUALITY_RAY_COUNT) {
    const select = document.getElementById(`${stage}-quality`) as HTMLSelectElement | null;
    if (select) select.value = quality;
  }
  if (stage === 'm4' || stage === 'm5') {
    const bounces = document.getElementById(`${stage}-bounces`) as HTMLInputElement | null;
    const bouncesOut = document.getElementById(`${stage}-bounces-out`);
    if (bounces && bouncesOut && params.get('bounces') !== null) {
      bounces.value = params.get('bounces')!;
      bouncesOut.textContent = bounces.value;
    }
  }
  if (stage === 'm5') {
    for (const name of ['denoise', 'seams', 'shadowmask', 'debug']) {
      const value = params.get(name);
      const box = document.getElementById(`m5-${name}`) as HTMLInputElement | null;
      if (box && value !== null) box.checked = value === '1';
    }
  }
  if (stage === 'm6') {
    const scene = params.get('scene');
    const allowedScenes = ['procedural', 'sponza', 'suzanne-hdri', 'gltf-uv2', 'gltf-unwrap'];
    if (scene !== null && allowedScenes.includes(scene)) {
      m6.selectScene(scene as Parameters<typeof m6.selectScene>[0], { updateStatus: false });
    }
    const quality = params.get('quality');
    if (quality !== null && quality in QUALITY_RAY_COUNT) {
      const select = document.getElementById('m6-quality') as HTMLSelectElement | null;
      if (select !== null) select.value = quality;
    }
    const setSelect = (id: string, value: string | null, allowed: readonly string[]): void => {
      if (value === null || !allowed.includes(value)) return;
      const select = document.getElementById(id) as HTMLSelectElement | null;
      if (select !== null) select.value = value;
    };
    setSelect('m6-atlas', params.get('atlas'), ['512', '1024', '2048']);
    const bounces = document.getElementById('m6-bounces') as HTMLInputElement | null;
    const bouncesOut = document.getElementById('m6-bounces-out');
    if (bounces !== null && bouncesOut !== null && params.get('bounces') !== null) {
      const value = Math.max(Number(bounces.min || 0), Number(params.get('bounces')));
      bounces.value = String(value);
      bouncesOut.textContent = bounces.value;
    }
    const denoise = document.getElementById('m6-denoise') as HTMLInputElement | null;
    if (denoise !== null && params.get('denoise') !== null) denoise.checked = params.get('denoise') === '1';
    const exposure = params.get('exposure');
    if (exposure !== null) {
      const input = document.getElementById('m6-exposure') as HTMLInputElement | null;
      const out = document.getElementById('m6-exposure-out');
      if (input !== null) {
        input.value = exposure;
        if (out !== null) out.textContent = Number(exposure).toFixed(1);
      }
    }
  }
  const run =
    stage === 'm2' ? runM2Stage : stage === 'm3' ? runM3Stage : stage === 'm4' ? runM4Stage : stage === 'm5' ? runM5Stage : () => m6.run();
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
wireRunner('m4');
wireRunner('m5');
wireAutorun();
