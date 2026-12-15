/**
 * The M6 card: the working demo. Pick a scene (the procedural Cornell box,
 * the same box through glTF — with its own `TEXCOORD_1` or unwrapped at
 * load by xatlas — or a file you drop in), click Bake, watch the stages and
 * the clock, then orbit the result: static surfaces lit by their finished
 * lightmap, a moving sphere lit by the baked light probes.
 *
 * Not a port: this is the consumer side of the bake (DESIGN §6). The bake
 * itself goes through `Lightmapper` (ADR-0020); the viewer is
 * `viewer/viewer.ts`.
 */

import {
  Lightmapper,
  QUALITY_RAY_COUNT,
  f16ToF32,
  lightToPngBlob,
  lightToPreview,
  type BakeQuality,
  type BakeScene,
  type LightmapperBakeResult,
  type MeshRect,
  type ReadbackImage16F,
} from '@lightmapper/core';
import { loadGltf } from '@lightmapper/io';
import { UnwrapWorker } from '@lightmapper/unwrap';
import { copyLights, sceneToGlb } from './gltf-export.js';
import { fixtureScene } from './fixture.js';
import { DEFAULT_ORBIT, orbitBy, orbitView, projectToPixel, type OrbitCamera } from './viewer/math.js';
import {
  Viewer,
  createOffscreenTarget,
  readOffscreen,
  viewerSceneFromBake,
  type ViewerFrameOptions,
  type ViewerScene,
} from './viewer/viewer.js';
import { addDownloadRow, downloadBlob, rgba8ToPngBlob, setText } from './ui.js';

export type SceneSourceKind = 'procedural' | 'gltf-uv2' | 'gltf-unwrap' | 'file';

export interface StageTiming {
  /** The stage's message, without its percentage ("Plot direct lighting 34 %" → "Plot direct lighting"). */
  stage: string;
  /** Seconds since the bake started when the stage first reported. */
  at: number;
  /** Seconds this stage took (to the next stage's start, or to the end). */
  seconds: number;
}

interface SceneBuilt {
  scene: BakeScene;
  kind: SceneSourceKind;
  label: string;
  notes: string[];
}

interface LastBake {
  kind: SceneSourceKind;
  label: string;
  atlasSize: [number, number];
  atlasSlices: number;
  rayCount: number;
  probeRayCount: number;
  probeCount: number;
  warnings: string[];
  timings: StageTiming[];
  totalSeconds: number;
  scene: BakeScene;
  lightmap: ReadbackImage16F[];
  meshRects: MeshRect[];
  notes: string[];
}

/** "Plot direct lighting 34 %" → "Plot direct lighting"; "Denoising 50%" → "Denoising". */
export function stageName(message: string): string {
  return message.replace(/\s*\d+\s*%$/, '').trim();
}

/** Turn `onProgress` callbacks into per-stage durations (exported for the demo's tests). */
export class StageClock {
  private readonly t0: number;
  private readonly rows: StageTiming[] = [];
  private last: StageTiming | null = null;

  constructor(start = performance.now()) {
    this.t0 = start;
  }

  /** Record `message` at `now`; returns elapsed seconds since the bake started. */
  tick(message: string, now = performance.now()): number {
    const stage = stageName(message);
    const at = (now - this.t0) / 1000;
    if (this.last === null || this.last.stage !== stage) {
      if (this.last !== null) this.last.seconds = Math.max(0, at - this.last.at);
      this.last = { stage, at, seconds: 0 };
      this.rows.push(this.last);
    }
    return at;
  }

  /** Close the last stage; returns the rows and the total seconds. */
  finish(now = performance.now()): { timings: StageTiming[]; totalSeconds: number } {
    const totalSeconds = (now - this.t0) / 1000;
    if (this.last !== null) this.last.seconds = Math.max(0, totalSeconds - this.last.at);
    return { timings: this.rowCopies(), totalSeconds };
  }

  /** A snapshot (safe to keep after further ticks). */
  snapshot(now = performance.now()): StageTiming[] {
    const at = (now - this.t0) / 1000;
    return this.rowCopies().map((row, i, rows) => (i === rows.length - 1 && this.last !== null ? { ...row, seconds: Math.max(0, at - row.at) } : row));
  }

  private rowCopies(): StageTiming[] {
    return this.rows.map((row) => ({ ...row }));
  }
}

export class M6Controller {
  private device: GPUDevice | null = null;
  private lightmapper: Lightmapper | null = null;
  private unwrapWorker: UnwrapWorker | null = null;
  private cancelRequested = false;
  private running = false;
  private fileBytes: Uint8Array | null = null;
  private fileName = '';
  private fileUris = new Map<string, Uint8Array>();

  private viewer: Viewer | null = null;
  private viewerScene: ViewerScene | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private context: GPUCanvasContext | null = null;
  private depthTexture: GPUTexture | null = null;
  private depthView: GPUTextureView | null = null;
  private camera: OrbitCamera = { ...DEFAULT_ORBIT };
  private frame = 0;
  private lastBake: LastBake | null = null;
  private animateFrom = performance.now();

  /** The capability probe found a device: wire the card up. */
  attach(device: GPUDevice): void {
    this.device = device;
    this.canvas = document.getElementById('m6-canvas') as HTMLCanvasElement | null;
    this.context = this.canvas?.getContext('webgpu') ?? null;
    if (this.canvas === null || this.context === null) {
      setText('m6-status', '<span class="status-err">The viewer needs a WebGPU canvas this page could not create.</span>');
      return;
    }
    document.getElementById('run-m6')?.removeAttribute('disabled');
    setText('m6-status', 'Ready — click Bake.');
    this.wire();
    this.loop();
  }

  /* ---------------------------------------------------------------- */
  /* Scenes                                                            */
  /* ---------------------------------------------------------------- */

  private sourceKind(): SceneSourceKind {
    const value = (document.getElementById('m6-scene') as HTMLSelectElement | null)?.value;
    return value === 'gltf-uv2' || value === 'gltf-unwrap' || value === 'file' ? value : 'procedural';
  }

  private workerUnwrap(): UnwrapWorker {
    this.unwrapWorker ??= new UnwrapWorker();
    return this.unwrapWorker;
  }

  /** Build the selected scene (geometry, materials; the fixture's own lights and probes). */
  async buildScene(kind: SceneSourceKind): Promise<SceneBuilt> {
    if (kind === 'procedural') {
      return { scene: fixtureScene(), kind, label: 'Cornell box — procedural', notes: [] };
    }
    const fixture = fixtureScene();
    if (kind === 'file') {
      if (this.fileBytes === null) {
        throw new Error('no file loaded yet — pick a .glb or .gltf first');
      }
      const imported = await loadGltf(this.fileBytes, {
        staticLights: true,
        generateProbes: 'subdiv_8',
        unwrapForLightmap: (input) => this.workerUnwrap().unwrapForLightmap(input),
        loadUri: async (uri) => {
          const bytes = this.fileUris.get(uri) ?? this.fileUris.get(uri.split('/').pop() ?? uri);
          if (bytes === undefined) throw new Error(`the file references "${uri}", which was not selected with it`);
          return bytes;
        },
        texelSize: 0.2,
      });
      return {
        scene: imported.scene,
        kind,
        label: `“${this.fileName}”`,
        notes: [
          `${imported.meshCount} meshes, ${imported.lightCount} lights; ${imported.warnings.length} loader warning(s)`,
          ...imported.warnings.slice(0, 4),
        ],
      };
    }
    // The same Cornell box through glTF: geometry and materials from the
    // exporter, the fixture's own lights and probes, so the render is
    // directly comparable. (The lights travel the loader path in "your
    // file", where a document's KHR_lights_punctual lights are used.)
    const glb = sceneToGlb(fixture, { includeLights: false, includeUv2: kind === 'gltf-uv2' });
    const imported = await loadGltf(glb, {
      lightmapUv: kind === 'gltf-uv2' ? 'never' : 'auto',
      generateProbes: 'subdiv_8',
      unwrapForLightmap: (input) => this.workerUnwrap().unwrapForLightmap(input),
      // 50 texels per unit: the same density as the fixture's explicit
      // 256² charts on its 4–5 unit walls.
      texelSize: 0.02,
    });
    copyLights(fixture, imported.scene);
    imported.scene.generateProbes('subdiv_8');
    return {
      scene: imported.scene,
      kind,
      label: kind === 'gltf-uv2' ? 'Cornell box — glTF, TEXCOORD_1' : 'Cornell box — glTF, unwrapped at load',
      notes: [`${imported.meshCount} meshes from a ${(glb.byteLength / 1024).toFixed(1)} KiB GLB`, ...imported.warnings],
    };
  }

  /* ---------------------------------------------------------------- */
  /* Bake                                                              */
  /* ---------------------------------------------------------------- */

  private quality(): BakeQuality {
    const value = (document.getElementById('m6-quality') as HTMLSelectElement | null)?.value;
    return value !== undefined && value in QUALITY_RAY_COUNT ? (value as BakeQuality) : 'low';
  }

  private bounces(): number {
    const value = Number((document.getElementById('m6-bounces') as HTMLInputElement | null)?.value ?? 2);
    return Number.isInteger(value) && value >= 0 && value <= 16 ? value : 2;
  }

  private exposure(): number {
    return Number((document.getElementById('m6-exposure') as HTMLInputElement | null)?.value ?? 4);
  }

  private atlasMaxSize(): number {
    return Number((document.getElementById('m6-atlas') as HTMLSelectElement | null)?.value ?? 1024) || 1024;
  }

  private bias(): number {
    return Number((document.getElementById('m6-bias') as HTMLInputElement | null)?.value ?? 0.01) || 0.01;
  }

  private checked(id: string): boolean {
    return (document.getElementById(id) as HTMLInputElement | null)?.checked ?? false;
  }

  /** The Bake button's handler. */
  async run(): Promise<void> {
    if (this.running || this.device === null) return;
    const status = document.getElementById('m6-status');
    const progress = document.getElementById('m6-progress') as HTMLProgressElement | null;
    const button = document.getElementById('run-m6') as HTMLButtonElement | null;
    const cancel = document.getElementById('cancel-m6') as HTMLButtonElement | null;
    const timings = document.getElementById('m6-timings');
    this.running = true;
    this.cancelRequested = false;
    button?.setAttribute('disabled', 'true');
    cancel?.removeAttribute('disabled');
    if (timings) timings.textContent = '';
    if (progress !== null) progress.value = 0;
    this.stopViewer();

    try {
      setText('m6-status', 'Preparing the scene…');
      const built = await this.buildScene(this.sourceKind());
      const notes = document.createElement('p');
      notes.className = 'hint';
      notes.textContent = `${built.label} — ${built.notes.join(' · ')}`;
      if (timings) timings.append(notes);

      this.lightmapper ??= new Lightmapper({ device: this.device });
      const clock = new StageClock();
      const denoise = this.checked('m6-denoise') ? { strength: 1, range: 8 } : null;
      const result = await this.lightmapper.bake(built.scene, {
        quality: this.quality(),
        bounces: this.bounces(),
        denoise,
        atlasMaxSize: this.atlasMaxSize(),
        bias: this.bias(),
        bakeShadowmask: false,
        onProgress: (fraction, message) => {
          const elapsed = clock.tick(message);
          if (progress !== null) progress.value = fraction;
          setText('m6-status', `${message} — ${Math.round(fraction * 100)} % — ${elapsed.toFixed(1)} s`);
          return !this.cancelRequested;
        },
      });
      const { timings: rows, totalSeconds } = clock.finish();

      if (!result.ok) {
        setText(
          'm6-status',
          `<span class="status-err">Bake ${result.error === 'aborted' ? 'cancelled' : `failed: ${result.error}`}</span>${
            result.message !== undefined ? ` — ${result.message}` : ''
          }`,
        );
        return;
      }
      const probeCount = result.probes === null ? 0 : result.probes.positions.length / 3;
      this.lastBake = {
        kind: built.kind,
        label: built.label,
        atlasSize: result.atlasSize,
        atlasSlices: result.atlasSlices,
        rayCount: result.rayCount,
        probeRayCount: result.probeRayCount,
        probeCount,
        warnings: result.warnings,
        timings: rows,
        totalSeconds,
        scene: built.scene,
        lightmap: result.lightmaps,
        meshRects: result.meshRects,
        notes: built.notes,
      };
      this.viewerScene = viewerSceneFromBake(built.scene, result);
      this.createViewer(this.viewerScene);
      setText(
        'm6-status',
        `<span class="status-ok">Baked in ${totalSeconds.toFixed(1)} s.</span> ` +
          `Atlas ${result.atlasSize[0]}×${result.atlasSize[1]} × ${result.atlasSlices} slice(s), ` +
          `${result.rayCount} rays per texel, ${this.bounces()} bounce(s), ${probeCount} light probes × ${result.probeRayCount} rays.`,
      );
      if (result.warnings.length > 0) {
        for (const warning of result.warnings) {
          const note = document.createElement('p');
          note.className = 'hint status-warn';
          note.textContent = `Warning: ${warning}`;
          if (timings) timings.append(note);
        }
      }
      this.renderTimings(rows, totalSeconds);
      this.renderOutputs(result, built);
    } catch (error) {
      setText('m6-status', `<span class="status-err">Bake threw: ${error instanceof Error ? error.message : String(error)}</span>`);
      if (error instanceof Error) console.error(error);
    } finally {
      this.running = false;
      button?.removeAttribute('disabled');
      cancel?.setAttribute('disabled', 'true');
    }
  }

  private renderTimings(rows: StageTiming[], totalSeconds: number): void {
    const host = document.getElementById('m6-timings');
    if (host === null) return;
    const table = document.createElement('table');
    table.className = 'timings';
    for (const row of rows) {
      const tr = document.createElement('tr');
      const stage = document.createElement('td');
      stage.textContent = row.stage;
      const seconds = document.createElement('td');
      seconds.textContent = `${row.seconds.toFixed(2)} s`;
      tr.append(stage, seconds);
      table.append(tr);
    }
    const total = document.createElement('tr');
    total.className = 'total';
    const label = document.createElement('td');
    label.textContent = 'Total';
    const value = document.createElement('td');
    value.textContent = `${totalSeconds.toFixed(2)} s`;
    total.append(label, value);
    table.append(total);
    host.append(table);
  }

  private renderOutputs(result: Extract<LightmapperBakeResult, { ok: true }>, built: SceneBuilt): void {
    const host = document.getElementById('m6-output');
    if (host === null) return;
    host.textContent = '';
    const exposure = this.exposure();
    const rows: Array<{ label: string; save: () => Promise<void> }> = [];
    for (const [slice, lightmap] of result.lightmaps.entries()) {
      rows.push({
        label: `slice ${slice}: PNG (exposure ${exposure.toFixed(1)})`,
        save: async () => downloadBlob(await lightToPngBlob(lightmap, exposure), `m6-lightmap-slice${slice}.png`),
      });
      rows.push({
        label: `slice ${slice}: rgbah .bin`,
        save: async () => downloadBlob(new Blob([lightmap.data], { type: 'application/octet-stream' }), `m6-lightmap-slice${slice}.rgbah.bin`),
      });
    }
    if (result.probes !== null) {
      rows.push({
        label: 'light probes .bin (positions + SH9)',
        save: async () => {
          const positions = result.probes!.positions;
          const sh9 = result.probes!.sh9;
          const bytes = new Uint8Array(positions.byteLength + sh9.byteLength);
          bytes.set(new Uint8Array(positions.buffer), 0);
          bytes.set(new Uint8Array(sh9.buffer), positions.byteLength);
          downloadBlob(new Blob([bytes], { type: 'application/octet-stream' }), 'm6-probes.bin');
        },
      });
    }
    rows.push({
      label: 'the glTF this scene was exported as',
      save: async () => downloadBlob(new Blob([sceneToGlb(built.scene)], { type: 'model/gltf-binary' }), 'm6-scene.glb'),
    });
    rows.push({
      label: 'this view (PNG)',
      save: async () => {
        const image = await this.renderPixels();
        if (image === null) throw new Error('the viewer has nothing to render');
        downloadBlob(await rgba8ToPngBlob({ width: image.width, height: image.height, data: image.pixels }), 'm6-view.png');
      },
    });
    addDownloadRow(host, rows);

    const stats = document.createElement('p');
    stats.className = 'hint';
    stats.textContent =
      `Lit texels per slice: ${result.lightmaps.map((lm) => `${(litFraction(lm) * 100).toFixed(1)} %`).join(', ')}` +
      (this.lastBake === null ? '' : ` · ${this.lastBake.notes.join(' · ')}`);
    host.append(stats);

    // Lightmap slices, tone-mapped.
    const grid = document.createElement('div');
    grid.className = 'slice-row';
    for (const [slice, lightmap] of result.lightmaps.entries()) {
      const view = lightToPreview(lightmap, exposure);
      const block = document.createElement('div');
      block.className = 'slice-view';
      const caption = document.createElement('p');
      caption.textContent = `finished lightmap, slice ${slice} — 1 − e^(−x·${exposure.toFixed(1)})`;
      const canvas = document.createElement('canvas');
      canvas.width = 320;
      canvas.height = 320;
      const context = canvas.getContext('2d');
      if (context !== null) {
        const imageData = context.createImageData(view.width, view.height);
        imageData.data.set(view.data);
        context.putImageData(imageData, 0, 0);
      }
      block.append(caption, canvas);
      grid.append(block);
    }
    host.append(grid);
  }

  /* ---------------------------------------------------------------- */
  /* Viewer                                                            */
  /* ---------------------------------------------------------------- */

  private createViewer(scene: ViewerScene): void {
    if (this.device === null || this.context === null || this.canvas === null) return;
    this.viewer?.destroy();
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format, alphaMode: 'opaque' });
    this.viewer = Viewer.create(this.device, format, scene);
    // The depth buffer follows the canvas' drawing buffer.
    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      label: 'm6-viewer-depth',
      size: { width: this.canvas.width, height: this.canvas.height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();
    this.animateFrom = performance.now();
  }

  private stopViewer(): void {
    this.viewer?.destroy();
    this.viewer = null;
    this.viewerScene = null;
    this.depthTexture?.destroy();
    this.depthTexture = null;
    this.depthView = null;
  }

  private loop(): void {
    const tick = (): void => {
      this.frame = requestAnimationFrame(tick);
      this.draw();
    };
    cancelAnimationFrame(this.frame);
    tick();
  }

  /**
   * The dynamic sphere's place: a circle above the floor, clear of both
   * boxes, starting (and resting, with the animation off) at (0, 0.55, 0.65)
   * — the point the analytic self-check projects it to.
   */
  private spherePosition(now = performance.now()): [number, number, number] {
    const t = this.checked('m6-animate') ? (now - this.animateFrom) / 1000 : 0;
    const angle = t * 0.45;
    return [0.45 * Math.sin(angle), 0.55, 0.2 + 0.45 * Math.cos(angle)];
  }

  private draw(): void {
    if (this.viewer === null || this.context === null || this.canvas === null || this.depthView === null) return;
    const mode = (document.getElementById('m6-view-mode') as HTMLSelectElement | null)?.value ?? 'lit';
    this.viewer.setDynamicObject({ position: this.spherePosition(), radius: 0.3, baseColor: [0.86, 0.86, 0.86] });
    const options: ViewerFrameOptions = {
      camera: this.camera,
      exposure: this.exposure(),
      dynamic: mode === 'lit' || mode === 'probes',
      showStatic: mode !== 'probes',
      unlit: mode === 'albedo',
      showProbes: this.checked('m6-show-probes'),
    };
    try {
      this.viewer.render(
        {
          width: this.canvas.width,
          height: this.canvas.height,
          colorView: this.context.getCurrentTexture().createView(),
          depthView: this.depthView,
        },
        options,
      );
    } catch (error) {
      console.error('viewer frame failed', error);
    }
  }

  /** Render the current view offscreen (rgba8unorm) and read it back — the self-check's window into the viewer. */
  async renderPixels(options: { width?: number; height?: number; frame?: ViewerFrameOptions } = {}): Promise<{ width: number; height: number; pixels: Uint8Array<ArrayBuffer> } | null> {
    if (this.device === null || this.viewerScene === null) return null;
    const width = options.width ?? 960;
    const height = options.height ?? 540;
    const viewer = Viewer.create(this.device, 'rgba8unorm', this.viewerScene);
    const target = createOffscreenTarget(this.device, width, height);
    try {
      viewer.setDynamicObject({ position: this.spherePosition(), radius: 0.3, baseColor: [0.86, 0.86, 0.86] });
      viewer.render(target.target, { camera: this.camera, exposure: this.exposure(), ...options.frame });
      const pixels = await readOffscreen(this.device, target);
      return { width, height, pixels };
    } finally {
      viewer.destroy();
      target.color.destroy();
      target.depth.destroy();
    }
  }

  /* ---------------------------------------------------------------- */
  /* Input                                                             */
  /* ---------------------------------------------------------------- */

  private wire(): void {
    const button = document.getElementById('run-m6') as HTMLButtonElement | null;
    button?.addEventListener('click', () => void this.run());
    document.getElementById('cancel-m6')?.addEventListener('click', () => {
      this.cancelRequested = true;
      setText('m6-status', 'Cancelling at the next region or ray-chunk boundary…');
    });
    const sync = (id: string): void => {
      const input = document.getElementById(id) as HTMLInputElement | null;
      const out = document.getElementById(`${id}-out`);
      if (input !== null && out !== null) out.textContent = Number(input.value).toFixed(input.step === '1' ? 0 : 2);
    };
    for (const id of ['m6-bounces', 'm6-exposure', 'm6-bias']) {
      sync(id);
      document.getElementById(id)?.addEventListener('input', () => sync(id));
    }

    const canvas = document.getElementById('m6-canvas') as HTMLCanvasElement | null;
    if (canvas !== null) {
      let dragging = false;
      let lastX = 0;
      let lastY = 0;
      canvas.addEventListener('pointerdown', (event) => {
        dragging = true;
        lastX = event.clientX;
        lastY = event.clientY;
        canvas.setPointerCapture(event.pointerId);
      });
      canvas.addEventListener('pointermove', (event) => {
        if (!dragging) return;
        this.camera = orbitBy(this.camera, -(event.clientX - lastX) * 0.006, (event.clientY - lastY) * 0.006, 0);
        lastX = event.clientX;
        lastY = event.clientY;
      });
      const end = (): void => {
        dragging = false;
      };
      canvas.addEventListener('pointerup', end);
      canvas.addEventListener('pointercancel', end);
      canvas.addEventListener(
        'wheel',
        (event) => {
          event.preventDefault();
          this.camera = orbitBy(this.camera, 0, 0, event.deltaY * 0.0012);
        },
        { passive: false },
      );
      canvas.addEventListener('dblclick', () => {
        this.camera = { ...DEFAULT_ORBIT };
      });
    }

    const file = document.getElementById('m6-file') as HTMLInputElement | null;
    file?.addEventListener('change', () => {
      void this.loadFiles(file.files);
    });
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    select?.addEventListener('change', () => {
      if (select.value === 'file' && this.fileBytes === null) {
        file?.click();
      }
    });
  }

  /** Read the picked files: one .glb/.gltf plus the external files it references (same selection). */
  private async loadFiles(files: FileList | null): Promise<void> {
    if (files === null || files.length === 0) return;
    this.fileUris.clear();
    let main: File | null = null;
    for (const file of Array.from(files)) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (main === null && /\.(glb|gltf)$/i.test(file.name)) {
        main = file;
        this.fileBytes = bytes;
      } else {
        this.fileUris.set(file.name, bytes);
        // Paths inside a .gltf are relative; accept the bare name too.
        this.fileUris.set(`./${file.name}`, bytes);
      }
    }
    if (main === null) {
      setText('m6-status', '<span class="status-err">Pick a .glb or .gltf file (plus any files it references).</span>');
      return;
    }
    this.fileName = main.name;
    setText('m6-status', `Loaded “${main.name}” — click Bake.`);
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    if (select !== null) select.value = 'file';
  }

  /* ---------------------------------------------------------------- */
  /* The self-check's handles                                          */
  /* ---------------------------------------------------------------- */

  /** What the last bake was, without the readbacks. */
  summary(): Omit<LastBake, 'scene' | 'lightmap' | 'meshRects'> | null {
    if (this.lastBake === null) return null;
    const { scene: _s, lightmap: _l, meshRects: _m, ...rest } = this.lastBake;
    void _s;
    void _l;
    void _m;
    return rest;
  }

  /** The scene of the last bake (for the analytic check's round-trip comparisons). */
  lastScene(): BakeScene | null {
    return this.lastBake?.scene ?? null;
  }

  lastMeshRects(): MeshRect[] | null {
    return this.lastBake?.meshRects ?? null;
  }

  lastLightmap(): ReadbackImage16F[] | null {
    return this.lastBake?.lightmap ?? null;
  }

  cameraState(): OrbitCamera {
    return { ...this.camera };
  }
}

/** The page's M6 card controller (one per page; `main.ts` attaches the probe's device to it). */
export const m6 = new M6Controller();

/** Fraction of texels with alpha ≥ 0.5 (a lit texel, DESIGN §6). */
export function litFraction(image: ReadbackImage16F): number {
  let lit = 0;
  for (let i = 3; i < image.data.length; i += 4) {
    if (f16ToF32(image.data[i]!) >= 0.5) lit++;
  }
  return image.data.length > 0 ? lit / (image.data.length / 4) : 0;
}

/** Re-exported so the self-check can project world points (the dynamic sphere) into the viewer's image. */
export { orbitView, projectToPixel };
