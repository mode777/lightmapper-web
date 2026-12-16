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
import { loadGltf, parseRadianceHdr } from '@lightmapper/io';
import { UnwrapWorker } from '@lightmapper/unwrap';
import { copyLights, sceneToGlb } from './gltf-export.js';
import { fixtureScene } from './fixture.js';
import {
  SHOWCASE_SCENES,
  finishSuzanneHdriScene,
  sponzaScene,
  type DynamicSpec,
  type FloatPanorama,
  type ShowcaseSceneInfo,
  type ShowcaseSceneKind,
} from './showcase/scenes.js';
import { panoramaPreviewDataUrl, sceneEnvironmentPanorama } from './showcase/backdrop.js';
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

export type SceneSourceKind = ShowcaseSceneKind;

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
  /** Metadata for our showcase presets; null for uploaded/files and glTF round-trip variants. */
  info: ShowcaseSceneInfo | null;
  camera: OrbitCamera;
  dynamic: DynamicSpec;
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
  private selectedKind: SceneSourceKind = 'procedural';
  private currentDynamic: DynamicSpec = SHOWCASE_SCENES.procedural.dynamic;
  private hdrPromise: Promise<FloatPanorama> | null = null;
  private suzannePromise: Promise<{ scene: BakeScene; notes: string[] }> | null = null;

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
    this.wire();
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    const initial = this.validKind(select?.value) ? (select!.value as SceneSourceKind) : 'procedural';
    this.selectScene(initial, { applyDefaults: false, updateStatus: false });
    setText('m6-status', `Ready — click Bake to light ${this.sceneLabel(initial)}.`);
    this.loop();
  }

  private validKind(value: unknown): value is SceneSourceKind {
    return (
      value === 'procedural' ||
      value === 'sponza' ||
      value === 'suzanne-hdri' ||
      value === 'file' ||
      value === 'gltf-uv2' ||
      value === 'gltf-unwrap'
    );
  }

  private infoFor(kind: SceneSourceKind): ShowcaseSceneInfo | null {
    if (kind === 'procedural' || kind === 'sponza' || kind === 'suzanne-hdri') return SHOWCASE_SCENES[kind];
    return null;
  }

  private sceneLabel(kind: SceneSourceKind): string {
    const info = this.infoFor(kind);
    if (info !== null) return info.title;
    if (kind === 'file') return 'your glTF scene';
    return kind === 'gltf-uv2' ? 'the glTF Cornell box (TEXCOORD_1)' : 'the glTF Cornell box (unwrapped)';
  }

  /* ---------------------------------------------------------------- */
  /* Scenes                                                            */
  /* ---------------------------------------------------------------- */

  private sourceKind(): SceneSourceKind {
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    return this.validKind(select?.value) ? (select!.value as SceneSourceKind) : this.selectedKind;
  }

  private workerUnwrap(): UnwrapWorker {
    this.unwrapWorker ??= new UnwrapWorker();
    return this.unwrapWorker;
  }

  /** Fetch + decode the showcase HDRI once (floats, equirect, linear RGB). */
  private loadHdri(): Promise<FloatPanorama> {
    if (this.hdrPromise === null) {
      const promise = (async () => {
        const response = await fetch(new URL('hdri/studio_small_08_1k.hdr', document.baseURI));
        if (!response.ok) throw new Error(`fetching the HDRI panorama failed (${response.status} ${response.statusText})`);
        const hdr = parseRadianceHdr(new Uint8Array(await response.arrayBuffer()));
        return { width: hdr.width, height: hdr.height, data: hdr.data };
      })();
      this.hdrPromise = promise.catch((error: unknown) => {
        this.hdrPromise = null;
        throw error;
      });
    }
    return this.hdrPromise;
  }

  /** Load the Khronos Suzanne glTF + HDRI studio environment once and finish the scene. */
  private loadSuzanneHdri(): Promise<{ scene: BakeScene; notes: string[] }> {
    if (this.suzannePromise === null) {
      const promise = (async () => {
        const hdr = await this.loadHdri();
        const base = new URL('models/suzanne/', document.baseURI);
        const response = await fetch(new URL('Suzanne.gltf', base));
        if (!response.ok) throw new Error(`fetching Suzanne.gltf failed (${response.status} ${response.statusText})`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        const imported = await loadGltf(bytes, {
          lightmapUv: 'auto',
          texelSize: 0.02,
          loadUri: async (uri) => {
            const res = await fetch(new URL(uri, base));
            if (!res.ok) throw new Error(`fetching ${uri} failed (${res.status} ${res.statusText})`);
            return new Uint8Array(await res.arrayBuffer());
          },
          unwrapForLightmap: (input) => this.workerUnwrap().unwrapForLightmap(input),
        });
        const scene = finishSuzanneHdriScene(imported.scene, hdr);
        const warnings = imported.warnings.length > 0 ? ` (${imported.warnings.length} loader warning(s))` : '';
        return {
          scene,
          notes: [
            `Khronos Suzanne glTF${warnings} — unwrapped by xatlas in the worker`,
            `HDRI studio_small_08_1k.hdr ${hdr.width}×${hdr.height} — environment-only lighting`,
          ],
        };
      })();
      this.suzannePromise = promise.catch((error: unknown) => {
        this.suzannePromise = null;
        throw error;
      });
    }
    return this.suzannePromise;
  }

  /** A reasonable probe-sphere orbit for an uploaded glTF scene. */
  private dynamicForScene(scene: BakeScene): DynamicSpec {
    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;
    for (const mesh of scene.resolveMeshes()) {
      for (let i = 0; i < mesh.positions.length; i += 3) {
        const x = mesh.positions[i]!;
        const y = mesh.positions[i + 1]!;
        const z = mesh.positions[i + 2]!;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (z < minZ) minZ = z;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (z > maxZ) maxZ = z;
      }
    }
    if (!Number.isFinite(minX)) return SHOWCASE_SCENES.procedural.dynamic;
    const cx = (minX + maxX) / 2;
    const cz = (minZ + maxZ) / 2;
    const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.5);
    const radius = Math.min(0.5, Math.max(0.12, extent * 0.035));
    return {
      center: [cx, minY + radius, cz],
      orbitX: Math.max(radius * 2, extent * 0.28),
      orbitZ: Math.max(radius * 2, extent * 0.28),
      radius,
      baseColor: [0.86, 0.86, 0.86],
    };
  }

  /** Build the selected scene (geometry, materials, lights, environment, probes). */
  async buildScene(kind: SceneSourceKind): Promise<SceneBuilt> {
    const info = this.infoFor(kind);
    const camera = info?.camera ?? { ...DEFAULT_ORBIT };
    const dynamic = info?.dynamic ?? SHOWCASE_SCENES.procedural.dynamic;

    if (kind === 'procedural') {
      return {
        scene: fixtureScene(),
        kind,
        label: 'Cornell box — procedural',
        notes: ['6 walls · 2 boxes · emissive ceiling lamp · omni + directional light'],
        info,
        camera,
        dynamic,
      };
    }
    if (kind === 'sponza') {
      const scene = sponzaScene();
      return {
        scene,
        kind,
        label: 'Sponza-inspired atrium',
        notes: [`${scene.meshes.length} meshes · ${scene.lights.length} sun + procedural sky environment`],
        info,
        camera,
        dynamic,
      };
    }
    if (kind === 'suzanne-hdri') {
      const { scene, notes } = await this.loadSuzanneHdri();
      return { scene, kind, label: 'Suzanne — HDRI studio', notes, info, camera, dynamic };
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
        info: null,
        camera: { ...DEFAULT_ORBIT },
        dynamic: this.dynamicForScene(imported.scene),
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
      info: SHOWCASE_SCENES.procedural,
      camera: { ...DEFAULT_ORBIT },
      dynamic: SHOWCASE_SCENES.procedural.dynamic,
    };
  }

  /** Update the scene cards/info panel and (optionally) reset the bake controls to the scene's defaults. */
  selectScene(kind: SceneSourceKind, options: { applyDefaults?: boolean; updateStatus?: boolean } = {}): void {
    this.selectedKind = kind;
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    if (select !== null && select.value !== kind) select.value = kind;
    const info = this.infoFor(kind);
    for (const card of Array.from(document.querySelectorAll<HTMLElement>('.scene-card[data-scene]'))) {
      const active = card.dataset.scene === kind;
      card.classList.toggle('is-active', active);
      if (card.tagName === 'BUTTON') card.setAttribute('aria-pressed', String(active));
      else card.setAttribute('aria-current', active ? 'true' : 'false');
    }
    const title = document.getElementById('scene-info-title');
    const tag = document.getElementById('scene-info-tag');
    const description = document.getElementById('scene-info-description');
    const notes = document.getElementById('scene-info-notes');
    if (title !== null) title.textContent = info?.title ?? (kind === 'file' ? 'Your glTF scene' : 'Cornell box — glTF');
    if (tag !== null) tag.textContent = info?.tag ?? (kind === 'file' ? 'Custom' : 'glTF');
    if (description !== null) {
      description.textContent =
        info?.description ??
        (kind === 'file'
          ? 'Drop in any .glb or .gltf (with its referenced files) and bake it with Godot’s import conventions.'
          : 'The Cornell box loaded through the glTF round trip — same geometry and lighting, through the glTF importer.');
    }
    if (notes !== null) {
      notes.textContent =
        kind === 'suzanne-hdri'
          ? 'HDRI environment-only lighting — keep at least 1 bounce. Assets: Khronos Suzanne (CC0) + Poly Haven Studio Small 08 (CC0).'
          : kind === 'sponza'
            ? 'Warm sun + procedural sky environment.'
            : '';
    }
    const bouncesInput = document.getElementById('m6-bounces') as HTMLInputElement | null;
    if (bouncesInput !== null) {
      const minBounces = info?.minBounces ?? 0;
      bouncesInput.min = String(minBounces);
      if (Number(bouncesInput.value) < minBounces) {
        bouncesInput.value = String(minBounces);
        const out = document.getElementById('m6-bounces-out');
        if (out !== null) out.textContent = String(minBounces);
      }
    }
    if (info !== null && options.applyDefaults !== false) this.applySceneDefaults(info);
    if (info !== null) {
      this.camera = { ...info.camera };
      this.currentDynamic = { ...info.dynamic };
    } else {
      this.camera = { ...DEFAULT_ORBIT };
      this.currentDynamic = { ...SHOWCASE_SCENES.procedural.dynamic };
    }
    this.clearBackdrop();
    if (options.updateStatus !== false) {
      setText('m6-status', `Ready — click Bake to light ${info?.title ?? (kind === 'file' ? 'your glTF scene' : 'the glTF scene')}.`);
    }
  }

  private applySceneDefaults(info: ShowcaseSceneInfo): void {
    const setSelect = (id: string, value: string): void => {
      const select = document.getElementById(id) as HTMLSelectElement | null;
      if (select !== null) select.value = value;
    };
    const setRange = (id: string, value: number, min?: number): void => {
      const input = document.getElementById(id) as HTMLInputElement | null;
      if (input === null) return;
      if (min !== undefined) input.min = String(min);
      input.value = String(value);
      const out = document.getElementById(`${id}-out`);
      if (out !== null) out.textContent = value.toFixed(input.step === '1' ? 0 : 2);
      if (id === 'm6-bounces') input.value = String(value);
    };
    setSelect('m6-quality', info.defaults.quality);
    setSelect('m6-atlas', String(info.defaults.atlasMaxSize));
    const bounces = document.getElementById('m6-bounces') as HTMLInputElement | null;
    if (bounces !== null) bounces.min = String(info.minBounces ?? 0);
    setRange('m6-bounces', info.defaults.bounces, info.minBounces ?? 0);
    setRange('m6-bias', info.defaults.bias);
    setRange('m6-exposure', info.defaults.exposure);
    const denoise = document.getElementById('m6-denoise') as HTMLInputElement | null;
    if (denoise !== null) denoise.checked = info.defaults.denoise;
  }

  private clearBackdrop(): void {
    const canvas = document.getElementById('m6-canvas') as HTMLCanvasElement | null;
    if (canvas !== null) {
      canvas.style.backgroundImage = '';
    }
  }

  /** Show a tone-mapped preview of the scene's environment panorama behind the transparent canvas. */
  private updateBackdrop(scene: BakeScene): void {
    const canvas = document.getElementById('m6-canvas') as HTMLCanvasElement | null;
    if (canvas === null) return;
    const panorama = sceneEnvironmentPanorama(scene);
    const url = panorama === null ? null : panoramaPreviewDataUrl(panorama, 1);
    canvas.style.backgroundImage = url === null ? '' : `url(${url})`;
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
      const sceneNotes = document.getElementById('scene-info-notes');
      if (sceneNotes !== null && built.notes.length > 0) sceneNotes.textContent = built.notes.join(' · ');

      if (this.lastBake === null || this.lastBake.kind !== built.kind) {
        this.camera = { ...built.camera };
      }
      this.currentDynamic = { ...built.dynamic };
      this.updateBackdrop(built.scene);

      const bounces = Math.max(built.info?.minBounces ?? 0, this.bounces());
      this.lightmapper ??= new Lightmapper({ device: this.device });
      const clock = new StageClock();
      const denoise = this.checked('m6-denoise') ? { strength: 1, range: 8 } : null;
      const result = await this.lightmapper.bake(built.scene, {
        quality: this.quality(),
        bounces,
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
          `${result.rayCount} rays per texel, ${bounces} bounce(s), ${probeCount} light probes × ${result.probeRayCount} rays.`,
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
    this.context.configure({ device: this.device, format, alphaMode: 'premultiplied' });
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
    const d = this.currentDynamic;
    return [d.center[0] + d.orbitX * Math.sin(angle), d.center[1], d.center[2] + d.orbitZ * Math.cos(angle)];
  }

  private draw(): void {
    if (this.viewer === null || this.context === null || this.canvas === null || this.depthView === null) return;
    const mode = (document.getElementById('m6-view-mode') as HTMLSelectElement | null)?.value ?? 'lit';
    this.viewer.setDynamicObject({
      position: this.spherePosition(),
      radius: this.currentDynamic.radius,
      baseColor: this.currentDynamic.baseColor,
    });
    const options: ViewerFrameOptions = {
      camera: this.camera,
      exposure: this.exposure(),
      dynamic: mode === 'lit' || mode === 'probes',
      showStatic: mode !== 'probes',
      unlit: mode === 'albedo',
      showProbes: this.checked('m6-show-probes'),
      transparent: true,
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
      viewer.setDynamicObject({
        position: this.spherePosition(),
        radius: this.currentDynamic.radius,
        baseColor: this.currentDynamic.baseColor,
      });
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
      // Pointer events: one pointer orbits, two pointers pinch-zoom (mobile friendly).
      const pointers = new Map<number, { x: number; y: number }>();
      let lastX = 0;
      let lastY = 0;
      let pinchDistance = 0;
      const distanceBetween = (): number => {
        const values = Array.from(pointers.values());
        if (values.length < 2) return 0;
        return Math.hypot(values[0]!.x - values[1]!.x, values[0]!.y - values[1]!.y);
      };
      canvas.addEventListener('pointerdown', (event) => {
        canvas.setPointerCapture(event.pointerId);
        pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
        if (pointers.size === 1) {
          lastX = event.clientX;
          lastY = event.clientY;
        } else if (pointers.size === 2) {
          pinchDistance = distanceBetween();
        }
      });
      canvas.addEventListener('pointermove', (event) => {
        const current = pointers.get(event.pointerId);
        if (current === undefined) return;
        current.x = event.clientX;
        current.y = event.clientY;
        if (pointers.size === 1) {
          this.camera = orbitBy(this.camera, -(event.clientX - lastX) * 0.006, (event.clientY - lastY) * 0.006, 0);
          lastX = event.clientX;
          lastY = event.clientY;
        } else if (pointers.size === 2) {
          const next = distanceBetween();
          if (pinchDistance > 0 && next > 0) {
            // Spreading fingers (next > prev) zooms in (negative wheel).
            this.camera = orbitBy(this.camera, 0, 0, Math.log(pinchDistance / next) * 1.6);
          }
          pinchDistance = next;
          const first = Array.from(pointers.values())[0]!;
          lastX = first.x;
          lastY = first.y;
        }
      });
      const end = (event: PointerEvent): void => {
        pointers.delete(event.pointerId);
        if (pointers.size === 1) {
          const remaining = Array.from(pointers.values())[0]!;
          lastX = remaining.x;
          lastY = remaining.y;
        } else if (pointers.size < 2) {
          pinchDistance = 0;
        }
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
        const info = this.infoFor(this.selectedKind);
        this.camera = { ...(info?.camera ?? DEFAULT_ORBIT) };
      });
    }

    const file = document.getElementById('m6-file') as HTMLInputElement | null;
    file?.addEventListener('change', () => {
      void this.loadFiles(file.files);
    });
    for (const card of Array.from(document.querySelectorAll<HTMLButtonElement>('button.scene-card[data-scene]'))) {
      card.addEventListener('click', () => {
        const kind = card.dataset.scene;
        if (this.validKind(kind)) this.selectScene(kind);
      });
    }
    const select = document.getElementById('m6-scene') as HTMLSelectElement | null;
    select?.addEventListener('change', () => {
      if (select.value === 'file' && this.fileBytes === null) {
        file?.click();
        return;
      }
      if (this.validKind(select.value)) this.selectScene(select.value);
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
    this.selectScene('file', { applyDefaults: false, updateStatus: false });
    setText('m6-status', `Loaded “${main.name}” — click Bake to light it.`);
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
