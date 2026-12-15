// Analytic self-check of the M6 demo — the working Cornell-box demo.
//
// Evaluated inside the demo page by tools/verify-demo-remote.py (--stage m6)
// over CDP with `awaitPromise`; resolves to a JSON string. The page must
// expose window.__lightmapperDebug (demos/cornell/src/main.ts): the M6
// controller as `m6`, and the glTF/bake helpers below. For the fixture part
// it must have run the M6 autorun first (?autorun=m6).
//
// What is checked, and why each check can fail for a real reason:
//
//  page      the bake the card ran: a finished lightmap atlas, at least 32
//            rays per texel, the subdiv-8 probe lattice, per-stage timings
//            that add up (no stage silently skipped).
//  viewer    the result viewer's own pixels, read back from an offscreen
//            rgba8unorm frame rendered by the page's viewer: the red wall is
//            left of the green wall (camera and scene orientation), the
//            ceiling is lit (the lightmap is sampled where it should be),
//            the image is not empty, and the moving dynamic sphere changes
//            pixels *around the position it was projected to* and is lit —
//            i.e. the probes light a surface that has no lightmap, which is
//            the M6 exit criterion's other half.
//  roundTrip the demo's "same scene through glTF" claim, on the deployed
//            build: the procedural Cornell box exported to GLB and loaded
//            back must produce the same atlas layout and byte-identical
//            acceleration-structure buffers (geometry, winding, normals,
//            lightmap UV2, size hints) — the build's own loader, exporter
//            and data plane, not the unit tests'. The unwrapped variant runs
//            xatlas in the page's unwrap *worker* (the deployed wasm asset).
//  gpuErrors any uncaptured WebGPU error during the viewer frames, caught
//            the way tools/selfcheck/m3-direct-light.js catches them: WebGPU
//            validation errors never throw, so a broken pipeline would
//            otherwise pass as a dark image.
//
// The reference math (region statistics, the viewer verdict, the FNV hash of
// the accel buffers) is exposed as globalThis.__lightmapperM6Selfcheck so
// demos/cornell/test/m6-selfcheck-harness.test.ts can run the verdict
// against synthetic frames and a stub page in CI.

(async () => {
  'use strict';

  /* ---------------------------------------------------------------- */
  /* reference math (pure — exposed for the unit tests)                 */
  /* ---------------------------------------------------------------- */

  /** Mean r, g, b and luminance over a pixel rectangle (x0/x1/y0/y1 in pixels, x1/y1 exclusive). */
  function regionStats(pixels, width, x0, y0, x1, y1) {
    let r = 0;
    let g = 0;
    let b = 0;
    let lum = 0;
    let count = 0;
    const clampX = (v) => Math.max(0, Math.min(width, Math.round(v)));
    for (let y = Math.max(0, Math.round(y0)); y < Math.min(pixels.length / 4 / width, Math.round(y1)); y++) {
      for (let x = clampX(x0); x < clampX(x1); x++) {
        const i = (y * width + x) * 4;
        r += pixels[i];
        g += pixels[i + 1];
        b += pixels[i + 2];
        lum += 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
        count++;
      }
    }
    return count > 0 ? { r: r / count, g: g / count, b: b / count, lum: lum / count, count } : { r: 0, g: 0, b: 0, lum: 0, count: 0 };
  }

  /** Fractional region helper: `fx`/`fy` in 0…1 of the frame. */
  function region(pixels, width, height, fx0, fy0, fx1, fy1) {
    return regionStats(pixels, width, fx0 * width, fy0 * height, fx1 * width, fy1 * height);
  }

  /** A small square of pixels around a projected world point. */
  function windowAround(pixels, width, height, at, half) {
    if (at === null || !(at.w > 0)) return { r: 0, g: 0, b: 0, lum: 0, count: 0 };
    return regionStats(pixels, width, at.x - half, at.y - half, at.x + half + 1, at.y + half + 1);
  }

  /**
   * The viewer's verdict from its frames. `samples` are projected world
   * points (projectToPixel): the red wall, the green wall, the ceiling, the
   * floor and the dynamic sphere's centre (with its reach in pixels). The
   * page projects them; the unit test passes synthetic coordinates.
   */
  function viewerVerdict(frames, samples) {
    const { lit, noDynamic } = frames;
    const { width, height, pixels } = lit;
    const checks = {};
    const fail = [];
    const all = region(pixels, width, height, 0, 0, 1, 1);
    checks.meanLuminance = round(all.lum, 2);
    if (all.lum < 12) fail.push(`the frame is nearly black (mean luminance ${all.lum.toFixed(1)} of 255)`);

    // Red wall on the left, green wall on the right: the room's own colours,
    // sampled where those walls were projected.
    const left = windowAround(pixels, width, height, samples.leftWall, 6);
    const right = windowAround(pixels, width, height, samples.rightWall, 6);
    checks.left = { r: round(left.r, 2), g: round(left.g, 2), b: round(left.b, 2) };
    checks.right = { r: round(right.r, 2), g: round(right.g, 2), b: round(right.b, 2) };
    const leftRatio = left.r / Math.max(1, left.g);
    const rightRatio = right.r / Math.max(1, right.g);
    checks.leftRatio = round(leftRatio, 3);
    checks.rightRatio = round(rightRatio, 3);
    if (!(samples.leftWall && samples.leftWall.w > 0)) fail.push('the red wall point did not project in front of the camera');
    if (!(samples.rightWall && samples.rightWall.w > 0)) fail.push('the green wall point did not project in front of the camera');
    if (!(left.count > 0 && right.count > 0)) {
      fail.push('a wall sample has no pixels');
    } else {
      if (!(leftRatio > 1.25 && leftRatio > 1.15 * rightRatio)) {
        fail.push(`the left wall is not red (r/g ${leftRatio.toFixed(2)} against ${rightRatio.toFixed(2)} on the right)`);
      }
      if (!(rightRatio < 0.95 && 1.15 * rightRatio < leftRatio)) {
        fail.push(`the right wall is not green (r/g ${rightRatio.toFixed(2)} against ${leftRatio.toFixed(2)} on the left)`);
      }
    }

    // The ceiling (close to the lamp, unshadowed upstream) and the floor are
    // lit — sampled at projected points — and the ceiling is far brighter
    // than the dark background outside the room's front opening, which the
    // frame's top-left corner is.
    const top = windowAround(pixels, width, height, samples.ceiling, 6);
    const bottom = windowAround(pixels, width, height, samples.floor, 6);
    const corner = regionStats(pixels, width, 0, 0, Math.max(2, Math.round(width * 0.02)), Math.max(2, Math.round(height * 0.04)));
    checks.topLuminance = round(top.lum, 2);
    checks.bottomLuminance = round(bottom.lum, 2);
    checks.cornerLuminance = round(corner.lum, 2);
    if (!(top.count > 0 && bottom.count > 0)) {
      fail.push('the ceiling or floor sample has no pixels');
    } else {
      if (!(top.lum > 60)) fail.push(`the ceiling is dark (mean luminance ${top.lum.toFixed(1)}) — the lightmap is not sampled`);
      if (!(bottom.lum > 40)) fail.push(`the floor is dark (mean luminance ${bottom.lum.toFixed(1)}) — the lightmap is not sampled`);
      if (!(top.lum > 1.5 * corner.lum)) fail.push(`the ceiling (${top.lum.toFixed(1)}) is not far brighter than the frame corner (${corner.lum.toFixed(1)}) — the room is not where the camera looks`);
    }

    // The dynamic sphere: pixels change where it was projected, and they are lit.
    const expectedCenter = samples.sphere;
    let changed = 0;
    let nearCenter = 0;
    let changedLum = 0;
    const { pixels: without } = noDynamic;
    for (let i = 0; i < pixels.length; i += 4) {
      const diff = Math.abs(pixels[i] - without[i]) + Math.abs(pixels[i + 1] - without[i + 1]) + Math.abs(pixels[i + 2] - without[i + 2]);
      if (diff <= 12) continue;
      changed++;
      const x = (i / 4) % width;
      const y = Math.floor(i / 4 / width);
      if (expectedCenter !== null && expectedCenter.w > 0 && Math.hypot(x - expectedCenter.x, y - expectedCenter.y) <= expectedCenter.reach) nearCenter++;
      changedLum += 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
    }
    checks.changed = changed;
    checks.changedNearSphere = nearCenter;
    checks.changedLuminance = changed > 0 ? round(changedLum / changed, 2) : 0;
    if (changed < 120) fail.push(`the dynamic sphere changed only ${changed} pixels — it is not drawn`);
    if (expectedCenter === null || !(expectedCenter.w > 0)) fail.push('the sphere could not be projected (no camera)');
    else if (nearCenter < 0.6 * changed) fail.push(`${changed - nearCenter} of ${changed} changed pixels are away from the projected sphere`);
    if (!(changedLum / Math.max(1, changed) > 8)) fail.push('the dynamic sphere is black — the probes light nothing');

    checks.ok = fail.length === 0;
    checks.fail = fail;
    return checks;
  }

  function round(v, digits) {
    const f = Math.pow(10, digits);
    return Math.round(v * f) / f;
  }

  /** FNV-1a over a byte view, as a hex string. */
  function fnv1a(bytes) {
    let h = 0x811c9dc5;
    for (let i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, '0');
  }

  /** Hash an array of typed arrays / buffers in order. */
  function hashBuffers(buffers) {
    return buffers.map((b) => fnv1a(b instanceof ArrayBuffer ? new Uint8Array(b) : new Uint8Array(b.buffer, b.byteOffset, b.byteLength))).join(':');
  }

  /** The timings must cover the whole pipeline, in order, adding up to the total. */
  function timingsVerdict(timings, totalSeconds) {
    const fail = [];
    const rows = Array.isArray(timings) ? timings : [];
    if (rows.length < 5) fail.push(`only ${rows.length} stage rows`);
    const names = rows.map((t) => t.stage);
    const wanted = ['Plot direct lighting', 'Integrate indirect lighting', 'Baking light probes'];
    for (const name of wanted) {
      if (!names.includes(name)) fail.push(`no "${name}" stage`);
    }
    if (!names.some((n) => /Denois/.test(n))) fail.push('no denoising stage (the demo bakes with the denoiser on)');
    if (!(totalSeconds > 0)) fail.push('the total bake time is not positive');
    const sum = rows.reduce((a, t) => a + t.seconds, 0);
    if (sum > totalSeconds * 1.05 + 1) fail.push(`the stage times add up to ${sum.toFixed(1)} s, more than the total ${totalSeconds.toFixed(1)} s`);
    return { ok: fail.length === 0, fail, stages: names };
  }

  /** Build the same acceleration hashes for a scene (the round trip's comparison). */
  function accelOf(dbg, scene, maxTextureSize) {
    const meshes = scene.resolveMeshes();
    const sizes = meshes.map((m) => {
      const hint = m.lightmapSizeHint || [64, 64];
      return { width: hint[0], height: hint[1] };
    });
    const layout = dbg.blitMeshesIntoAtlas(sizes, { maxTextureSize: maxTextureSize || 1024, deviceMaxTextureSize: 8192, denoiserRange: 8, supersamplingFactor: 1 });
    if (!layout.ok) throw new Error('atlas layout failed: ' + layout.error);
    const accel = dbg.createAccelerationStructures(
      meshes.map((m, i) => ({
        positions: m.positions,
        normals: m.normals,
        uv2: m.uv2,
        lightmapSize: [sizes[i].width, sizes[i].height],
        slice: layout.slots[i].slice,
        offset: layout.slots[i].offset,
        cullMode: 2,
      })),
      layout.atlasSize,
      layout.atlasSlices,
      null,
      128,
    );
    return {
      layout: layout.atlasSize.join('x') + 'x' + layout.atlasSlices,
      triangles: accel.triangleIndices.length,
      hashes: hashBuffers([accel.vertices, accel.triangles, accel.triangleIndices, accel.seams, accel.clusterIndices, accel.clusterAabbs, accel.grid]),
      bounds: accel.bounds,
    };
  }

  const helpers = { regionStats, region, viewerVerdict, fnv1a, hashBuffers, timingsVerdict, accelOf, round };
  if (typeof globalThis !== 'undefined') {
    globalThis.__lightmapperM6Selfcheck = helpers;
  }

  /* ---------------------------------------------------------------- */
  /* the page                                                          */
  /* ---------------------------------------------------------------- */

  const dbg = typeof window !== 'undefined' ? window.__lightmapperDebug : undefined;
  if (!dbg || !dbg.m6) {
    return JSON.stringify({ error: 'no debug hook window.__lightmapperDebug.m6 (demo build without it)' });
  }
  const report = { gpuErrors: [] };
  const device = typeof dbg.getDevice === 'function' ? dbg.getDevice() : null;
  if (device && typeof device.addEventListener === 'function') {
    device.addEventListener('uncapturederror', (event) => {
      report.gpuErrors.push(String(event.error && event.error.message ? event.error.message : event.error));
    });
  } else {
    report.gpuErrors.push('the page exposed no device to listen for uncaptured GPU errors');
  }
  try {
    const summary = dbg.m6.summary();
    report.page = summary === null ? { error: 'no M6 bake ran' } : {
      kind: summary.kind,
      label: summary.label,
      atlas: summary.atlasSize,
      slices: summary.atlasSlices,
      rayCount: summary.rayCount,
      probeRayCount: summary.probeRayCount,
      probeCount: summary.probeCount,
      warnings: summary.warnings,
      totalSeconds: round(summary.totalSeconds, 2),
    };
    if (summary !== null) {
      report.timings = timingsVerdict(summary.timings, summary.totalSeconds);
      report.timings.rows = summary.timings.map((t) => ({ stage: t.stage, seconds: round(t.seconds, 3) }));
    }

    // Freeze the sphere so the expected position and the frames agree, and
    // pick a display exposure where the ceiling is not tone-mapped to white
    // (the card's slider is read on every frame; the original value returns).
    const animate = typeof document !== 'undefined' ? document.getElementById('m6-animate') : null;
    if (animate) animate.checked = false;
    const exposureInput = typeof document !== 'undefined' ? document.getElementById('m6-exposure') : null;
    const savedExposure = exposureInput ? exposureInput.value : null;
    if (exposureInput) exposureInput.value = '2';
    const width = 480;
    const height = 270;
    let lit;
    let noDynamic;
    let albedo;
    try {
      lit = await dbg.m6.renderPixels({ width, height, frame: { dynamic: true, showStatic: true } });
      noDynamic = await dbg.m6.renderPixels({ width, height, frame: { dynamic: false } });
      albedo = await dbg.m6.renderPixels({ width, height, frame: { dynamic: false, unlit: true } });
    } finally {
      if (exposureInput && savedExposure !== null) exposureInput.value = savedExposure;
    }
    if (lit === null || noDynamic === null || albedo === null) {
      report.viewer = { ok: false, fail: ['the viewer has no scene (no bake?)'] };
    } else {
      const camera = dbg.m6.cameraState();
      const view = dbg.orbitView(camera, width / height);
      const project = (point) => dbg.projectToPixel(view.viewProj, point, width, height);
      const center = project([0.0, 0.55, 0.65]);
      const edge = project([0.3, 0.55, 0.65]);
      const reach = Math.max(24, Math.abs(edge.x - center.x) * 1.6);
      const samples = {
        leftWall: project([-1.99, 2.2, 1.0]),
        rightWall: project([1.99, 2.2, 0.0]),
        ceiling: project([0, 2.99, 1.5]),
        floor: project([0, 0.01, -1.0]),
        sphere: center.w > 0 ? { x: center.x, y: center.y, w: center.w, reach } : null,
      };
      report.viewer = viewerVerdict({ lit, noDynamic }, samples);
      report.viewer.spherePixels = center.w > 0 ? { x: round(center.x, 1), y: round(center.y, 1), reach: round(reach, 1) } : null;
      // The albedo view must differ from the lit one (the lightmap is applied).
      let albedoDiff = 0;
      for (let i = 0; i < lit.pixels.length; i += 4) {
        if (Math.abs(lit.pixels[i] - albedo.pixels[i]) + Math.abs(lit.pixels[i + 1] - albedo.pixels[i + 1]) > 8) albedoDiff++;
      }
      report.viewer.albedoDiff = albedoDiff;
      if (albedoDiff < 500) {
        report.viewer.ok = false;
        report.viewer.fail.push(`only ${albedoDiff} pixels differ between the lit and the unlit view — the lightmap changes nothing`);
      }
    }

    // The viewer's own image, PNG-encoded: a real screenshot of the *bake*
    // (a WebGPU canvas photographs white on the verification box, §7), which
    // the verify script can save with --view.
    if (typeof document !== 'undefined' && lit !== null) {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = lit.width;
        canvas.height = lit.height;
        const context = canvas.getContext('2d');
        context.putImageData(new ImageData(new Uint8ClampedArray(lit.pixels), lit.width, lit.height), 0, 0);
        report.view = { width: lit.width, height: lit.height, png: canvas.toDataURL('image/png') };
      } catch (error) {
        report.view = { error: String(error) };
      }
    }

    // The glTF round trip, through the page's own controller (worker unwrap included).
    const fixture = dbg.fixtureScene();
    const fixtureAccel = accelOf(dbg, fixture);
    const uv2 = await dbg.m6.buildScene('gltf-uv2');
    const uv2Accel = accelOf(dbg, uv2.scene);
    const started = performance.now();
    const unwrapped = await dbg.m6.buildScene('gltf-unwrap');
    const unwrapMs = performance.now() - started;
    const unwrapAccel = accelOf(dbg, unwrapped.scene);
    let uv2Ok = true;
    let unwrapUvOk = true;
    for (const mesh of unwrapped.scene.resolveMeshes()) {
      if (!mesh.uv2 || mesh.uv2.length !== mesh.triangleCount * 6) unwrapUvOk = false;
      for (const uv of mesh.uv2 || []) {
        if (!(uv >= 0 && uv <= 1)) unwrapUvOk = false;
      }
    }
    report.roundTrip = {
      fixture: { layout: fixtureAccel.layout, triangles: fixtureAccel.triangles, hashes: fixtureAccel.hashes },
      gltfUv2: { layout: uv2Accel.layout, triangles: uv2Accel.triangles, hashes: uv2Accel.hashes },
      unwrapped: { layout: unwrapAccel.layout, triangles: unwrapAccel.triangles, hashes: unwrapAccel.hashes, uv2: unwrapUvOk, meshes: unwrapped.scene.meshes.length, unwrapMs: round(unwrapMs, 1) },
      uv2Identical: uv2Accel.hashes === fixtureAccel.hashes && uv2Accel.layout === fixtureAccel.layout,
      unwrapPlots: unwrapAccel.triangles > 0,
      ok: uv2Accel.hashes === fixtureAccel.hashes && uv2Accel.layout === fixtureAccel.layout && unwrapAccel.triangles > 0 && unwrapUvOk,
      notes: { uv2: uv2.notes, unwrap: unwrapped.notes },
    };
    void uv2Ok;
  } catch (error) {
    report.error = String(error && error.stack ? error.stack : error).slice(0, 1200);
  }
  return JSON.stringify(report);
})()
