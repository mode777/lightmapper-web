// Analytic self-check of the M3 direct-light stage.
//
// Evaluated inside the demo page by tools/verify-demo-remote.py (--stage m3)
// over CDP with `awaitPromise`; resolves to a JSON string. The page must have
// run the M3 autorun first (window.__lightmapperLastDirectLight) and exposes
// the debug hook window.__lightmapperDebug = { BakeScene, bakeDirectLight,
// f16ToF32 } (demos/cornell/src/main.ts).
//
// Two parts, both against closed-form expectations (no GPU reference needed):
//
//  1. `fixture` — regions of the demo fixture whose direct light is exactly
//     known: the room is closed, so the directional light is fully shadowed
//     and only the omni light reaches the walls. Checked on the autorun bake:
//     the whole ceiling (omni attenuation law — including straight under the
//     lamp panel, which casts NO ceiling shadow: see the downFacingNoShadow
//     quirk below), the short box's umbra on the front wall, the lit front
//     wall, and a global no-NaN / no-negative sweep.
//
//  2. `scenes` — micro-scenes baked through the debug hook, one per code path
//     of trace_direct_light (lm_direct_light_inc.wgsl):
//       directionalFloor  unoccluded directional light → exactly energy × color
//       directionalShadow directional light + occluder → hard shadow (size 0)
//       spot              spot cone, rim term, n·l, omni attenuation
//       omniRange         range cut-off (`dist > range → return`)
//       transparent       albedo-alpha transparency chain (one pane, opacity 0.5)
//       lightMasks        static_bake / indirect_energy / exposure_normalization
//                         (lightmap vs. light_source textures)
//       softShadow        Vogel-disk soft shadows against a Monte-Carlo
//                         reference of the kernel's own sampling scheme
//       upFacingShadow    floor under a box that hides the light: all dark —
//       downFacingNoShadow  … and the exact mirror image on a ceiling: all
//                         lit. Pins an upstream quirk (the AA tangent frame
//                         degenerates for normals facing straight down, so
//                         ceilings get no direct shadows) so that "fixing" it
//                         stays a deliberate, ADR'd decision.
//
// Values are f16 readbacks compared with a relative tolerance (f16 keeps 11
// significant bits). Positions come from the charts' uv→world mapping, which
// the M2 check verified to < 1e-4 world units.

(async () => {
  'use strict';
  const dbg = globalThis.window.__lightmapperDebug;
  if (!dbg) return JSON.stringify({ error: 'no debug hook (window.__lightmapperDebug)' });
  const { BakeScene, bakeDirectLight, f16ToF32 } = dbg;

  const CH = 0.02;
  const CW = 0.96; // fixture FULL_CHART = {0.02 .. 0.98}
  const FULL = { u0: CH, u1: CH + CW, v0: CH, v1: CH + CW };
  const TOL = 2e-3; // relative: f16 rounding (2^-11) + f32 math
  const ABS = 1e-3; // absolute floor (values near zero)

  /* ---------------------------------------------------------------- */
  /* tiny vector helpers                                               */
  /* ---------------------------------------------------------------- */
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const length = (a) => Math.hypot(a[0], a[1], a[2]);
  const normalize = (a) => scale(a, 1 / length(a));
  const maxAbs = (a) => Math.max(Math.abs(a[0]), Math.abs(a[1]), Math.abs(a[2]));

  /** Godot get_omni_attenuation (lm_compute.glsl). */
  function omniAttenuation(distance, invRange, decay) {
    let nd = distance * invRange;
    nd *= nd;
    nd *= nd; // nd^4
    nd = Math.max(1.0 - nd, 0.0);
    nd *= nd; // nd^2
    return nd * Math.pow(Math.max(distance, 0.0001), -decay);
  }

  /** Segment a→b against an axis-aligned closed box {min, max} (slab test). */
  function segmentHitsBox(a, b, box) {
    const d = sub(b, a);
    let tmin = 0;
    let tmax = 1;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(d[i]) < 1e-12) {
        if (a[i] < box.min[i] || a[i] > box.max[i]) return false;
        continue;
      }
      const inv = 1 / d[i];
      let t1 = (box.min[i] - a[i]) * inv;
      let t2 = (box.max[i] - a[i]) * inv;
      if (t1 > t2) [t1, t2] = [t2, t1];
      tmin = Math.max(tmin, t1);
      tmax = Math.min(tmax, t2);
      if (tmin > tmax) return false;
    }
    return tmax > 0 && tmin < 1;
  }

  /* ---------------------------------------------------------------- */
  /* fixture-style mesh builders (mirror demos/cornell/src/fixture.ts)  */
  /* ---------------------------------------------------------------- */
  function pushQuad(mesh, q, chart) {
    const uvs = [[chart.u0, chart.v0], [chart.u1, chart.v0], [chart.u1, chart.v1], [chart.u0, chart.v1]];
    const tris = [[0, 2, 1], [0, 3, 2]]; // reversed → clockwise front faces
    for (const tri of tris) {
      for (const k of tri) {
        mesh.positions.push(...q[k]);
        mesh.uv2.push(...uvs[k]);
      }
    }
  }

  function quadMesh(q, chart = FULL) {
    const mesh = { positions: [], uv2: [] };
    pushQuad(mesh, q, chart);
    return { positions: new Float32Array(mesh.positions), uv2: new Float32Array(mesh.uv2) };
  }

  /** The 6 outward faces of a box in fixture order (+x, −x, +y, −y, +z, −z), each one 3×2 chart cell. */
  function boxFaces(c, hx, hy, hz) {
    const [cx, cy, cz] = c;
    return [
      [[cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz]],
      [[cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz]],
      [[cx - hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz]],
      [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]],
      [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]],
      [[cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz - hz]],
    ];
  }

  function faceChart(i, inset = 0.02) {
    const col = i % 3;
    const row = Math.floor(i / 3);
    return { u0: col / 3 + inset, u1: (col + 1) / 3 - inset, v0: row / 2 + inset, v1: (row + 1) / 2 - inset };
  }

  function boxMesh(c, hx, hy, hz) {
    const mesh = { positions: [], uv2: [] };
    boxFaces(c, hx, hy, hz).forEach((face, i) => pushQuad(mesh, face, faceChart(i)));
    return { positions: new Float32Array(mesh.positions), uv2: new Float32Array(mesh.uv2) };
  }

  const WHITE = { baseColor: [1, 1, 1] };

  /* ---------------------------------------------------------------- */
  /* checking machinery                                                */
  /* ---------------------------------------------------------------- */
  const newReport = () => ({ checked: 0, skipped: 0, mismatches: 0, maxRel: 0, maxAbs: 0, worst: null, relWorst: null });

  function texel(img, x, y) {
    const i = (y * img.width + x) * 4;
    return [f16ToF32(img.data[i]), f16ToF32(img.data[i + 1]), f16ToF32(img.data[i + 2]), f16ToF32(img.data[i + 3])];
  }

  /** Compare one texel against a closed-form expectation; returns error text or null. */
  function compare(report, where, got, want, tolerance = TOL) {
    for (let c = 0; c < 3; c++) {
      const err = Math.abs(got[c] - want[c]);
      const rel = err / Math.max(Math.abs(want[c]), 1e-9);
      report.maxAbs = Math.max(report.maxAbs, err);
      if (Math.abs(want[c]) > ABS && rel > report.maxRel) {
        report.maxRel = rel;
        report.relWorst = { where: where.map((v) => (typeof v === 'number' ? +v.toFixed(4) : v)), got: got.slice(0, 3).map((v) => +v.toPrecision(6)), want: want.map((v) => +v.toPrecision(6)), rel: +rel.toExponential(2) };
      }
      if (!(err <= ABS + tolerance * Math.abs(want[c]))) {
        report.mismatches++;
        if (!report.worst) report.worst = { where, got: got.slice(0, 3).map((v) => +v.toFixed(5)), want: want.map((v) => +v.toFixed(5)), err: +err.toExponential(2) };
        return true;
      }
    }
    return false;
  }

  /**
   * Walk every interior texel of every patch (chart rect + its world quad +
   * expectation) and compare with the image of the patch's atlas slice.
   * A patch either declares `expect(P) → rgb | null` (default comparison) or
   * a custom `verify(report, where, got, P) → mismatched` (e.g. against a
   * Monte-Carlo reference with its own tolerance).
   */
  function checkPatches(report, result, meshIndex, patches, images, tolerance = TOL) {
    const rect = result.meshRects[meshIndex];
    const img = images[rect.slice];
    const [W, H] = result.atlasSize;
    const ox = rect.offset[0] * W, oy = rect.offset[1] * H, lw = rect.scale[0] * W, lh = rect.scale[1] * H;
    for (let y = Math.ceil(oy); y < Math.floor(oy + lh); y++) {
      for (let x = Math.ceil(ox); x < Math.floor(ox + lw); x++) {
        // A texel samples uv = (n + 1) / N (half-pixel quirk); chart UVs map linearly onto the rect.
        const u = (x + 1 - ox) / lw, v = (y + 1 - oy) / lh;
        const patch = patches.find((p) => u >= p.chart.u0 && u <= p.chart.u1 && v >= p.chart.v0 && v <= p.chart.v1);
        if (!patch) { report.skipped++; continue; }
        // Keep 2.5 texels clear of chart edges (edge-expansion ring, gutters).
        const m = 2.5;
        if (u - patch.chart.u0 < m / lw || patch.chart.u1 - u < m / lw || v - patch.chart.v0 < m / lh || patch.chart.v1 - v < m / lh) { report.skipped++; continue; }
        const tu = (u - patch.chart.u0) / (patch.chart.u1 - patch.chart.u0);
        const tv = (v - patch.chart.v0) / (patch.chart.v1 - patch.chart.v0);
        const [p00, p10, p11, p01] = patch.quad;
        const P = [0, 0, 0];
        for (let c = 0; c < 3; c++) {
          P[c] = (1 - tu) * (1 - tv) * p00[c] + tu * (1 - tv) * p10[c] + tu * tv * p11[c] + (1 - tu) * tv * p01[c];
        }
        const want = patch.expect ? patch.expect(P) : patch.verify ? [0, 0, 0] : null;
        if (want === null) { report.skipped++; continue; }
        const got = texel(img, x, y);
        report.checked++;
        const where = [x, y, P.map((v) => +v.toFixed(3))];
        if (got[3] < 0.5) {
          report.mismatches++;
          if (!report.worst) report.worst = { where, got: 'uncovered texel', want: want.map((v) => +v.toFixed(5)) };
          continue;
        }
        if (patch.verify) {
          if (patch.verify(report, where, got, P)) report.mismatches++;
        } else {
          compare(report, where, got, want, tolerance);
        }
      }
    }
  }

  /** Global sanity sweep of a light atlas: no NaN, no Inf, nothing negative, alpha ∈ {0, 1}. */
  function sweep(img, label) {
    let lit = 0, bad = 0, worst = null;
    for (let i = 0; i < img.data.length; i += 4) {
      const a = f16ToF32(img.data[i + 3]);
      if (a < 0.5) continue;
      lit++;
      for (let c = 0; c < 3; c++) {
        const x = f16ToF32(img.data[i + c]);
        if (!(Number.isFinite(x) && x >= 0) || a !== 1) { bad++; if (!worst) worst = { texel: i / 4, c, x: String(x), a }; }
      }
    }
    return { label, lit, bad, worst };
  }

  /* ---------------------------------------------------------------- */
  /* Part 1 — the autorun fixture bake                                 */
  /* ---------------------------------------------------------------- */
  function fixtureCheck(r) {
    const out = {};
    for (let s = 0; s < r.atlasSlices; s++) {
      out['sweep' + s] = sweep(r.lightmap[s], 'lightmap slice ' + s);
    }
    // The fixture lights (demos/cornell/src/fixture.ts): omni (0, 2.62, 0),
    // energy 3, range 9, color (1, 0.96, 0.9); the directional light is
    // shadowed everywhere inside the closed room.
    const L = [0, 2.62, 0];
    const COLOR = [1, 0.96, 0.9];
    const omni = (P, N) => {
      const toLight = sub(L, P);
      const d = length(toLight);
      const att = omniAttenuation(d, 1 / 9, 1) * Math.max(0, dot(N, scale(toLight, 1 / d)));
      return COLOR.map((c) => (3 * att * c));
    };
    const ZERO = [0, 0, 0];
    const ceiling = [[-2, 3, -2.5], [2, 3, -2.5], [2, 3, 2.5], [-2, 3, 2.5]];
    const front = [[-2, 3, 2.5], [2, 3, 2.5], [2, 0, 2.5], [-2, 0, 2.5]];
    const NCEIL = [0, -1, 0];
    const NFRONT = [0, 0, -1];

    // Ceiling: the lamp panel (0.9 × 0.9 at y ≈ 2.9) sits between the light
    // and the ceiling, but the ceiling faces straight down — the upstream
    // quirk pinned by the downFacingNoShadow scene — so every ceiling texel,
    // the lamp footprint included, sees the omni light unshadowed.
    //
    // Front wall (z = 2.5): the short box (top y = 0.7, front z = 2.15)
    // shadows y < ~0.39 for x ∈ [0.41, 2.0]; above 0.6 the wall is clear.
    // The lit region keeps clear of two legitimate edge leaks of the
    // (elsewhere fully shadowed) directional light: the strip under the
    // ceiling, where its shadow ray reaches the ceiling within the ray bias,
    // and the diagonal where that ray grazes the ceiling / left-wall seam.
    const regions = {
      ceilingLit: {
        mesh: 1, quad: ceiling,
        expect: (P) => omni(P, NCEIL),
      },
      frontWallUmbra: {
        mesh: 3, quad: front,
        // Rays from x ∈ [0.55, 1.95], y < 0.25 enter the box through its top
        // face and leave through the front face, ≥ 0.06 from every box edge.
        expect: (P) => (P[0] > 0.55 && P[0] < 1.95 && P[1] < 0.25 ? ZERO : null),
      },
      frontWallLit: {
        mesh: 3, quad: front,
        expect: (P) => {
          if (P[1] > 2.95 || P[1] < 0.6) return null; // ceiling junction strip
          // Directional light dir (0.25, -1, 0.15): its ray meets the ceiling
          // plane at x = P.x - 0.25 (3 - P.y); near x = -2 that is the seam
          // with the left wall.
          return Math.abs(P[0] - 0.25 * (3 - P[1]) + 2) < 0.06 ? null : omni(P, NFRONT);
        },
      },
    };
    for (const [name, region] of Object.entries(regions)) {
      const report = newReport();
      checkPatches(report, r, region.mesh, [{ chart: FULL, quad: region.quad, expect: region.expect }], r.lightmap);
      out[name] = report;
    }
    out.minChecked = { ceilingLit: 50000, frontWallUmbra: 1000, frontWallLit: 20000 };
    out.rayCount = r.rayCount;
    out.atlas = r.atlasSize;
    out.slices = r.atlasSlices;
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Part 2 — micro-scenes                                             */
  /* ---------------------------------------------------------------- */
  const FLOOR = [[-2, 0, 2], [2, 0, 2], [2, 0, -2], [-2, 0, -2]]; // y = 0, faces +y
  const CEILING = [[-2, 3, -2], [2, 3, -2], [2, 3, 2], [-2, 3, 2]]; // y = 3, v → +z; faces −y (the fixture ceiling's layout)
  const WALL = [[-2, 0, 0], [2, 0, 0], [2, 4, 0], [-2, 4, 0]]; // z = 0, v up → clockwise-front normal +z
  const COS30 = Math.cos((30 * Math.PI) / 180);

  const SCENES = {
    directionalFloor: {
      note: 'floor facing an unoccluded directional light (size 0): every texel exactly energy × color',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [64, 64], material: WHITE });
        s.addDirectionalLight({ direction: [0, -1, 0], energy: 1, color: [1, 1, 1] });
        return s;
      },
      patches: [[{ chart: FULL, quad: FLOOR, expect: () => [1, 1, 1] }]],
    },

    directionalShadow: {
      note: 'directional light head-on at a wall, box in front: hard shadow = box outline, box front lit, rest dark',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(WALL), lightmapSizeHint: [128, 128], material: WHITE });
        s.addMesh({ ...boxMesh([0, 0.7, 1.0], 0.5, 0.5, 0.25), lightmapSizeHint: [96, 96], material: WHITE });
        s.addDirectionalLight({ direction: [0, 0, -1], energy: 1, color: [1, 1, 1] });
        return s;
      },
      patches: [
        // Shadow of the box footprint (x ∈ ±0.5, y ∈ 0.2 .. 1.2), light travels −z.
        [{
          chart: FULL, quad: WALL,
          expect: (P) => {
            if (Math.abs(P[0]) < 0.38 && P[1] > 0.32 && P[1] < 1.08) return [0, 0, 0];
            if (Math.abs(P[0]) > 0.65 || P[1] < 0.05 || P[1] > 1.35) return [1, 1, 1];
            return null;
          },
        }],
        // Box faces: +z (index 4) faces the light; top (+y) has n·l = 0.
        [4, 5, 0, 1, 2, 3].map((i) => ({ chart: faceChart(i), quad: boxFaces([0, 0.7, 1.0], 0.5, 0.5, 0.25)[i], expect: () => (i === 4 ? [1, 1, 1] : [0, 0, 0]) })),
      ],
    },

    spot: {
      note: 'spot light 30° above a floor: cone cut-off, rim term, n·l and omni attenuation per texel',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [128, 128], material: WHITE });
        s.addSpotLight({ position: [0, 3, 0], direction: [0, -1, 0], range: 6, angleDeg: 30, spotAttenuation: 1, energy: 1, color: [1, 0.9, 0.8] });
        return s;
      },
      patches: [[{
        chart: FULL, quad: FLOOR,
        expect: (P) => {
          const rel = normalize(sub(P, [0, 3, 0])); // light → point
          const d = length(sub(P, [0, 3, 0]));
          const cosAngle = dot(rel, [0, -1, 0]);
          if (Math.abs(cosAngle - COS30) < 0.004) return null; // cone edge (AA jitter band)
          if (cosAngle < COS30) return [0, 0, 0];
          const scos = Math.max(cosAngle, COS30);
          const spotRim = Math.max(0.0001, (1.0 - scos) / (1.0 - COS30));
          const att = omniAttenuation(d, 1 / 6, 1) * (1.0 - Math.pow(spotRim, 1)) * Math.max(0, 3 / d);
          return [1, 0.9, 0.8].map((c) => att * c);
        },
      }]],
    },

    omniRange: {
      note: 'omni light with range 1.5 over a floor: cut-off at d > range, attenuation inside',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [128, 128], material: WHITE });
        s.addOmniLight({ position: [0, 1, 0], range: 1.5, energy: 1, color: [0.7, 0.85, 1] });
        return s;
      },
      patches: [[{
        chart: FULL, quad: FLOOR,
        expect: (P) => {
          const d = length(sub(P, [0, 1, 0]));
          if (Math.abs(d - 1.5) < 0.03) return null;
          if (d > 1.5) return [0, 0, 0];
          const att = omniAttenuation(d, 1 / 1.5, 1) * (1 / d);
          return [0.7, 0.85, 1].map((c) => att * c);
        },
      }]],
    },

    transparent: {
      note: 'directional light through a pane of opacity 0.5: shadowed floor = 0.5 × (0.5 + 0.5 × albedo)',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [128, 128], material: WHITE });
        // Pane at y = 1 over the x < 0 half, facing up.
        s.addMesh({ ...quadMesh([[-2, 1, 2], [0, 1, 2], [0, 1, -2], [-2, 1, -2]]), lightmapSizeHint: [64, 64], material: { baseColor: [0.8, 0.6, 0.4], opacity: 0.5 } });
        s.addDirectionalLight({ direction: [0, -1, 0], energy: 1, color: [1, 1, 1] });
        return s;
      },
      patches: [
        [{
          chart: FULL, quad: FLOOR,
          expect: (P) => {
            if (Math.abs(P[0]) < 0.1) return null;
            if (P[0] > 0) return [1, 1, 1];
            // albedo_alpha is rgba8: alpha = round(0.5 × 255) / 255.
            const a = Math.round(0.5 * 255) / 255;
            const albedo = [0.8, 0.6, 0.4];
            return albedo.map((c) => (1.0 - a) * ((1 - a) + a * c));
          },
        }],
        // The pane itself faces the light, unoccluded.
        [{ chart: FULL, quad: [[-2, 1, 2], [0, 1, 2], [0, 1, -2], [-2, 1, -2]], expect: () => [1, 1, 1] }],
      ],
    },

    lightMasks: {
      note: 'static_bake, indirect_energy and exposure_normalization: lightmap keeps static lights only, light_source keeps all × indirect_energy',
      options: { exposureNormalization: 2 },
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [64, 64], material: WHITE });
        s.addDirectionalLight({ direction: [0, -1, 0], energy: 1, color: [1, 0, 0] });
        s.addDirectionalLight({ direction: [0.3, -1, 0.2], energy: 1, color: [0, 1, 0], static: false, indirectEnergy: 2 });
        return s;
      },
      patches: [[{ chart: FULL, quad: FLOOR, expect: () => [2, 0, 0] }]],
      sourcePatches: [[{
        chart: FULL, quad: FLOOR,
        expect: () => {
          const ndl = 1 / Math.hypot(0.3, -1, 0.2);
          return [1 * 2, 2 * ndl * 2, 0];
        },
      }]],
    },

    upFacingShadow: {
      note: 'floor under a box that hides the light: every texel exactly 0 (the mirror reference for downFacingNoShadow)',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(FLOOR), lightmapSizeHint: [128, 128], material: WHITE });
        // Opaque albedo for the box — see softShadow for why (the alpha-0
        // gutter of a material-rendered chart would leak light along the
        // box's silhouette, i.e. along the diagonals seen from the light).
        const N = 64;
        s.addMesh({
          ...boxMesh([0, 0.6, 0], 0.5, 0.5, 0.5),
          lightmapSizeHint: [N, N],
          albedoOnUv2: { width: N, height: N, data: new Uint8Array(N * N * 4).fill(255) },
          emissionOnUv2: { width: N, height: N, data: new Uint16Array(N * N * 4) },
        });
        s.addOmniLight({ position: [0, 1.3, 0], range: 20, size: 0.3, shadowBlur: 0.1, energy: 3, color: [1, 1, 1] });
        return s;
      },
      patches: [[{
        chart: FULL, quad: FLOOR,
        // The texel exactly beneath the light hits the sibling degenerate case
        // (light_aux for a straight-down ray); keep it out of the mirror pair.
        expect: (P) => (Math.abs(P[0]) < 0.04 && Math.abs(P[2]) < 0.04 ? null : [0, 0, 0]),
      }]],
    },

    downFacingNoShadow: {
      note: 'GODOT-QUIRK — the exact mirror of upFacingShadow on a ceiling: the AA tangent frame is NaN for normals facing straight down, so nothing shadows; every texel is the unshadowed omni value',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(CEILING), lightmapSizeHint: [128, 128], material: WHITE });
        s.addMesh({ ...boxMesh([0, 2.4, 0], 0.5, 0.5, 0.5), lightmapSizeHint: [64, 64], material: WHITE });
        s.addOmniLight({ position: [0, 1.8, 0], range: 20, size: 0.3, shadowBlur: 0.1, energy: 3, color: [1, 1, 1] });
        return s;
      },
      patches: [[{
        chart: FULL, quad: CEILING,
        expect: (P) => {
          const toLight = [-P[0], 1.8 - P[1], -P[2]];
          const d = Math.hypot(toLight[0], toLight[1], toLight[2]);
          const att = omniAttenuation(d, 1 / 20, 1) * Math.max(0, -toLight[1] / d); // n = (0, −1, 0)
          return [3 * att, 3 * att, 3 * att];
        },
      }]],
    },

    softShadow: {
      note: 'omni light with a 0.175 disk behind a slab edge: umbra and lit regions exact, penumbra unbiased vs. a Monte-Carlo reference of the kernel’s own sampling',
      options: { quality: 'medium' },
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(WALL), lightmapSizeHint: [128, 128], material: WHITE });
        // Slab at z ∈ [0.9, 1.1] covering x < 0, midway between wall and light.
        // Its albedo is supplied fully opaque on purpose: a material-rendered
        // chart has a ~1-texel gutter of uncovered (alpha 0) texels at its
        // edge, and trace_direct_light reads the occluder's albedo alpha
        // BILINEARLY at the hit — so hits within that band count as
        // transparent and the ray passes on (upstream behavior: a light leak
        // of about one occluder texel at silhouettes). Opaque albedo removes
        // that from a scene meant to check the penumbra itself.
        const N = 64;
        s.addMesh({
          ...boxMesh([-1, 2, 1.0], 1.0, 2.5, 0.1),
          lightmapSizeHint: [N, N],
          albedoOnUv2: { width: N, height: N, data: new Uint8Array(N * N * 4).fill(255) },
          emissionOnUv2: { width: N, height: N, data: new Uint16Array(N * N * 4) },
        });
        s.addOmniLight({ position: [0, 2, 2], range: 20, size: 0.5, shadowBlur: 0.35, energy: 1, color: [1, 1, 1] });
        return s;
      },
      patches: [[{
        chart: FULL, quad: WALL,
        // Scan rows through the light axis only (|y − 2| ≤ 0.1, |x| ≤ 1.3).
        expect: (P) => (Math.abs(P[1] - 2) <= 0.1 && Math.abs(P[0]) <= 1.3 ? [0, 0, 0] : null),
      }]],
      softShadow: { light: [0, 2, 2], range: 20, size: 0.5, blur: 0.35, bias: 0.01, box: { min: [-2, -0.5, 0.9], max: [0, 4.5, 1.1] }, tolerance: 0.22 },
    },
  };

  /* Monte-Carlo reference of the kernel's soft-shadow sampling (see softShadow). */
  const HALTON = [
    [0.5, 0.33333333], [0.25, 0.66666667], [0.75, 0.11111111], [0.125, 0.44444444],
    [0.625, 0.77777778], [0.375, 0.22222222], [0.875, 0.55555556], [0.0625, 0.88888889],
    [0.5625, 0.03703704], [0.3125, 0.37037037], [0.8125, 0.7037037], [0.1875, 0.14814815],
    [0.6875, 0.48148148], [0.4375, 0.81481481], [0.9375, 0.25925926], [0.03125, 0.59259259],
  ];

  /**
   * Expected penumbra of one wall texel: replays trace_direct_light's soft
   * branch for every (AA sample, soft ray) the kernel actually traces, over
   * stratified stand-ins for the kernel's random Vogel rotations.
   */
  function mcPenumbra(P, cfg, rayCount) {
    const { light: L, size, blur, bias, box } = cfg;
    const shadowDir = normalize(sub(L, P)); // P → light
    const dist = length(sub(L, P));
    const lightToPoint = scale(shadowDir, -1);
    const lightAux = lightToPoint[1] < 0.777 ? [0, 1, 0] : [1, 0, 0];
    const lightTan = normalize(cross(lightToPoint, lightAux));
    const lightBitan = normalize(cross(lightToPoint, lightTan));
    const diskSize = size / dist;
    const src = Math.max(1, Math.floor(rayCount / 16));
    const traced = Math.floor(src / 2); // GODOT-QUIRK: the early inference stops at j = src / 2
    // AA tangent frame of the wall normal.
    const normal = [0, 0, 1];
    const aux = normal[1] < 0.777 ? [0, 1, 0] : [1, 0, 0];
    const tangent = normalize(cross(normal, aux));
    const bitan = normalize(cross(normal, tangent));
    const texel = (4 / (0.96 * 128)) * Math.SQRT2; // lm_raster's texel_size for this wall
    const ROT = 16;
    let visible = 0;
    let total = 0;
    for (let i = 0; i < 16; i++) {
      const ds = [(HALTON[i][0] - 0.5) * texel * blur, (HALTON[i][1] - 0.5) * texel * blur];
      const diskAligned = add(scale(tangent, ds[0]), scale(bitan, ds[1]));
      const origin = sub(P, diskAligned);
      const dsLen = Math.hypot(ds[0], ds[1]);
      for (let j = 0; j < traced; j++) {
        const k = rayCount - 1 - (i * src + j); // outer points first
        const r = Math.sqrt(k + 0.5) / Math.sqrt(rayCount);
        for (let m = 0; m < ROT; m++) {
          const theta = k * 2.4 + (m / ROT) * 2 * Math.PI;
          const s0 = Math.cos(theta) * r * diskSize * blur;
          const s1 = Math.sin(theta) * r * diskSize * blur;
          const ldp = normalize(add(lightToPoint, add(scale(lightTan, s0), scale(lightBitan, s1))));
          const o = sub(origin, scale(ldp, bias + dsLen));
          const t = sub(P, scale(ldp, dist));
          if (!segmentHitsBox(o, t, box)) visible++; // opaque hit → sample_penumbra 0, miss → 1
          total++;
        }
      }
    }
    return visible / total;
  }

  /** Patch verifier for the soft-shadow scene (custom tolerance in penumbra units). */
  function softShadowVerify(cfg, rayCount, out) {
    const lit = (P) => {
      const d = length(sub(P, cfg.light));
      return omniAttenuation(d, 1 / cfg.range, 1) * (2 / d); // n·l with n = +z
    };
    const ZERO = [0, 0, 0];
    return (report, where, got, P) => {
      const full = lit(P);
      const x = P[0];
      if (x < -0.25 || x > 0.25) {
        // Umbra / fully lit (the slab edge is midway between light and wall:
        // the penumbra spans |x| < size × blur = 0.175; AA jitter ≤ 0.012).
        out.exact++;
        compare(report, where, got, x < 0 ? ZERO : [full, full, full]); // counts its own mismatches
        return false;
      }
      const p = mcPenumbra(P, cfg, rayCount);
      const gotP = full > 0 ? got[0] / full : 0;
      const dev = Math.abs(gotP - p);
      out.maxDev = Math.max(out.maxDev, dev);
      out.devSum += gotP - p;
      out.devN++;
      out.profile.push([where[1], where[0], +x.toFixed(4), +p.toFixed(3), +gotP.toFixed(3)]); // [y, x, world x, expected, got]
      if (dev > cfg.tolerance) {
        report.mismatches++;
        if (!report.worst) report.worst = { where, got: got.slice(0, 3).map((v) => +v.toFixed(5)), mcPenumbra: +p.toFixed(4), gotPenumbra: +gotP.toFixed(4), dev: +dev.toFixed(4) };
      }
      return false;
    };
  }

  async function checkScene(name, def) {
    const result = await bakeDirectLight(def.build(), def.options ?? {});
    if (!result.ok) return { ok: false, error: result.error, note: def.note };
    const out = { note: def.note, atlas: result.atlasSize, rayCount: result.rayCount };
    const report = newReport();
    const patches = def.patches.map((list) => list.map((patch) => ({ ...patch })));
    if (def.softShadow) {
      out.penumbra = { tolerance: def.softShadow.tolerance, exact: 0, maxDev: 0, devSum: 0, devN: 0, profile: [] };
      patches[0][0].verify = softShadowVerify(def.softShadow, result.rayCount, out.penumbra);
    }
    patches.forEach((list, m) => checkPatches(report, result, m, list, result.lightmap));
    out.lightmap = report;
    if (def.sourcePatches) {
      const source = newReport();
      def.sourcePatches.forEach((list, m) => checkPatches(source, result, m, list, result.lightSource));
      out.lightSource = source;
    }
    if (out.penumbra) {
      // [y, x, world x, expected penumbra, got penumbra] for every transition texel.
      out.penumbra.maxDev = +out.penumbra.maxDev.toFixed(4);
      // Bias check: the per-texel estimate is noisy (64 binary samples), but
      // its mean over the transition must sit on the reference.
      out.penumbra.meanDev = +(out.penumbra.devSum / Math.max(1, out.penumbra.devN)).toFixed(4);
      delete out.penumbra.devSum;
      delete out.penumbra.devN;
    }
    out.ok = out.lightmap.mismatches === 0 && (!out.lightSource || out.lightSource.mismatches === 0);
    return out;
  }

  /* ---------------------------------------------------------------- */
  const report = {};

  // Every GPU error, not only the ones the driver's 'validation' scopes
  // catch: an out-of-memory or internal error, or anything raised outside a
  // scope, fires the device's `uncapturederror` event and would otherwise
  // leave a wrong lightmap and a passing-looking check behind.
  const device = typeof dbg.getDevice === 'function' ? dbg.getDevice() : null;
  const gpuErrors = [];
  const onUncaptured = (event) => {
    const e = event && event.error;
    gpuErrors.push(String(e && e.message ? e.message : e).split('\n')[0]);
  };
  if (device && typeof device.addEventListener === 'function') {
    device.addEventListener('uncapturederror', onUncaptured);
  }

  const r = globalThis.window.__lightmapperLastDirectLight;
  if (r && r.ok) {
    report.fixture = fixtureCheck(r);
  } else {
    report.fixture = { skipped: 'no autorun result (window.__lightmapperLastDirectLight)' };
  }
  report.scenes = {};
  for (const [name, def] of Object.entries(SCENES)) {
    try {
      report.scenes[name] = await checkScene(name, def);
    } catch (error) {
      report.scenes[name] = { ok: false, error: String(error && error.message ? error.message : error), note: def.note };
    }
  }
  if (device && typeof device.removeEventListener === 'function') {
    device.removeEventListener('uncapturederror', onUncaptured);
  }
  report.gpuErrors = gpuErrors;
  return JSON.stringify(report);
})()
