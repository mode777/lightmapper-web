// Analytic self-check of the M4 indirect-light + light-probe stages.
//
// Evaluated inside the demo page by tools/verify-demo-remote.py (--stage m4)
// over CDP with `awaitPromise`; resolves to a JSON string. The page must
// expose the debug hook window.__lightmapperDebug = { BakeScene,
// bakeGBuffer, bakeIndirectLight, f16ToF32, getDevice } (demos/cornell/src/
// main.ts); for
// the fixture part it must have run the M4 autorun first
// (window.__lightmapperLastIndirectLight).
//
// Everything is compared against closed-form expectations — no GPU
// reference is needed. The path loop (lm_indirect_light_inc.wgsl) is shared
// by the bounce and the probe kernels, so each of its rules is checked where
// it can be made exact.
//
//  `fixture` — the autorun bake of the demo fixture (low quality, 1 bounce):
//     no NaN / Inf / negative texel, indirect light ≥ 0, colour bleeding
//     (against controls, because the room's own light is warm: the floor
//     next to the red wall is redder than the middle and than the strip
//     next to the green wall, which is greener than both; the probes on the
//     red side are redder than those on the green side, and vice versa)
//     green-tinted, neutral in the middle); and the probes, by where they
//     sit. In the room's air they see bounce light, red-tinted on the red
//     side and green on the green side. Outside the closed room only leaks
//     reach them (the bake sets no panorama): through the ray bias, through
//     the rim of a wall's chart, through a box's coplanar bottom — upstream
//     behaviour, each pinned by a micro-scene below — so none is exactly
//     black, but every one must stay far below the room's own probes.
//
//  `scenes` — micro-scenes baked through the debug hook. A Monte-Carlo
//     estimate has a known variance per texel, so every texel gets a
//     z-score; the per-texel spread and the mean residual over all texels
//     must both stay within noise (the mean catches biases of ~1 % that a
//     per-texel tolerance would hide).
//
//   lightmap kernel (single bounce, exact view factors):
//     litWall:singleChunk     a lit, coloured wall beside an unlit floor:
//                             1st bounce = view factor × albedo ×
//                             light_source; misses take the panorama colour
//                             (Lambert's formula for a perpendicular
//                             rectangle), 512 rays in one chunk
//     litWall:defaults        the same with Godot's 4 rays per pass (128
//                             chunks): within the f16 accumulation drift
//     litWall:energyExposure  … × bounce_indirect_energy 2, exposure 2
//     litWall:tracedLights    … lights traced at the hit instead of read
//                             from light_source (USE_LIGHT_TEXTURE_FOR_
//                             BOUNCES off)
//     emissivePanel           an emissive panel over a floor: view factor ×
//                             emission × exposure
//     backPane                a transparent pane seen from BEHIND: straight
//                             through with throughput × (1−a)(1−a+ac),
//                             then the emissive ceiling above (exact)
//     frontPane               a transparent pane seen from the FRONT: keep
//                             going w.p. 1−a², reflect otherwise, Russian
//                             roulette; the keep-going lobe is about the
//                             previous ray, so it escapes upwards with a
//                             tabulated probability
//     envBands:identity       panorama with up/down bands, no rotation: a
//                             floor only ever looks up → exactly the "up"
//                             colour, bit for bit
//     envBands:halfTurned     … rotated so the split is vertical: exactly
//                             half of each colour
//     envChunked:low|high|odd the same constant value accumulated over 8,
//                             128 and 11 (the last one short) ray chunks:
//                             bit for bit the f16 rounding walk of
//                             `accum = f16(accum + chunk / ray_count)`
//     envSplit                left/right bands under a tilted rotation: an
//                             asymmetric, numerically integrated split
//     shLightmaps:up          SH lightmaps (LightmapGI.directional) of the
//     shLightmaps:halfTurned  up/down bands, unrotated and turned: each ray
//                             adds light × (¼, dir.y, dir.z, dir.x) to four
//                             layers, and lm_pack_l1.wgsl keeps L0 and
//                             stores L1 as ratios of 8·L0 on a 0.5-centred
//                             scale — all four packed layers, in closed form
//     zeroBounces             bounces = 0: lightmap == direct light
//
//   probe kernel (cheap: a handful of paths, exact set-ups):
//     probeUniformEnv         a probe in a constant panorama: L0 is exactly
//                             4×0.282095·E, all other coefficients noise
//     probeEmissiveCube       the centre of an emissive cube: every path
//                             returns E
//     probeSingleFace         … with one emissive face: all nine
//                             coefficients against a quadrature of it
//     probePlatesChain        between two emissive plates: the bounce chain
//                             for bounces = 0 (still one), 1, 2, 3 — depth
//                             accounting, Russian roulette unbiased
//     probeTransparentCube    inside a back-facing transparent cube inside
//                             an emissive cube: exactly (1−a)(1−a+ac)·E
//     probeBiasThroughWall:near|clear
//                             GODOT-QUIRK: a path starts at position +
//                             ray·bias and skips every surface within the
//                             bias of that origin, so a probe 0.005 behind
//                             an opaque wall sees exactly the cone of
//                             directions steeper than height/(2·bias) — 0.375
//                             of the sphere — while one 0.02 behind (twice
//                             the bias) is exactly black
//     probeCoplanarFloor      GODOT-QUIRK: of two coplanar faces the front
//                             one wins, so a probe inside a closed black box
//                             standing on an emissive floor sees the floor
//                             through the box's bottom: exactly the bottom's
//                             solid angle
//
// Values are f16 readbacks; the reference math is f64 with the six-digit
// constants the kernel uses. Surface colours are the rgba8unorm albedo the
// gbuffer rasterizer stores (Math.round(x·255)/255).
//
// Three upstream properties the scenes are built around (docs/
// PORTING_PLAYBOOK.md §9):
//  - §9.5, a triangle exactly on a split plane of the acceleration bounds
//    can vanish from the grid. No mesh plane may sit on one: heights are
//    irregular, and the unit tests plot every micro-scene and assert that
//    all its triangles are in the grid.
//  - §9.6, chart-edge bands: albedo and emission are rasterized at texel
//    centers while the G-buffer samples half a texel further (the half-pixel
//    quirk), and the atlas is empty outside a chart. A bilinear lookup
//    within about half a texel of a hit surface's chart edge therefore
//    blends with empty texels — the surface reads partly transparent and
//    darker there (Godot behaves the same). The scenes inset their charts
//    by SAFE_INSET_TEXELS so that every lookup a hit can produce touches
//    valid texels only.
//  - §9.7, the lightmap accumulates each ray chunk into an rgba16f
//    target; round-to-nearest does not average out, so a constant value
//    drifts by a deterministic number of f16 units per chunk count (+16
//    ulp at 512 rays, −65 at 2048 with 4 rays per pass). The statistical
//    scenes use one ray chunk; `envChunked` reproduces the walk exactly.
//
// Ray origins are READ, not assumed (playbook §9.8). A texel's rays start
// at its G-buffer position, and that is not exactly the uv mapping (n + 1)/N
// of its chart: a rasterizer snaps vertex positions to a fixed-point grid
// (1/16 pixel on the verification box, Vulkan's minimum of 4 sub-pixel
// bits), so a chart corner moves by up to 1/32 texel — 0.38 % of the width
// of the 13-texel charts here. A view factor right at a rim is sensitive to
// exactly that. Every lightmap scene is therefore baked twice with the same
// options, and each texel's expectation is evaluated at its G-buffer
// position.

(async () => {
  'use strict';
  const Z_TEXEL = 6; // no single texel further than this from its expectation…
  const Z_MEAN = 6; // … nor the mean residual over all texels of a scene
  const EXACT_REL = 2e-3; // deterministic values: f16 storage + f32 math
  const BIT_EXACT_REL = 1e-6; // deterministic f16 values: the stored words must match
  /**
   * Chart inset in texels that keeps the bilinear lookups of a bounce on
   * valid texels (§9.6). Two atlases disagree by half a texel: albedo and
   * emission are rasterized at texel centers (n + ½), the G-buffer — and
   * with it light_source — samples at n + 1 (the half-pixel quirk), and
   * both are empty outside a chart. With the chart spanning [1.4, N − 1.4]
   * of an N-texel rect:
   *  - albedo/emission: texel 1 and N−2 have their centers just inside the
   *    chart, so a lookup inside it gives the empty texels 0 / N−1 at most
   *    a weight of 0.1, right at the edge;
   *  - light_source: a lookup is half a texel ahead of the hit. At the
   *    chart's low edge that is 0.9 the interior sample s = 2 and 0.1 the
   *    ring sample s = 1; at its high edge 0.9 the ring sample s = N − 1 and
   *    0.1 the sample beyond it. The ring samples sit 0.4 texels outside the
   *    chart, where the edge-expanded draw covers them (it pushes 0.45–0.71
   *    texels on the square quads here); the uncovered sample costs at most
   *    10 %, right at the edge.
   */
  const SAFE_INSET_TEXELS = 1.4;
  const FLOOR_TEXELS = 16; // the start surfaces' lightmaps (13 × 13 interior texels)
  const HIT_TEXELS = 32; // the hit surfaces' lightmaps

  /* ---------------------------------------------------------------- */
  /* reference math (pure — exposed for the unit tests)                 */
  /* ---------------------------------------------------------------- */

  /**
   * View factor from a differential surface element to a rectangle in a
   * plane PARALLEL to it at distance h. The rectangle spans x ∈ [x0, x1],
   * y ∈ [y0, y1] in the element's plane (signed: the element sits at the
   * origin, its normal towards the rectangle). Lambert's formula for the
   * rectangles around the foot point, added with signs.
   */
  function ffParallel(x0, x1, y0, y1, h) {
    const f = (ax, ay) => {
      const rx = Math.hypot(ax, h);
      const ry = Math.hypot(ay, h);
      return (ax / rx) * Math.atan2(ay, rx) + (ay / ry) * Math.atan2(ax, ry);
    };
    const g = (x, y) => Math.sign(x) * Math.sign(y) * f(Math.abs(x), Math.abs(y));
    return (g(x1, y1) - g(x0, y1) - g(x1, y0) + g(x0, y0)) / (2 * Math.PI);
  }

  /**
   * View factor to a rectangle in a plane PERPENDICULAR to the element's
   * plane, whose near edge lies in the element's plane: the element is at
   * distance d from that plane, the rectangle extends L along the shared
   * edge line (to one side of the element) and H away from the element's
   * plane. For L, H → ∞ this is the classic 1/4 per side.
   */
  function ffPerp(L, H, d) {
    const r = Math.hypot(d, H);
    return (Math.atan2(L, d) - (d / r) * Math.atan2(L, r)) / (2 * Math.PI);
  }

  /** The real spherical-harmonic basis of lm_compute.glsl's probe kernel. */
  function shBasis(x, y, z) {
    return [
      0.282095,
      0.488603 * y,
      0.488603 * z,
      0.488603 * x,
      1.092548 * x * y,
      1.092548 * y * z,
      0.315392 * (3 * z * z - 1),
      1.092548 * x * z,
      0.546274 * (x * x - y * y),
    ];
  }

  /**
   * Quadrature over the cosine-weighted hemisphere about +y (stratified in
   * the generator's own parametrization: cos²θ uniform, φ uniform). Returns
   * the mean of `fn(dir)` — a probability when fn is 0/1.
   */
  function cosineHemisphere(n, fn) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const ct = Math.sqrt(1 - (i + 0.5) / n);
      const st = Math.sqrt((i + 0.5) / n);
      for (let j = 0; j < n; j++) {
        const phi = (2 * Math.PI * (j + 0.5)) / n;
        sum += fn([st * Math.cos(phi), ct, st * Math.sin(phi)]);
      }
    }
    return sum / (n * n);
  }

  /**
   * g(μ) = P_{d' ~ cosine lobe about d}[d'·n ≥ 0] for a ray d that met a
   * surface of normal n at d·n = μ — the probability that the kernel's
   * "keep going forward" lobe after a front-face transparency event heads
   * away from the surface again (the lobe is about the previous RAY, not
   * the normal). Only the tilt μ matters; g(1) = 1, g(0) = 1/2.
   */
  function escapeTable(size = 256) {
    const table = new Float64Array(size + 1);
    const m = 256;
    for (let k = 0; k <= size; k++) {
      const mu = k / size;
      const s = Math.sqrt(Math.max(0, 1 - mu * mu));
      let away = 0;
      for (let i = 0; i < m; i++) {
        const ct = Math.sqrt(1 - (i + 0.5) / m);
        const st = Math.sqrt((i + 0.5) / m);
        for (let j = 0; j < m; j++) {
          const phi = (2 * Math.PI * (j + 0.5)) / m;
          // d = (s, μ, 0), t1 = (μ, −s, 0), t2 = (0, 0, 1): d'·n = ct·μ − st·s·cosφ
          if (ct * mu - st * s * Math.cos(phi) >= 0) away++;
        }
      }
      table[k] = away / (m * m);
    }
    const lookup = (mu) => {
      const x = Math.min(1, Math.max(0, mu)) * size;
      const i = Math.min(size - 1, Math.floor(x));
      return table[i] + (table[i + 1] - table[i]) * (x - i);
    };
    return { table, lookup };
  }

  /**
   * Reference for a probe at the centre of a cube (half-size s) whose +y
   * face answers with its radiance and whose other faces are black: for
   * each SH coefficient the mean of Y_lm and of Y_lm² over uniform sphere
   * directions (first and second moments), and the face's solid angle. The
   * kernel's estimate is 4 × the sample mean over its rays.
   */
  function cubeFaceMoments(s = 1, n = 200) {
    const sum = new Float64Array(9);
    const sum2 = new Float64Array(9);
    let solidAngle = 0;
    const cell = (2 * s) / n;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const a = -s + (i + 0.5) * cell;
        const b = -s + (j + 0.5) * cell;
        const r = Math.hypot(a, s, b);
        const w = (s * cell * cell) / (r * r * r); // cosθ / r² dA
        solidAngle += w;
        const y = shBasis(a / r, s / r, b / r);
        for (let l = 0; l < 9; l++) {
          sum[l] += y[l] * w;
          sum2[l] += y[l] * y[l] * w;
        }
      }
    }
    return {
      solidAngle,
      mean: Array.from(sum, (v) => v / (4 * Math.PI)),
      second: Array.from(sum2, (v) => v / (4 * Math.PI)),
    };
  }

  /** The albedo the gbuffer rasterizer stores for a material colour: rgba8unorm. */
  const q8 = (x) => Math.max(0, Math.min(255, Math.round(x * 255))) / 255;

  /** float32 → binary16, round-to-nearest-even, as the 16 stored bits (what an rgba16f imageStore does). */
  function f16Word(x) {
    const view = new DataView(new ArrayBuffer(4));
    view.setFloat32(0, Math.fround(x));
    const bits = view.getUint32(0);
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    let mantissa = bits & 0x7fffff;
    if (exponent === 0xff) return sign | 0x7c00 | (mantissa === 0 ? 0 : 0x200);
    const e = exponent - 127 + 15;
    if (e >= 31) return sign | 0x7c00;
    if (e <= 0) {
      if (e < -10) return sign; // less than half the smallest subnormal
      mantissa |= 0x800000;
      const shift = 14 - e;
      let half = mantissa >>> shift;
      const rest = mantissa & ((1 << shift) - 1);
      const mid = 1 << (shift - 1);
      if (rest > mid || (rest === mid && (half & 1) !== 0)) half++;
      return sign | half; // may round up into the smallest normal
    }
    let half = mantissa >>> 13;
    const rest = mantissa & 0x1fff;
    if (rest > 0x1000 || (rest === 0x1000 && (half & 1) !== 0)) half++;
    return sign | ((e << 10) + half); // a mantissa carry (half == 0x400) lands on the next exponent
  }

  /** The float32 value of a binary16 word. */
  function wordToF32(word) {
    const sign = (word & 0x8000) !== 0 ? -1 : 1;
    const e = (word >> 10) & 0x1f;
    const m = word & 0x3ff;
    if (e === 0) return sign * m * 2 ** -24;
    if (e === 31) return m ? Number.NaN : sign * Infinity;
    return sign * (1 + m / 1024) * 2 ** (e - 15);
  }

  const f16 = (x) => wordToF32(f16Word(x));

  /** One f16 unit in the last place of x (binary16 has a 10-bit mantissa). */
  const ulp16 = (x) => 2 ** (Math.floor(Math.log2(Math.max(Math.abs(x), 1e-12))) - 10);

  /**
   * The lightmap's accumulation across ray chunks for a path that always
   * returns `value` (§9.7): per chunk `accum = f16(accum + chunkSum /
   * ray_count)` with chunkSum = rays × value — exactly the kernel's
   * arithmetic (lm_secondary.wgsl), including a short last chunk.
   */
  function f16Accumulated(value, rays, raysPerPass) {
    let accum = 0;
    for (let from = 0; from < rays; from += raysPerPass) {
      const count = Math.min(raysPerPass, rays - from);
      accum = f16(accum + Math.fround(Math.fround(count * value) / rays));
    }
    return accum;
  }

  /** A chart inset by SAFE_INSET_TEXELS on every side of an n-texel lightmap. */
  const safeChart = (n) => {
    const e = SAFE_INSET_TEXELS / n;
    return { u0: e, v0: e, u1: 1 - e, v1: 1 - e };
  };

  /**
   * Face i's cell of the 3×2 chart grid of an n-texel lightmap, inset so
   * that the lookups of a bounce stay on valid texels (as `safeChart` does
   * for a whole lightmap): the inset is measured on the texel grid — the
   * chart starts at the first integer texel inside the cell plus
   * SAFE_INSET_TEXELS, and ends at the last integer texel inside it minus
   * SAFE_INSET_TEXELS.
   */
  function faceChart(i, n) {
    const col = i % 3;
    const row = Math.floor(i / 3);
    return {
      u0: (Math.floor((col * n) / 3) + SAFE_INSET_TEXELS) / n,
      u1: (Math.ceil(((col + 1) * n) / 3) - SAFE_INSET_TEXELS) / n,
      v0: (Math.floor((row * n) / 2) + SAFE_INSET_TEXELS) / n,
      v1: (Math.ceil(((row + 1) * n) / 2) - SAFE_INSET_TEXELS) / n,
    };
  }

  /**
   * Moments of what one ray adds to the SH lightmap layers of a texel whose
   * rays only ever see the panorama (lm_secondary.wgsl, USE_SH_LIGHTMAPS):
   * X_j = c_j(dir)·L(dir) with c = (¼, dir.y, dir.z, dir.x) and L the
   * panorama colour of the direction. Per channel: mean = E[X_j], second =
   * E[X_j²] and cross = E[X_0·X_j] (j = 0 … 3), by the stratified quadrature
   * of the cosine lobe.
   */
  function shLightmapMoments(color, n = 400) {
    const mean = Array.from({ length: 4 }, () => [0, 0, 0]);
    const second = Array.from({ length: 4 }, () => [0, 0, 0]);
    const cross = Array.from({ length: 4 }, () => [0, 0, 0]);
    for (let i = 0; i < n; i++) {
      const ct = Math.sqrt(1 - (i + 0.5) / n);
      const st = Math.sqrt((i + 0.5) / n);
      for (let j = 0; j < n; j++) {
        const phi = (2 * Math.PI * (j + 0.5)) / n;
        const d = [st * Math.cos(phi), ct, st * Math.sin(phi)];
        const light = color(d);
        const c = [0.25, d[1], d[2], d[0]];
        const x = c.map((cj) => light.map((l) => l * cj));
        for (let k = 0; k < 4; k++) {
          for (let ch = 0; ch < 3; ch++) {
            mean[k][ch] += x[k][ch] / (n * n);
            second[k][ch] += (x[k][ch] * x[k][ch]) / (n * n);
            cross[k][ch] += (x[0][ch] * x[k][ch]) / (n * n);
          }
        }
      }
    }
    return { mean, second, cross };
  }

  /**
   * Moments of the probe kernel's basis over the directions a uniform-sphere
   * ray can take and that satisfy `indicator(dir)`: mean[j] = ⟨Y_j·1⟩ and
   * second[j] = ⟨Y_j²·1⟩ over the whole sphere (a stratified quadrature:
   * uniform in cosθ and in φ). A probe's rays return a constant there and
   * nothing elsewhere, so its coefficient j is 4·E·mean[j] with variance
   * 16·E²·second[j] − mean² per ray. n = 500: the indicator's edge costs
   * about 0.1 % of a mean — far below the Monte-Carlo error of a bake.
   */
  function sphereIndicatorMoments(indicator, n = 500) {
    const mean = new Float64Array(9);
    const second = new Float64Array(9);
    for (let i = 0; i < n; i++) {
      const u = -1 + (2 * (i + 0.5)) / n; // cosθ, uniform
      const st = Math.sqrt(Math.max(0, 1 - u * u));
      for (let j = 0; j < n; j++) {
        const phi = (2 * Math.PI * (j + 0.5)) / n;
        const d = [st * Math.cos(phi), u, st * Math.sin(phi)];
        if (!indicator(d)) continue;
        const y = shBasis(d[0], d[1], d[2]);
        for (let k = 0; k < 9; k++) {
          mean[k] += y[k] / (n * n);
          second[k] += y[k] * y[k] / (n * n);
        }
      }
    }
    return { mean: Array.from(mean), second: Array.from(second) };
  }

  /**
   * Standard deviation per channel of the mean of N samples that take
   * `values[i]` with probability `probabilities[i]` (the Monte-Carlo error
   * of a texel whose rays have a handful of discrete outcomes).
   */
  function multiOutcome(probabilities, values, N) {
    const mean = values[0].map((_, c) => probabilities.reduce((sum, p, i) => sum + p * values[i][c], 0));
    return mean.map((m, c) =>
      Math.sqrt(Math.max(0, probabilities.reduce((sum, p, i) => sum + p * (values[i][c] - m) ** 2, 0)) / N),
    );
  }

  /** The two-outcome case: `a` w.p. p, else `b`. */
  function twoOutcome(p, a, b, N) {
    return multiOutcome([p, 1 - p], [a, b], N);
  }

  // The reference math is pure: expose it before anything needs a page, for
  // the unit tests (packages/core/test/m4-selfcheck-harness.test.ts).
  globalThis.__lightmapperM4Selfcheck = {
    ffParallel, ffPerp, shBasis, cosineHemisphere, escapeTable, cubeFaceMoments, q8,
    f16Word, wordToF32, f16, f16Accumulated, ulp16, safeChart, faceChart,
    multiOutcome, twoOutcome, shLightmapMoments, sphereIndicatorMoments,
  };

  const dbg = globalThis.window.__lightmapperDebug;
  if (!dbg) return JSON.stringify({ error: 'no debug hook (window.__lightmapperDebug)' });
  const { BakeScene, bakeGBuffer, bakeIndirectLight, f16ToF32 } = dbg;

  /* ---------------------------------------------------------------- */
  /* vector helpers                                                    */
  /* ---------------------------------------------------------------- */
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const r3 = (v) => v.map((x) => +x.toFixed(5));

  /* ---------------------------------------------------------------- */
  /* fixture-style mesh builders (mirror demos/cornell/src/fixture.ts)  */
  /* ---------------------------------------------------------------- */

  /**
   * `p00, p10, p11, p01` is the chart order (u right, v up). Seen from the
   * side where that order reads naturally the loop is counter-clockwise, so
   * the right-hand-rule normal points AT that viewer; Godot's front faces
   * are clockwise, so each triangle is emitted reversed and the front
   * normal points at that viewer too. With `flip`, the front normal points
   * away from it instead.
   */
  function pushQuad(mesh, q, chart, flip) {
    const uvs = [[chart.u0, chart.v0], [chart.u1, chart.v0], [chart.u1, chart.v1], [chart.u0, chart.v1]];
    const tris = flip ? [[0, 1, 2], [0, 2, 3]] : [[0, 2, 1], [0, 3, 2]];
    for (const tri of tris) {
      for (const k of tri) {
        mesh.positions.push(...q[k]);
        mesh.uv2.push(...uvs[k]);
      }
    }
  }

  const quadMesh = (q, n, flip = false) => {
    const mesh = { positions: [], uv2: [] };
    pushQuad(mesh, q, safeChart(n), flip);
    return { positions: new Float32Array(mesh.positions), uv2: new Float32Array(mesh.uv2) };
  };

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

  const boxMesh = (c, hx, hy, hz, n, flip = false) => {
    const mesh = { positions: [], uv2: [] };
    boxFaces(c, hx, hy, hz).forEach((face, i) => pushQuad(mesh, face, faceChart(i, n), flip));
    return { positions: new Float32Array(mesh.positions), uv2: new Float32Array(mesh.uv2) };
  };

  /** A horizontal rectangle at height y, centred at (cx, cz). `up`: its front normal is +y (else −y). */
  const plate = (cx, y, cz, hx, hz, up) =>
    up
      ? [[cx - hx, y, cz + hz], [cx + hx, y, cz + hz], [cx + hx, y, cz - hz], [cx - hx, y, cz - hz]] // u = +x, v = −z
      : [[cx - hx, y, cz - hz], [cx + hx, y, cz - hz], [cx + hx, y, cz + hz], [cx - hx, y, cz + hz]]; // u = +x, v = +z

  /** An rgba8 + rgbah image pair of one uniform colour (exact albedo control). */
  const uniformImages = (n, r, g, b, a) => ({
    albedoOnUv2: { width: n, height: n, data: new Uint8Array(n * n * 4).map((_, i) => [r, g, b, a][i % 4]) },
    emissionOnUv2: { width: n, height: n, data: new Uint16Array(n * n * 4) },
  });

  /**
   * An equirect panorama (linear rgb per pixel) from a per-direction colour:
   * u = (atan2(x, z) − π + 2π)/2π (u = 0.5 ↔ +x, u = 0 ↔ +z, u = 0.25 ↔ −z),
   * v = acos(y)/π (row 0 = up) — trace_environment_color's own mapping.
   */
  function panorama(width, height, color) {
    const data = new Float32Array(width * height * 3);
    for (let y = 0; y < height; y++) {
      const v = (y + 0.5) / height;
      const st = Math.sin(Math.PI * v);
      const dy = Math.cos(Math.PI * v);
      for (let x = 0; x < width; x++) {
        const u = (x + 0.5) / width;
        const theta = 2 * Math.PI * u - Math.PI;
        data.set(color([st * Math.sin(theta), dy, st * Math.cos(theta)], u, v), (y * width + x) * 3);
      }
    }
    return { width, height, data };
  }

  const constantEnv = (color) => ({ panorama: { width: 8, height: 4, data: new Float32Array(8 * 4 * 3).map((_, i) => color[i % 3]) } });

  /** ENV as the kernel sees it: stored in an rgba16f panorama. */
  const ENV = [0.4, 0.2, 0.6].map(f16); // the panorama colour of the lightmap scenes' misses
  const A128 = 128 / 255;

  /* ---------------------------------------------------------------- */
  /* checking machinery                                                */
  /* ---------------------------------------------------------------- */
  const newReport = () => ({
    checked: 0,
    mismatches: 0,
    zSum: [0, 0, 0],
    zMean: [0, 0, 0],
    maxAbsZ: 0,
    meanGot: [0, 0, 0],
    meanWant: [0, 0, 0],
    maxRelMean: 0,
    worst: null,
  });

  /**
   * Record one sample (a texel, or one probe coefficient's rgb) against its
   * expectation. `sd` is the standard deviation of the estimate per channel
   * (0 = deterministic → compared with the relative tolerance `rel`).
   */
  function record(st, where, got, want, sd, rel = EXACT_REL) {
    let bad = false;
    let worstZ = 0;
    for (let c = 0; c < 3; c++) {
      st.meanGot[c] += got[c];
      st.meanWant[c] += want[c];
      if (sd[c] > 0) {
        const z = (got[c] - want[c]) / sd[c];
        if (!Number.isFinite(z)) bad = true; // a broken expectation must not pass silently
        st.zSum[c] += z;
        st.maxAbsZ = Math.max(st.maxAbsZ, Math.abs(z));
        if (Math.abs(z) > Z_TEXEL && Math.abs(z) > Math.abs(worstZ)) {
          bad = true;
          worstZ = z;
        }
      } else if (Math.abs(got[c] - want[c]) > rel * Math.max(Math.abs(want[c]), 1e-3)) {
        bad = true;
      }
    }
    st.checked++;
    if (bad) {
      st.mismatches++;
      if (!st.worst) {
        st.worst = {
          where: where.map((v) => (typeof v === 'number' ? +v.toFixed(4) : v)),
          got: r3(got),
          want: r3(want),
          sd: r3(sd),
          z: +worstZ.toFixed(2),
        };
      }
    }
  }

  function finish(st) {
    const n = Math.max(1, st.checked);
    st.zMean = st.zSum.map((z) => +(z / Math.sqrt(n)).toFixed(3));
    const meanGot = st.meanGot.map((v) => v / n);
    const meanWant = st.meanWant.map((v) => v / n);
    st.maxRelMean = +Math.max(...meanGot.map((g, c) => Math.abs(g - meanWant[c]) / Math.max(Math.abs(meanWant[c]), 1e-6))).toFixed(4);
    st.meanGot = r3(meanGot);
    st.meanWant = r3(meanWant);
    delete st.zSum;
    st.ok = st.mismatches === 0 && st.zMean.every((z) => Math.abs(z) <= Z_MEAN);
    return st;
  }

  const texel = (img, x, y) => {
    const i = (y * img.width + x) * 4;
    return [f16ToF32(img.data[i]), f16ToF32(img.data[i + 1]), f16ToF32(img.data[i + 2]), f16ToF32(img.data[i + 3])];
  };

  /** Bilinear position on a rectangle given through its chart corners p00, p10, p11, p01. */
  const onQuad = (q, tu, tv) =>
    add(add(scale(q[0], (1 - tu) * (1 - tv)), scale(q[1], tu * (1 - tv))), add(scale(q[2], tu * tv), scale(q[3], (1 - tu) * tv)));

  /**
   * Visit every interior texel of a start surface's chart (a rectangle
   * mapped onto a safeChart) with its G-buffer position P (rgba32f, the
   * origin of its rays; §9.8). Texels whose uv sample (n + 1) / N (the
   * half-pixel uv_offset quirk) falls outside the chart are skipped: their
   * position is extrapolated by the edge-expanded draw, and a lookup on
   * them could touch empty texels (§9.6).
   */
  function forEachFloorTexel(result, gbuffer, meshIndex, quad, n, visit) {
    const rect = result.meshRects[meshIndex];
    const position = gbuffer.position[rect.slice].data;
    const [W, H] = result.atlasSize;
    const ox = rect.offset[0] * W, oy = rect.offset[1] * H, lw = rect.scale[0] * W, lh = rect.scale[1] * H;
    const chart = safeChart(n);
    for (let y = Math.ceil(oy); y < Math.floor(oy + lh); y++) {
      for (let x = Math.ceil(ox); x < Math.floor(ox + lw); x++) {
        const tu = ((x + 1 - ox) / lw - chart.u0) / (chart.u1 - chart.u0);
        const tv = ((y + 1 - oy) / lh - chart.v0) / (chart.v1 - chart.v0);
        if (tu < 0 || tu > 1 || tv < 0 || tv > 1) continue; // edge-expansion ring
        const i = (y * W + x) * 4;
        visit([position[i], position[i + 1], position[i + 2]], x, y);
      }
    }
  }

  function checkFloor(report, result, gbuffer, meshIndex, quad, n, expected) {
    const img = result.lightmap[result.meshRects[meshIndex].slice];
    forEachFloorTexel(result, gbuffer, meshIndex, quad, n, (P, x, y) => {
      const where = [x, y, P.map((v) => +v.toFixed(3))];
      const got = texel(img, x, y);
      if (got[3] < 0.5) {
        report.checked++;
        report.mismatches++;
        if (!report.worst) report.worst = { where, got: 'uncovered texel' };
        return;
      }
      const { want, sd } = expected(P);
      record(report, where, got, want, sd);
    });
    return finish(report);
  }

  /**
   * The sd of a texel's Monte-Carlo estimate widened by what is not
   * sampling noise: the final f16 store (round-to-nearest, half an ulp) and
   * a small systematic floor (`slack`, relative) for the residual
   * finiteness of the reference geometry.
   */
  const withRounding = (want, sd, slack = 0.002) =>
    sd.map((s, c) => Math.hypot(s, ulp16(want[c]) / Math.sqrt(12), slack * Math.abs(want[c])));

  /** For a deterministic per-ray value v (every ray returns v): L0 = 4·0.282095·v exactly, the rest noise around 0. */
  const probeConstant = (v) => ({
    mean: [scale(v, 4 * 0.282095), ...Array(8).fill([0, 0, 0])],
    sd: [[0, 0, 0], ...Array(8).fill(v.map((x) => (2 * x) / Math.sqrt(Math.PI * 2048)))],
  });

  /** Score one probe's nine coefficients against per-coefficient means and standard deviations. */
  function scoreProbe(sh9, probe, mean, sd, slack = 0) {
    const report = newReport();
    for (let l = 0; l < 9; l++) {
      const w = mean[l], s = sd[l];
      record(
        report,
        [l],
        Array.from(sh9.subarray(probe * 27 + l * 3, probe * 27 + l * 3 + 3)),
        w,
        s.map((x, c) => (x > 0 ? Math.hypot(x, slack * Math.abs(w[c])) : 0)),
      );
    }
    return finish(report);
  }

  /* ---------------------------------------------------------------- */
  /* Part 1 — the autorun fixture bake                                 */
  /* ---------------------------------------------------------------- */
  function fixtureCheck(r) {
    const out = {};
    const CH = 0.02;
    const CW = 0.96; // the fixture's FULL_CHART
    const sweep = (img) => {
      let lit = 0, bad = 0, worst = null;
      for (let i = 0; i < img.data.length; i += 4) {
        if (f16ToF32(img.data[i + 3]) < 0.5) continue;
        lit++;
        for (let c = 0; c < 3; c++) {
          const x = f16ToF32(img.data[i + c]);
          if (!(Number.isFinite(x) && x >= 0)) {
            bad++;
            if (!worst) worst = { texel: i / 4, c, x: String(x) };
          }
        }
      }
      return { lit, bad, worst };
    };

    // indirect = total − direct may dip a few f16 units below zero where it
    // is ~0 (the difference of two readbacks): allow 2^-9 of the direct light.
    let negative = 0, lit = 0, sum = [0, 0, 0];
    for (let s = 0; s < r.atlasSlices; s++) {
      out['sweepTotal' + s] = sweep(r.lightmap[s]);
      out['sweepDirect' + s] = sweep(r.directLight[s]);
      const total = r.lightmap[s].data, direct = r.directLight[s].data;
      for (let i = 0; i < total.length; i += 4) {
        if (f16ToF32(total[i + 3]) < 0.5) continue;
        lit++;
        for (let c = 0; c < 3; c++) {
          const d = f16ToF32(direct[i + c]);
          const ind = f16ToF32(total[i + c]) - d;
          if (ind < -Math.pow(2, -9) * Math.max(d, 1)) negative++;
          else sum[c] += Math.max(0, ind);
        }
      }
    }
    out.indirect = { lit, negative, mean: r3(scale(sum, 1 / Math.max(1, lit))) };

    const [W, H] = r.atlasSize;
    /** Mean indirect rgb of the texels of a mesh's chart that pass `test(P)` (3 texels clear of the chart edge). */
    const region = (meshIndex, quad, test) => {
      const rect = r.meshRects[meshIndex];
      const img = r.lightmap[rect.slice], dir = r.directLight[rect.slice];
      const ox = rect.offset[0] * W, oy = rect.offset[1] * H, lw = rect.scale[0] * W, lh = rect.scale[1] * H;
      let n = 0, dark = 0;
      const s = [0, 0, 0];
      for (let y = Math.ceil(oy) + 3; y < Math.floor(oy + lh) - 3; y++) {
        for (let x = Math.ceil(ox) + 3; x < Math.floor(ox + lw) - 3; x++) {
          const P = onQuad(quad, ((x + 1 - ox) / lw - CH) / CW, ((y + 1 - oy) / lh - CH) / CW);
          if (!test(P)) continue;
          const i = (y * W + x) * 4;
          if (f16ToF32(img.data[i + 3]) < 0.5) continue;
          n++;
          const ind = [0, 1, 2].map((c) => f16ToF32(img.data[i + c]) - f16ToF32(dir.data[i + c]));
          if (Math.max(...ind) < 1e-3) dark++;
          for (let c = 0; c < 3; c++) s[c] += Math.max(0, ind[c]);
        }
      }
      return { texels: n, dark, meanIndirect: r3(scale(s, 1 / Math.max(1, n))) };
    };
    // Floor (mesh 0): u = +x, v = −z. The strips keep clear of the two boxes'
    // footprints (x ∈ [−1.65, −0.65] × z ∈ [−2.05, −1.05] and [0.35, 1.75] × [0.75, 2.15]).
    const floor = [[-2, 0, 2.5], [2, 0, 2.5], [2, 0, -2.5], [-2, 0, -2.5]];
    out.nearRed = region(0, floor, (P) => P[0] > -1.9 && P[0] < -1.5 && P[2] > -0.6 && P[2] < 2.0);
    out.centre = region(0, floor, (P) => Math.abs(P[0]) < 0.3 && Math.abs(P[2]) < 0.6);
    out.nearGreen = region(0, floor, (P) => P[0] > 1.5 && P[0] < 1.9 && P[2] > -2.0 && P[2] < 0.5);
    // The ceiling (mesh 1, u = +x, v = +z) faces the lit floor.
    out.ceiling = region(1, [[-2, 3, -2.5], [2, 3, -2.5], [2, 3, 2.5], [-2, 3, 2.5]], () => true);

    const probes = r.probes;
    if (probes === null) {
      out.probes = { error: 'the bake returned no probes' };
    } else {
      // Where a probe sits decides what it can see. Mirrors fixture.ts: the
      // closed room and the three closed boxes in it (the third is the
      // emissive lamp, which no lattice point falls in).
      const ROOM = { hx: 2, hy: 1.5, hz: 2.5 };
      const SOLIDS = [
        { c: [-1.15, 1.0, -1.55], h: [0.5, 1.0, 0.5] },
        { c: [1.05, 0.35, 1.45], h: [0.7, 0.35, 0.7] },
        { c: [0, 2.9, 0], h: [0.45, 0.06, 0.45] },
      ];
      const inSolid = (x, y, z) =>
        SOLIDS.some((b) => Math.abs(x - b.c[0]) <= b.h[0] && Math.abs(y - b.c[1]) <= b.h[1] && Math.abs(z - b.c[2]) <= b.h[2]);
      const inRoom = (x, y, z) => Math.abs(x) < ROOM.hx && y > 0 && y < 2 * ROOM.hy && Math.abs(z) < ROOM.hz;

      // What a probe can see through an opaque surface. Three upstream
      // mechanisms apply here, the first two pinned by micro-scenes: a path
      // starts at position + ray·bias and skips every surface within the bias
      // of that origin, so a probe less than 2·bias from the room's air looks
      // in through the wall (probeBiasThroughWall; the lattice puts its
      // huggers 0.01/√2 behind the walls and the floor); of two coplanar
      // faces the front one wins, so the boxes, closed and standing on the
      // floor, show the floor through their bottoms (probeCoplanarFloor); and
      // a hit within half a lightmap texel of a wall's rim reads the empty
      // gutter beside its chart — partly transparent, the §9.6 band — so even
      // a probe clear of the room catches a faint leak through the walls. No
      // probe outside the room is exactly black, then. What must hold is that
      // it stays a leak, far below the room's own probes.
      const BIAS = 0.01; // Godot's default ray bias (BakeGBufferOptions.bias)
      // … and at exactly 2·bias the cone of directions that could look in
      // closes; the margin only keeps a float ulp from deciding.
      const REACH = 2 * BIAS * 1.001;
      const distanceToRoom = (x, y, z) =>
        Math.hypot(
          Math.max(Math.abs(x) - ROOM.hx, 0),
          Math.max(-y, 0),
          Math.max(y - 2 * ROOM.hy, 0),
          Math.max(Math.abs(z) - ROOM.hz, 0),
        );

      const count = probes.positions.length / 3;
      let inside = 0, insideDark = 0, solid = 0, solidLargest = 0, outsideClear = 0, clearLargest = 0, outsideNear = 0, nearLargest = 0, nonFinite = 0;
      let red = 0, redG = 0, green = 0, greenR = 0;
      const roomL0 = [];
      for (let p = 0; p < count; p++) {
        const x = probes.positions[p * 3], y = probes.positions[p * 3 + 1], z = probes.positions[p * 3 + 2];
        const sh = Array.from(probes.sh9.subarray(p * 27, p * 27 + 27));
        if (!sh.every(Number.isFinite)) nonFinite++;
        const largest = Math.max(...sh.map(Math.abs));
        if (inSolid(x, y, z)) {
          // enclosed by the box's own back faces — opaque, and these boxes
          // emit nothing — except through the bottom, which is the floor
          solid++;
          solidLargest = Math.max(solidLargest, largest);
        } else if (inRoom(x, y, z)) {
          inside++;
          const l0 = Math.max(sh[0], sh[1], sh[2]);
          if (l0 <= 0) insideDark++;
          roomL0.push(l0);
          if (x < -0.7) { red += sh[0]; redG += sh[1]; }
          if (x > 0.7) { green += sh[1]; greenR += sh[0]; }
        } else if (distanceToRoom(x, y, z) < REACH) {
          // within twice the ray bias of the room's air: a cone of directions
          // skips the wall in between and starts inside it
          outsideNear++;
          nearLargest = Math.max(nearLargest, largest);
        } else {
          // clear of the room: only the rim band can let anything through
          outsideClear++;
          clearLargest = Math.max(clearLargest, largest);
        }
      }
      roomL0.sort((a, b) => a - b);
      out.probes = {
        count,
        inside,
        insideDark,
        solid,
        solidLargest,
        outsideClear,
        clearLargest,
        outsideNear,
        nearLargest,
        nonFinite,
        roomMedian: r3([roomL0[roomL0.length >> 1] ?? 0])[0],
        redSideR: +red.toFixed(3),
        redSideG: +redG.toFixed(3),
        greenSideG: +green.toFixed(3),
        greenSideR: +greenR.toFixed(3),
        rayCount: r.probeRayCount,
        bias: BIAS,
        // a probe this close to the room's air may see through a wall
        reach: REACH,
      };
    }
    out.rayCount = r.rayCount;
    out.atlas = r.atlasSize;
    out.slices = r.atlasSlices;
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Part 2 — micro-scenes                                             */
  /* ---------------------------------------------------------------- */

  // ḡ = E[g(d·y)] for rays leaving a floor (normal +y), integrated once.
  const escape = escapeTable(256);
  const gbar = cosineHemisphere(512, (d) => escape.lookup(d[1]));

  const ENV_UP = [1, 0.5, 0.25];
  const ENV_DOWN = [0.25, 0.5, 1];
  const ENV_LEFT = [0.2, 0.8, 0.4];
  const ENV_RIGHT = [0.9, 0.3, 0.2];
  const COS30 = Math.cos(Math.PI / 6);
  const SIN30 = Math.sin(Math.PI / 6);

  /** The split of the envSplit scene: sky.x = cosβ·d.x − sinβ·d.y > 0 (β = 30°), the same for every floor texel. */
  const P_RIGHT = cosineHemisphere(1024, (d) => (COS30 * d[0] - SIN30 * d[1] > 0 ? 1 : 0));

  /**
   * Heights are irregular on purpose: no mesh plane may sit on a split
   * plane of the acceleration bounds (§9.5) — a quad exactly on one can
   * vanish from the grid, and Godot bakes on without it.
   */
  const WALL_SCENE = {
    floor: plate(30, 0, 0, 30, 30, true), // x ∈ [0, 60], z ∈ [−30, 30] (u = +x, v = −z)
    wall: [[0, 0, 30], [0, 0, -30], [0, 30, -30], [0, 30, 30]], // x = 0, facing +x, y ∈ [0, 30]
  };
  const PANEL_HEIGHT = 1.913; // emissivePanel (floor y = 0)
  const BACK_PANE_HEIGHT = 0.817; // backPane: pane / emissive ceiling above a floor
  const BACK_PANE_HALF = 6;
  const BACK_CEILING_HEIGHT = 1.913;
  const BACK_CEILING_HALF = 40;
  const FRONT_PANE_HEIGHT = 0.913; // frontPane: pane above a floor, open sky above it

  const SINGLE_CHUNK = { bounces: 1, quality: 'high', raysPerPass: 512 }; // statistics without the f16 chunk drift
  /** Godot's default chunking (4 rays per pass): the drift of §9.7 is ~30 f16 units at 512 rays. */
  const CHUNKED = { bounces: 1, quality: 'high' };
  const CHUNK_DRIFT_ULPS = 48;

  const LIGHTMAP_SCENES = {
    litWall: {
      note: 'a lit coloured wall beside an unlit floor: 1st bounce = view factor × albedo × light_source, misses take the panorama colour',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(WALL_SCENE.floor, FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        s.addMesh({ ...quadMesh(WALL_SCENE.wall, HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [0.8, 0.3, 0.1] } });
        s.addDirectionalLight({ direction: [-1, 0, 0], energy: 1, color: [1, 1, 1] });
        s.setEnvironment(constantEnv(ENV));
        return s;
      },
      quad: WALL_SCENE.floor,
      n: FLOOR_TEXELS,
      /** hit value = albedo × light_source (energy 1 × n·l 1 × indirect_energy 1 × exposure) × bounce_indirect_energy */
      expected: (bie) => (P) => {
        const F = ffPerp(P[2] + 30, 30, P[0]) + ffPerp(30 - P[2], 30, P[0]);
        const hit = [q8(0.8), q8(0.3), q8(0.1)].map((c) => c * bie);
        return { want: add(scale(hit, F), scale(ENV, 1 - F)), hit, F };
      },
      sd: (N, e) => withRounding(add(scale(e.hit, e.F), scale(ENV, 1 - e.F)), twoOutcome(e.F, e.hit, ENV, N)),
      variants: {
        singleChunk: { options: SINGLE_CHUNK, bie: 1 },
        defaults: {
          options: CHUNKED,
          bie: 1,
          // 128 chunks: each store rounds to f16 (§9.7); allow the drift.
          chunked: true,
        },
        energyExposure: { options: { ...SINGLE_CHUNK, bounceIndirectEnergy: 2, exposureNormalization: 2 }, bie: 4 },
        tracedLights: { options: { ...SINGLE_CHUNK, textureForBounces: false }, bie: 1 },
      },
    },

    emissivePanel: {
      note: 'an emissive panel over a floor: emission gathering = view factor × emission × exposure',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        s.addMesh({ ...quadMesh(plate(0, PANEL_HEIGHT, 0, 5, 5, false), HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [0, 0, 0], emission: [2, 1, 0.5], emissionEnergy: 1 } });
        s.setEnvironment(constantEnv(ENV));
        return s;
      },
      options: { ...SINGLE_CHUNK, exposureNormalization: 1.5 },
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      expected: () => (P) => {
        const F = ffParallel(-5 - P[0], 5 - P[0], -5 - P[2], 5 - P[2], PANEL_HEIGHT);
        const hit = [3, 1.5, 0.75]; // emission × exposure_normalization
        return { want: add(scale(hit, F), scale(ENV, 1 - F)), hit, F };
      },
      sd: (N, e) => withRounding(e.want, twoOutcome(e.F, e.hit, ENV, N)),
    },

    backPane: {
      note: 'a transparent pane seen from behind: straight through with throughput × (1−a)(1−a+ac), then the emissive ceiling above it; rays that miss the pane still reach the ceiling — and the nearly horizontal ones clear that too and end in the black panorama',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        // Both face UP, so the floor's rays meet their back faces.
        s.addMesh({ ...quadMesh(plate(0, BACK_PANE_HEIGHT, 0, BACK_PANE_HALF, BACK_PANE_HALF, true), HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [A128, 1, 64 / 255], opacity: A128 } });
        s.addMesh({ ...quadMesh(plate(0, BACK_CEILING_HEIGHT, 0, BACK_CEILING_HALF, BACK_CEILING_HALF, true), HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 1 } });
        // Explicitly black, so that the third outcome does not depend on
        // what an unset environment defaults to.
        s.setEnvironment(constantEnv([0, 0, 0]));
        return s;
      },
      options: SINGLE_CHUNK,
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      expected: () => (P) => {
        // Three outcomes per ray. A ray through the pane keeps its direction
        // and lands well inside the ceiling (the pane is small and close,
        // the ceiling large and high), so "hits the pane" implies "reaches
        // the ceiling". Both are view factors: a cosine lobe's chance of
        // hitting a rectangle IS the rectangle's view factor.
        const F = ffParallel(-BACK_PANE_HALF - P[0], BACK_PANE_HALF - P[0], -BACK_PANE_HALF - P[2], BACK_PANE_HALF - P[2], BACK_PANE_HEIGHT);
        const C = ffParallel(-BACK_CEILING_HALF - P[0], BACK_CEILING_HALF - P[0], -BACK_CEILING_HALF - P[2], BACK_CEILING_HALF - P[2], BACK_CEILING_HEIGHT);
        const hit = [128 / 255, 1, 64 / 255].map((c) => (1 - A128) * (1 - A128 + A128 * c)); // × emission 1
        const ceiling = [1, 1, 1];
        const black = [0, 0, 0];
        const want = hit.map((h, c) => F * h + (C - F) * ceiling[c]);
        return { want, hit, ceiling, black, F, C };
      },
      sd: (N, e) => withRounding(e.want, multiOutcome([e.F, e.C - e.F, 1 - e.C], [e.hit, e.ceiling, e.black], N)),
    },

    frontPane: {
      note: 'a transparent pane seen from the front — keep going w.p. 1−a², reflect otherwise, Russian roulette; the keep-going lobe escapes upwards with a tabulated probability',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 100, 100, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        // Facing DOWN: the floor's rays meet its front face.
        s.addMesh({ ...quadMesh(plate(0, FRONT_PANE_HEIGHT, 0, 60, 60, false), HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [A128, A128, A128], opacity: A128 } });
        s.setEnvironment(constantEnv(ENV));
        return s;
      },
      options: SINGLE_CHUNK,
      quad: plate(0, 0, 0, 100, 100, true),
      n: FLOOR_TEXELS,
      expected: () => (P) => {
        const F = ffParallel(-60 - P[0], 60 - P[0], -60 - P[2], 60 - P[2], FRONT_PANE_HEIGHT);
        const a = A128;
        const T = 1 - a + a * a; // gray albedo c = a
        // Contribution of the rays that hit the pane: keep going w.p. 1−a²,
        // then escape upwards with probability g(d·y) — the lobe is about
        // the previous ray, so a texel near the pane's rim, which only
        // grazing rays reach, escapes less than one under its middle:
        // G(P) = E[g(d·y)·1(hit)], by quadrature. Survival (w.p. p = T)
        // and the 1/p throughput boost cancel. Reflected and returning
        // paths die on the floor (one bounce).
        const G = cosineHemisphere(360, (d) => (Math.abs(P[0] + (FRONT_PANE_HEIGHT * d[0]) / d[1]) <= 60 && Math.abs(P[2] + (FRONT_PANE_HEIGHT * d[2]) / d[1]) <= 60 ? escape.lookup(d[1]) : 0));
        const hit = scale(ENV, (1 - a * a) * T * G);
        return { want: add(hit, scale(ENV, 1 - F)), hit, F, T, a };
      },
      sd: (N, e) => {
        // Two nested lotteries per ray: hit the pane, then its contribution
        // X (0 unless keep-going, escaping and surviving). Var = E[X²] −
        // E[X]² over all rays; for the hits E[X²] = E[X]·ENV·(T/p), the
        // same expectation times the squared boosted value (T/p = 1 here).
        const second = e.hit.map((x, c) => x * ENV[c] + (1 - e.F) * ENV[c] * ENV[c]);
        const sd = second.map((x, c) => Math.sqrt(Math.max(0, x - e.want[c] * e.want[c]) / N));
        return withRounding(e.want, sd);
      },
    },

    envBands: {
      note: 'panorama mapping: up/down bands — no rotation gives exactly the "up" colour, a rotation that turns the split vertical gives exactly half of each',
      build: (rotation) => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        s.setEnvironment({ panorama: panorama(256, 128, (d) => (d[1] > 0 ? ENV_UP : ENV_DOWN)), rotation });
        return s;
      },
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      variants: {
        identity: {
          options: { quality: 'low', bounces: 1, raysPerPass: 32 }, // one chunk: a single f16 store
          // Every ray goes up: v = acos(y)/π < ½ → the upper band.
          expected: () => () => ({ want: ENV_UP.map(f16), sd: [0, 0, 0] }),
          bitExact: true,
        },
        halfTurned: {
          options: SINGLE_CHUNK,
          rotation: [1, 0, 0, 0, 0, -1, 0, 1, 0], // columns c0, c1, c2: sky = (d.x, d.z, −d.y) → sky.y = d.z
          expected: () => () => ({ want: scale(add(ENV_UP.map(f16), ENV_DOWN.map(f16)), 0.5) }),
          sd: (N) => withRounding(scale(add(ENV_UP, ENV_DOWN), 0.5), twoOutcome(0.5, ENV_UP.map(f16), ENV_DOWN.map(f16), N)),
        },
      },
    },

    envChunked: {
      note: 'GODOT-QUIRK (§9.7): a constant value accumulated over ray chunks into rgba16f drifts by a deterministic number of f16 units — 8, 128 and 11 (the last one short) chunks, bit for bit',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        s.setEnvironment({ panorama: panorama(256, 128, (d) => (d[1] > 0 ? ENV_UP : ENV_DOWN)) });
        return s;
      },
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      variants: Object.fromEntries(
        [
          ['low', { quality: 'low', bounces: 1 }, 32, 4],
          ['high', { quality: 'high', bounces: 1 }, 512, 4],
          ['odd', { quality: 'low', bounces: 1, raysPerPass: 3 }, 32, 3],
        ].map(([variant, options, rays, raysPerPass]) => [
          variant,
          {
            options,
            raysPerPass,
            bitExact: true,
            // Every path returns ENV_UP; the kernel adds each chunk's mean
            // and stores f16 every time.
            expected: () => () => ({ want: ENV_UP.map(f16).map((v) => f16Accumulated(v, rays, raysPerPass)), sd: [0, 0, 0] }),
          },
        ]),
      ),
    },

    shLightmaps: {
      note: 'SH lightmaps (LightmapGI.directional): each ray adds light × (¼, dir.y, dir.z, dir.x) to four layers; lm_pack_l1 keeps L0 and stores L1 as ratios of 8·L0 on a 0.5-centred scale — all four packed layers against their moments',
      build: (rotation) => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        s.setEnvironment({ panorama: panorama(256, 128, (d) => (d[1] > 0 ? ENV_UP : ENV_DOWN)), rotation });
        return s;
      },
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      variants: {
        // Unrotated: a floor's rays all take the "up" colour, so L0 is
        // deterministic and the L1 ratios have a closed-form error.
        up: {
          options: { quality: 'low', bounces: 1, raysPerPass: 32, bakeDirectionalSH: true },
          color: () => ENV_UP,
        },
        // sky.y = dir.z: the colour flips with the sign of dir.z, which is
        // itself an L1 coefficient.
        halfTurned: {
          options: { ...SINGLE_CHUNK, bakeDirectionalSH: true },
          rotation: [1, 0, 0, 0, 0, -1, 0, 1, 0],
          color: (d) => (d[2] > 0 ? ENV_UP : ENV_DOWN),
        },
      },
      check: (result, gbuffer, def, variantDef) => {
        const N = result.rayCount;
        const rect = result.meshRects[0];
        const layers = [0, 1, 2, 3].map((j) => result.lightmap[rect.slice * 4 + j]); // L0, L1n1, L1n0, L1p1
        const { mean, second, cross } = shLightmapMoments((d) => variantDef.color(d).map(f16));
        const sdOfMean = (k) => mean[k].map((m, c) => Math.sqrt(Math.max(0, second[k][c] - m * m) / N));
        // L1 as lm_pack_l1 stores it: r_j = X_j / (8·X_0) + 0.5, a ratio
        // estimator over the same rays (sd by the delta method).
        const ratio = (j) =>
          mean[j].map((m, c) => {
            const r = m / mean[0][c];
            const residual = second[j][c] - 2 * r * cross[j][c] + r * r * second[0][c];
            return { want: r / 8 + 0.5, sd: Math.sqrt(Math.max(0, residual) / N) / Math.abs(8 * mean[0][c]) };
          });
        const packed = [mean[0], ratio(1).map((v) => v.want), ratio(2).map((v) => v.want), ratio(3).map((v) => v.want)];
        const report = newReport();
        forEachFloorTexel(result, gbuffer, 0, def.quad, def.n, (P, x, y) => {
          for (let j = 0; j < 4; j++) {
            const got = texel(layers[j], x, y);
            const where = [x, y, ['L0', 'L1n1', 'L1n0', 'L1p1'][j], P.map((v) => +v.toFixed(3))];
            // L0 is the mean of X_0; each L1 layer is the ratio of two means
            // of the same rays, whose joint moments give its error.
            const sd = j === 0 ? sdOfMean(0) : ratio(j).map((v) => v.sd);
            record(report, where, got, packed[j], withRounding(packed[j], sd));
          }
        });
        const out = finish(report);
        out.expectation = packed.map((layer) => r3(layer));
        return out;
      },
    },

    envSplit: {
      note: 'panorama mapping: left/right bands under a tilted rotation — an asymmetric split, numerically integrated',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 10, 10, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.75, 0.75, 0.75] } });
        // sky.x > 0 ↔ u > ½: the RIGHT half of the image. Rotation about y
        // by β = 30° (columns): sky.x = cosβ·d.x − sinβ·d.y.
        s.setEnvironment({
          panorama: panorama(256, 128, (_d, u) => (u > 0.5 ? ENV_RIGHT : ENV_LEFT)),
          rotation: [COS30, SIN30, 0, -SIN30, COS30, 0, 0, 0, 1],
        });
        return s;
      },
      options: SINGLE_CHUNK,
      quad: plate(0, 0, 0, 10, 10, true),
      n: FLOOR_TEXELS,
      expected: () => () => ({
        want: add(scale(ENV_RIGHT.map(f16), P_RIGHT), scale(ENV_LEFT.map(f16), 1 - P_RIGHT)),
        right: ENV_RIGHT.map(f16),
        left: ENV_LEFT.map(f16),
      }),
      sd: (N, e) => withRounding(e.want, twoOutcome(P_RIGHT, e.right, e.left, N)),
    },
  };

  async function checkLightmapScene(name, def, variant, variantDef) {
    const options = variantDef.options ?? def.options ?? SINGLE_CHUNK;
    const result = await bakeIndirectLight(def.build(variantDef.rotation), options);
    if (!result.ok) return { ok: false, error: result.error, note: def.note };
    const out = { note: def.note, variant, atlas: result.atlasSize, rayCount: result.rayCount };

    // The ray origins (§9.8): the same scene and options lay the atlas out
    // identically, so texel for texel the G-buffer holds every lightmap
    // texel's position. A layout that disagrees is a harness error, not a
    // kernel one — report it rather than compare against the wrong texels.
    const gbuffer = await bakeGBuffer(def.build(variantDef.rotation), options);
    const layoutOf = (b) => JSON.stringify([b.atlasSize, b.atlasSlices, b.meshRects]);
    if (!gbuffer.ok || layoutOf(gbuffer) !== layoutOf(result)) {
      const error = gbuffer.ok ? 'the G-buffer bake laid the atlas out differently from the lightmap bake' : gbuffer.error;
      result.destroy();
      if (gbuffer.ok) gbuffer.destroy();
      return { ...out, ok: false, error };
    }
    const N = result.rayCount;
    const expected = variantDef.expected ?? def.expected;
    const ownCheck = variantDef.check ?? def.check; // a scene may score its result itself
    const sdOf = variantDef.sd ?? def.sd; // a deterministic variant may carry its sd (all 0) inside `expected`
    const rel = variantDef.bitExact ? BIT_EXACT_REL : EXACT_REL;
    // A scene or a variant may carry its own check (the SH lightmaps compare
    // four packed layers); the default is the per-texel closed form. The
    // G-buffer is baked either way, so a check can read the ray origins.
    const report = ownCheck
      ? ownCheck(result, gbuffer, def, variantDef)
      : checkFloor(newReport(), result, gbuffer, 0, def.quad, def.n, (P) => {
          const e = expected(variantDef.bie ?? 1)(P);
          let sd = e.sd ?? sdOf(N, e);
          if (variantDef.chunked) {
            // Godot's 4-rays-per-pass accumulation: every chunk store rounds
            // to f16 and the errors need not cancel (§9.7).
            sd = sd.map((s, c) => Math.hypot(s, CHUNK_DRIFT_ULPS * ulp16(e.want[c])));
          }
          return { want: e.want, sd };
        });
    result.destroy();
    gbuffer.destroy();
    out.lightmap = report;
    out.ok = report.ok;
    return out;
  }

  /** bounces = 0: no secondary pass — the lightmap is the primary pass's accumulator, word for word (and the floor is unlit). */
  async function checkZeroBounces() {
    const result = await bakeIndirectLight(LIGHTMAP_SCENES.litWall.build(), { quality: 'low', bounces: 0 });
    if (!result.ok) return { ok: false, error: result.error };
    let unequalLit = 0, lit = 0;
    for (let s = 0; s < result.atlasSlices; s++) {
      const a = result.lightmap[s].data, b = result.directLight[s].data;
      for (let i = 0; i < a.length; i += 4) {
        const isLit = f16ToF32(a[i + 3]) >= 0.5;
        if (!isLit) continue;
        lit++;
        if (!(a[i] === b[i] && a[i + 1] === b[i + 1] && a[i + 2] === b[i + 2])) unequalLit++;
      }
    }
    result.destroy();
    return { ok: unequalLit === 0 && lit > 0, unequalLit, lit };
  }

  const PROBE_OPTIONS = { quality: 'low', probeQuality: 'ultra' }; // 2048 probe rays, 32 lightmap rays

  const PROBE_SCENES = {
    probeUniformEnv: {
      note: 'a probe in a constant panorama: L0 exactly 4·0.282095·E (zero variance), every other coefficient noise around 0',
      build: () => {
        const s = new BakeScene();
        // A sliver of geometry in the probe's horizontal plane: no ray ever hits it.
        s.addMesh({ ...quadMesh(plate(50, 0, 0, 0.05, 0.05, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS] });
        s.addProbe([0, 0, 0]);
        s.setEnvironment(constantEnv([0.5, 0.25, 1]));
        return s;
      },
      bakes: [
        {
          name: 'uniform',
          options: { bounces: 1 },
          check: (probes) => {
            const ref = probeConstant([0.5, 0.25, 1]);
            return scoreProbe(probes.sh9, 0, ref.mean, ref.sd);
          },
        },
      ],
    },

    probeEmissiveCube: {
      note: 'a probe at the centre of an emissive cube (faces pointing inward): every path returns exactly E',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...boxMesh([0, 0, 0], 1, 1, 1, HIT_TEXELS, true), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 2 } });
        s.addProbe([0, 0, 0]);
        return s;
      },
      bakes: [
        {
          name: 'cube',
          check: (probes) => {
            const ref = probeConstant([2, 2, 2]);
            return scoreProbe(probes.sh9, 0, ref.mean, ref.sd);
          },
        },
      ],
    },

    probeSingleFace: {
      note: 'the same cube with only its top face emissive: all nine coefficients against a quadrature of that face (solid angle 2π/3)',
      build: () => {
        const s = new BakeScene();
        boxFaces([0, 0, 0], 1, 1, 1).forEach((face, i) => {
          s.addMesh({
            ...quadMesh(face, FLOOR_TEXELS, true),
            lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS],
            material: i === 2 ? { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 2 } : { baseColor: [0, 0, 0] },
          });
        });
        s.addProbe([0, 0, 0]);
        return s;
      },
      bakes: [
        {
          name: 'topFace',
          check: (probes, rays) => {
            const E = 2;
            const m = cubeFaceMoments(1, 200);
            // Every coefficient carries the same (gray) expectation three times: r, g, b.
            const mean = m.mean.map((x) => [4 * E * x, 4 * E * x, 4 * E * x]);
            const sd = m.second.map((second, l) => [0, 1, 2].map(() => (4 * E * Math.sqrt(Math.max(0, second - m.mean[l] * m.mean[l]))) / Math.sqrt(rays)));
            const report = scoreProbe(probes.sh9, 0, mean, sd);
            report.solidAngle = +m.solidAngle.toFixed(5);
            report.meanWant = mean.map((x) => +x[0].toFixed(5));
            return report;
          },
        },
      ],
    },

    probePlatesChain: {
      note: 'a probe between two emissive plates (albedo ½ and ¼): the bounce chain for bounces = 0 (still one), 1, 2, 3 — depth accounting, Russian roulette unbiased',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...quadMesh(plate(0, -0.25, 0, 50, 50, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.5, 0.5, 0.5], emission: [1, 0.5, 0.25], emissionEnergy: 1 } });
        s.addMesh({ ...quadMesh(plate(0, 0.25, 0, 50, 50, false), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0.25, 0.25, 0.25], emission: [0.25, 0.5, 1], emissionEnergy: 1 } });
        s.addProbe([0, 0, 0]);
        return s;
      },
      bakes: [0, 1, 2, 3].map((bounces) => ({
        name: 'bounces' + bounces,
        options: { bounces },
        check: (probes, rays) => {
          // Each path starts on plate A (below) or B (above) — by the sign
          // of its direction — and then always crosses to the other plate:
          // its light is E_X1 + ρ_X1·E_X2 + ρ_X1ρ_X2·E_X3 + … over
          // max(1, bounces) opaque hits; Russian roulette keeps every term
          // unbiased. Only coefficients even in x and z survive: L0 over
          // both halves, L1n1 (y) as the difference B − A.
          const E = { A: [1, 0.5, 0.25], B: [0.25, 0.5, 1] };
          const rho = { A: q8(0.5), B: q8(0.25) };
          const chain = (c, first) => {
            let t = 1, sum = 0, x = first;
            for (let k = 0; k < Math.max(1, bounces); k++) {
              sum += t * E[x][c];
              t *= rho[x];
              x = x === 'A' ? 'B' : 'A';
            }
            return sum;
          };
          const A = [0, 1, 2].map((c) => chain(c, 'A'));
          const B = [0, 1, 2].map((c) => chain(c, 'B'));
          const k0 = 4 * 0.282095;
          const mean = [
            A.map((a, c) => k0 * 0.5 * (a + B[c])),
            B.map((b, c) => 4 * 0.488603 * 0.25 * (b - A[c])),
            ...Array(7).fill([0, 0, 0]),
          ];
          // Two outcomes (A or B first) per ray for L0; for L1n1 the
          // second moment is (A² + B²)/2 · E[y²].
          const sd = [
            A.map((a, c) => (k0 * Math.abs(B[c] - a) * 0.5) / Math.sqrt(rays)),
            B.map((b, c) => (4 * 0.488603 * Math.sqrt(Math.max(0, ((b * b + A[c] * A[c]) / 2) / 3 - (0.25 * (b - A[c])) ** 2))) / Math.sqrt(rays)),
            ...Array(7).fill([0, 0, 0]).map((z) => A.map((a, c) => (2 * k0 * 0.5 * (a + B[c])) / Math.sqrt(Math.PI * rays))),
          ];
          // The plates are large but finite (F ≈ 0.999 per hop).
          return scoreProbe(probes.sh9, 0, mean, sd, 0.01);
        },
      })),
    },

    probeBiasThroughWall: {
      note: 'GODOT-QUIRK: a path starts at position + ray·bias and skips every surface within the bias of that origin — a probe 0.005 behind an opaque wall sees exactly the cone of directions steeper than height/(2·bias), 0.375 of the sphere, onto the emissive floor below; 0.02 behind (twice the bias), it is exactly black',
      // The probe `height` above the bottom face of a closed, black box; an
      // emissive plate lies below that face.
      // (`bake` is the bake definition — its `height`; without one, the clear probe.)
      build: (bake) => {
        const height = bake && typeof bake.height === 'number' ? bake.height : 0.02;
        const s = new BakeScene();
        s.addMesh({ ...boxMesh([0, 1.017, 0], 2.3, 1.017, 2.3, FLOOR_TEXELS, true), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0, 0, 0] } });
        s.addMesh({ ...quadMesh(plate(0, -0.117, 0, 3.3, 3.3, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 1 } });
        s.addProbe([0, height, 0]);
        return s;
      },
      bakes: [
        {
          name: 'near',
          height: 0.005,
          // The default ray bias (BakeGBufferOptions.bias, Godot's p_bias).
          bias: 0.01,
          check: (probes, rays, bake) => {
            // The trace starts at height + bias·dir.y, and from there the
            // wall counts only if it is farther than the bias again
            // (ray_hits_triangle): it is height/(−dir.y) − bias away. A
            // direction clears it iff −dir.y ≥ height/(2·bias); such a ray
            // lands on the emissive plate and returns 1.
            const cosEdge = bake.height / (2 * bake.bias);
            const m = sphereIndicatorMoments((d) => d[1] < -cosEdge);
            const mean = m.mean.map((v) => [4 * v, 4 * v, 4 * v]);
            const sd = m.second.map((v2, j) => [0, 1, 2].map(() => 2 * Math.sqrt(Math.max(0, v2 - m.mean[j] * m.mean[j]) / rays)));
            const report = scoreProbe(probes.sh9, 0, mean, sd);
            report.sphereFraction = +m.mean[0].toFixed(5); // (1 − cosEdge)/2 × 0.282095
            return report;
          },
        },
        {
          name: 'clear',
          height: 0.02, // twice the bias: no direction clears the wall
          bias: 0.01,
          // Every ray meets the black box from inside: all 27 values are
          // exactly zero.
          check: (probes) => {
            const report = scoreProbe(probes.sh9, 0, Array.from({ length: 9 }, () => [0, 0, 0]), Array.from({ length: 9 }, () => [0, 0, 0]));
            // Probe 0 only: with probe generation disabled a bake still
            // carries Godot's eight bounds-endpoint probes, and those sit
            // outside the black box, in sight of the emissive plate.
            report.largest = Math.max(...Array.from(probes.sh9.subarray(0, 27)).map(Math.abs));
            report.ok = report.ok && report.largest === 0;
            return report;
          },
        },
      ],
    },

    probeCoplanarFloor: {
      note: 'GODOT-QUIRK: of two coplanar faces the front one wins — a probe inside a closed black box standing on an emissive floor sees the floor through the box\u2019s bottom, over exactly the bottom\u2019s solid angle',
      build: () => {
        const s = new BakeScene();
        // The floor, and a closed box whose bottom face lies in the floor's plane.
        s.addMesh({ ...quadMesh(plate(0, 0, 0, 3.3, 3.3, true), FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 1 } });
        s.addMesh({ ...boxMesh([0, 0.517, 0], 0.7, 0.517, 0.7, FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], material: { baseColor: [0, 0, 0] } });
        s.addProbe([0, 0.25, 0]);
        return s;
      },
      bakes: [
        {
          name: 'throughTheBottom',
          // A ray reaches the floor plane inside the box's footprint iff
          // |dir.x|, |dir.z| ≤ 0.7·(−dir.y)/0.25 while going down; the
          // floor's front face then wins over the box's coplanar bottom and
          // returns 1.
          indicator: (d) => d[1] < 0 && Math.abs(d[0]) <= 2.8 * -d[1] && Math.abs(d[2]) <= 2.8 * -d[1],
          solidAngle: 4 * Math.atan((0.7 * 0.7) / (0.25 * Math.hypot(0.25, 0.7, 0.7))),
          check: (probes, rays, bake) => {
            const m = sphereIndicatorMoments(bake.indicator);
            const mean = m.mean.map((v) => [4 * v, 4 * v, 4 * v]);
            const sd = m.second.map((v2, j) => [0, 1, 2].map(() => 2 * Math.sqrt(Math.max(0, v2 - m.mean[j] * m.mean[j]) / rays)));
            const report = scoreProbe(probes.sh9, 0, mean, sd);
            report.sphereFraction = +m.mean[0].toFixed(5);
            return report;
          },
        },
      ],
    },

    probeTransparentCube: {
      note: 'a probe inside a back-facing transparent cube (a = 128/255) inside an emissive cube: every path returns exactly (1−a)(1−a+ac)·E',
      build: () => {
        const s = new BakeScene();
        s.addMesh({ ...boxMesh([0, 0, 0], 1, 1, 1, FLOOR_TEXELS), lightmapSizeHint: [FLOOR_TEXELS, FLOOR_TEXELS], ...uniformImages(FLOOR_TEXELS, 128, 255, 64, 128) });
        s.addMesh({ ...boxMesh([0, 0, 0], 2, 2, 2, HIT_TEXELS), lightmapSizeHint: [HIT_TEXELS, HIT_TEXELS], material: { baseColor: [0, 0, 0], emission: [1, 1, 1], emissionEnergy: 1 } });
        s.addProbe([0, 0, 0]);
        return s;
      },
      bakes: [
        {
          name: 'transparentCube',
          check: (probes) => {
            const v = [128 / 255, 1, 64 / 255].map((c) => (1 - A128) * (1 - A128 + A128 * c));
            const ref = probeConstant(v);
            return scoreProbe(probes.sh9, 0, ref.mean, ref.sd);
          },
        },
      ],
    },
  };

  // For the unit tests: the scene builders, to plot their triangles.
  globalThis.__lightmapperM4Selfcheck.scenes = { LIGHTMAP_SCENES, PROBE_SCENES };

  async function checkProbeScene(def) {
    const out = { note: def.note, bakes: {} };
    let ok = true;
    for (const bake of def.bakes) {
      const result = await bakeIndirectLight(def.build(bake), { ...PROBE_OPTIONS, ...bake.options });
      if (!result.ok || result.probes === null) {
        out.bakes[bake.name] = { ok: false, error: result.ok ? 'the bake returned no probes' : result.error };
        ok = false;
        continue;
      }
      const report = bake.check(result.probes, result.probeRayCount, bake);
      out.bakes[bake.name] = report;
      if (!report.ok) ok = false;
      result.destroy();
    }
    out.ok = ok;
    return out;
  }

  /* ---------------------------------------------------------------- */
  const report = {};

  // Every GPU error, not only the ones the driver's 'validation' scopes
  // catch (as in m3-direct-light.js): an out-of-memory or internal error
  // would otherwise hide behind a wrong lightmap.
  const device = typeof dbg.getDevice === 'function' ? dbg.getDevice() : null;
  const gpuErrors = [];
  const onUncaptured = (event) => {
    const e = event && event.error;
    gpuErrors.push(String(e && e.message ? e.message : e).split('\n')[0]);
  };
  if (device && typeof device.addEventListener === 'function') {
    device.addEventListener('uncapturederror', onUncaptured);
  }

  const r = globalThis.window.__lightmapperLastIndirectLight;
  report.fixture = r && r.ok ? fixtureCheck(r) : { skipped: 'no autorun result (window.__lightmapperLastIndirectLight)' };

  report.scenes = {};
  const run = async (name, fn) => {
    try {
      report.scenes[name] = await fn();
    } catch (error) {
      report.scenes[name] = { ok: false, error: String(error && error.message ? error.message : error) };
    }
  };

  for (const [name, def] of Object.entries(LIGHTMAP_SCENES)) {
    if (def.variants) {
      for (const [variant, variantDef] of Object.entries(def.variants)) {
        await run(`${name}:${variant}`, async () => checkLightmapScene(name, def, variant, variantDef));
      }
    } else {
      await run(name, async () => checkLightmapScene(name, def, '', {}));
    }
  }
  await run('zeroBounces', checkZeroBounces);
  for (const [name, def] of Object.entries(PROBE_SCENES)) {
    await run(name, async () => checkProbeScene(def));
  }

  if (device && typeof device.removeEventListener === 'function') {
    device.removeEventListener('uncapturederror', onUncaptured);
  }
  report.gbar = +gbar.toFixed(5);
  report.pRight = +P_RIGHT.toFixed(5);
  report.gpuErrors = gpuErrors;
  return JSON.stringify(report);
})()
