// Analytic self-check of the M5 finishing passes — JNLM denoise, dilate,
// seam blend, shadowmask — plus a sanity pass over the autorun fixture bake.
//
// Evaluated inside the demo page by tools/verify-demo-remote.py (--stage m5)
// over CDP with `awaitPromise`; resolves to a JSON string. The page must
// expose the debug hook window.__lightmapperDebug = { BakeScene, bakeGBuffer,
// bakeLightmap, f16ToF32, getDevice } (demos/cornell/src/main.ts); for the
// fixture part it must have run the M5 autorun first
// (window.__lightmapperLastLightmap).
//
// Every micro-scene is compared against a reference model of the same
// algorithm, written here from the GLSL — so each check says "the GPU kernel
// is the filter the source describes", not "the picture looks right":
//
//  dilateExact        lm_dilate.wgsl on a slab-over-floor scene, denoiser
//                     off: the finished lightmap equals the model of the
//                     kernel's neighbor search on the un-finished one, BIT
//                     FOR BIT (the search only copies texels) — including
//                     the quirk that a lit texel takes its left neighbor
//                     (§9.11).
//  denoise:range3     the JNLM model (lm_denoise_inc.wgsl: 7×7 patch
//  denoise:weak       distances, albedo / normal / occlusion weights, the
//  denoise:range1     search window) on the same scene with three parameter
//                     sets: strength and range reach DenoiseParams.
//  denoise:sh         SH lightmaps: four layers denoised in one dispatch,
//                     patch distances ×4 from L0.
//  seams:debug        a 2×2 block of coplanar quads in four charts (four
//                     seams): with upstream's debug flag the seam lines
//                     paint yellow and the masked chart texels magenta —
//                     exactly the texels a model of the line rasterizer
//                     (§9.12) and of the depth mask predicts; everything
//                     else bit for bit unchanged.
//  seams:blend        … and blending: each fragment is half its own light,
//                     half the bilinearly filtered light of the matching
//                     point of the other edge.
//  seams:full         the whole chain: dilate(JNLM(raw)) then the blend.
//  shadowmask:raw     a dynamic directional light: the shadow it stores is
//                     0 under a slab, 1 elsewhere — analytically — and the
//                     finished r8 atlas is the dilate of that, exactly.
//  shadowmask:denoised … after the JNLM (rgba8unorm) and the dilate.
//  shadowmask:none    no dynamic directional light: no shadowmask, Godot's
//  shadowmask:two     warning / the first of two lights.
//  fixture            the autorun bake of the demo fixture (low quality, one
//                     bounce, denoiser on): no NaN/Inf/negative texel, the
//                     lit set after the dilate predicted exactly for every
//                     texel, the denoiser measurably smoothing the lightmap.
//
// The models read what the kernels read: the un-finished lightmap (the
// bake's own readback), the albedo atlas (the scene's images) and each
// texel's normal / un-occlusion mask / position from a G-buffer bake of the
// same scene with the same options. Values are f16 readbacks; the reference
// math is f64 — so filtered values compare with a tolerance of a few f16
// units, and copied values bit for bit. (On the verification box the
// filtered values came out equal to the last f16 unit too, the SH
// lightmaps within one.)
//
// Two upstream properties the scenes are built around (PORTING_PLAYBOOK §9):
//  - §9.5, a triangle on a split plane of the acceleration bounds can
//    vanish from the grid: the unit tests plot every micro-scene and assert
//    all its triangles are in it (the seam block lies in one plane, so a
//    small box stands away from it).
//  - §9.3, a shadow ray reads the occluder's albedo bilinearly and leaks
//    near a chart edge: the slab's atlas region is opaque everywhere, so
//    the raw shadowmask is exactly 0 / 1.
//
// Ray origins are READ, not assumed (§9.8): the shadowmask's umbra test runs
// at each texel's G-buffer position.

(async () => {
  'use strict';
  /** Copied values must match bit for bit; filtered ones within this many f16 units … */
  const ULP_TOL = 3;
  /** … or this relative tolerance (f32 arithmetic and exp() on the GPU against f64 here). */
  const REL_TOL = 2e-3;

  /* ---------------------------------------------------------------- */
  /* reference math (pure — exposed for the unit tests)                 */
  /* ---------------------------------------------------------------- */

  /** float32 → binary16, round-to-nearest-even, as the 16 stored bits (what an rgba16f store does). */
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

  /** Godot's `directions[8]` of lm_compute.glsl#dilate, in order. */
  const DILATE_DIRECTIONS = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
    [-1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
  ];

  /**
   * `lm_dilate.wgsl` over a whole atlas layer: per texel, start from its own
   * color, then at radius 1 … `4 * supersampling_factor` take the FIRST lit
   * neighbor (alpha > 0.5) in the 8-direction order — also when the texel is
   * lit itself (§9.11) — and stop at the radius where the color is lit.
   * `words` are rgbah; the result copies them, so it is bit for bit.
   */
  function dilateAtlas(words, width, height, supersamplingFactor = 1) {
    const maxRadius = Math.trunc(4.0 * supersamplingFactor);
    const out = new Uint16Array(words.length);
    const from = new Int32Array(width * height); // which texel each result was taken from
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const o = (y * width + x) * 4;
        let ro = o;
        let done = false;
        for (let radius = 1; radius <= maxRadius && !done; radius++) {
          for (let i = 0; i < 8 && !done; i++) {
            const sx = x + DILATE_DIRECTIONS[i][0] * radius;
            const sy = y + DILATE_DIRECTIONS[i][1] * radius;
            if (sx < 0 || sy < 0 || sx >= width || sy >= height) continue;
            const no = (sy * width + sx) * 4;
            if (wordToF32(words[no + 3]) > 0.5) {
              ro = no;
              done = true;
            }
          }
          if (wordToF32(words[ro + 3]) > 0.5) done = true;
        }
        out[o] = words[ro];
        out[o + 1] = words[ro + 1];
        out[o + 2] = words[ro + 2];
        out[o + 3] = words[ro + 3];
        from[y * width + x] = ro / 4;
      }
    }
    return { words: out, from };
  }

  /** Godot's `uv_offsets[9]` of BLEND SEAMS: [dx, dy] in texels (z is the blend factor). */
  const BLEND_SEAMS_UV_OFFSETS = [
    [0, 0],
    [0, 1],
    [0, -1],
    [1, 0],
    [-1, 0],
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ];

  /**
   * The fragments of one seam line (lm_blendseams_lines.wgsl): an
   * axis-aligned line whose end points — after the driver's half-pixel
   * `uv_offset` — sit on texel centers. Each fragment interpolates the
   * SOURCE edge's uv at its own parameter along the line.
   *
   * COVERAGE is the verification box's (playbook §9.12): a line covers the
   * HALF-OPEN interval of texel centers — the texel at the end with the
   * larger coordinate is not drawn. Its center is where the line ends, and
   * a line that ends inside a texel's diamond without leaving it does not
   * count as exiting it (the diamond exit rule); the texel at the other end
   * is where the line starts and is always drawn. The first model of this
   * check assumed both ends drawn; the debug bake showed exactly the texels
   * at the larger-coordinate ends of every seam line left unpainted.
   *
   * `p0`, `p1`: end positions in continuous atlas texels; `s0`, `s1` the
   * matching source points. Returns `[{ x, y, sx, sy }]` in draw order.
   * Returns null when the precondition fails (the model does not apply).
   */
  function lineFragments(p0, p1, s0, s1) {
    const atCenter = (p) => Math.abs(p[0] - Math.floor(p[0]) - 0.5) < 1e-9 && Math.abs(p[1] - Math.floor(p[1]) - 0.5) < 1e-9;
    if (!atCenter(p0) || !atCenter(p1)) return null;
    const vertical = Math.abs(p0[0] - p1[0]) < 1e-9;
    const horizontal = Math.abs(p0[1] - p1[1]) < 1e-9;
    if (!vertical && !horizontal) return null;
    const axis = vertical ? 1 : 0;
    const lo = Math.min(p0[axis], p1[axis]);
    const hi = Math.max(p0[axis], p1[axis]);
    const out = [];
    for (let c = Math.ceil(lo - 0.5); c + 0.5 < hi - 1e-9; c++) {
      const center = c + 0.5;
      if (center < lo - 1e-9) continue;
      const t = (center - p0[axis]) / (p1[axis] - p0[axis]);
      const x = vertical ? Math.floor(p0[0]) : c;
      const y = vertical ? c : Math.floor(p0[1]);
      out.push({ x, y, sx: s0[0] + t * (s1[0] - s0[0]), sy: s0[1] + t * (s1[1] - s0[1]) });
    }
    return out;
  }

  /** Bilinear lookup of an rgbah atlas at continuous texel coords, clamp-to-edge (the linear_sampler). */
  function bilinear(words, width, height, sx, sy) {
    const fx = sx - 0.5;
    const fy = sy - 0.5;
    let ix = Math.floor(fx);
    let iy = Math.floor(fy);
    const tx = fx - ix;
    const ty = fy - iy;
    const at = (x, y) => {
      const cx = Math.min(width - 1, Math.max(0, x));
      const cy = Math.min(height - 1, Math.max(0, y));
      const o = (cy * width + cx) * 4;
      return [wordToF32(words[o]), wordToF32(words[o + 1]), wordToF32(words[o + 2])];
    };
    const a = at(ix, iy);
    const b = at(ix + 1, iy);
    const c = at(ix, iy + 1);
    const d = at(ix + 1, iy + 1);
    const out = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      out[k] = (a[k] * (1 - tx) + b[k] * tx) * (1 - ty) + (c[k] * (1 - tx) + d[k] * tx) * ty;
    }
    return out;
  }

  /**
   * BLEND SEAMS over one atlas layer — the model of `stages/blendseams.ts`
   * and the two shaders. `light` is the atlas as the pass finds it (after
   * the dilate; rgbah words), `mask` the fill coverage of the charts
   * (1 = a triangle covers the texel's sample). `seams` are the seam edges
   * in detection order, each `{ a: [p, q], b: [p, q] }` in continuous atlas
   * texels, `a[i]` and `b[i]` the same point of the surface.
   *
   * Draws run in Godot's order — the lines on both edges of every seam, the
   * triangle depth mask, then the eight shifted line draws — under a depth
   * test of LESS against a depth buffer cleared for the layer: a texel is
   * written at most once, and never where a chart covers it by the time the
   * shifted lines run. With `debug` the lines paint (1, 1, 0) instead of
   * blending — and so the triangle pass becomes visible: its debug output is
   * (1, 0, 1, 1), and an alpha of 1 ignores its blend factor of 0, so every
   * chart texel the step-1 lines did not reach turns magenta.
   *
   * `mask` is the fill coverage of EVERY chart in the layer (all of the
   * slice's triangles are re-drawn), not only the seamed ones.
   */
  function simulateSeamBlend(light, width, height, mask, seams, debug = false) {
    const out = Uint16Array.from(light);
    const depth = new Uint8Array(width * height);
    const touched = new Uint8Array(width * height);
    const magenta = new Uint8Array(width * height);
    let inapplicable = 0;

    const runLines = (shiftIndex) => {
      const [dx, dy] = BLEND_SEAMS_UV_OFFSETS[shiftIndex];
      for (const seam of seams) {
        // vertices 0–1: position on edge a (plus uv_offset), uv from edge b;
        // vertices 2–3: position on edge b, uv from edge a.
        for (const [pos, src] of [
          [seam.a, seam.b],
          [seam.b, seam.a],
        ]) {
          const p0 = [pos[0][0] + dx - 0.5, pos[0][1] + dy - 0.5];
          const p1 = [pos[1][0] + dx - 0.5, pos[1][1] + dy - 0.5];
          const fragments = lineFragments(p0, p1, src[0], src[1]);
          if (fragments === null) {
            inapplicable++;
            continue;
          }
          for (const f of fragments) {
            if (f.x < 0 || f.y < 0 || f.x >= width || f.y >= height) continue; // outside the atlas
            const t = f.y * width + f.x;
            if (depth[t]) continue; // COMPARE_OP_LESS against the same clip z
            depth[t] = 1;
            touched[t] = 1;
            const o = t * 4;
            if (debug) {
              out[o] = f16Word(1);
              out[o + 1] = f16Word(1);
              out[o + 2] = f16Word(0);
              continue; // alpha: zero / one — the destination's stays
            }
            const s = bilinear(light, width, height, f.sx, f.sy);
            const own = [wordToF32(out[o]), wordToF32(out[o + 1]), wordToF32(out[o + 2])];
            for (let k = 0; k < 3; k++) out[o + k] = f16Word(0.5 * s[k] + 0.5 * own[k]);
          }
        }
      }
    };

    runLines(0); // step 1 use lines to blend the edges
    for (let i = 0; i < mask.length; i++) {
      // step 2 use triangles to mask the interior
      if (!mask[i] || depth[i]) continue;
      depth[i] = 1;
      if (!debug) continue; // blend 0: nothing visible
      out[i * 4] = f16Word(1);
      out[i * 4 + 1] = f16Word(0);
      out[i * 4 + 2] = f16Word(1);
      magenta[i] = 1;
    }
    for (let j = 1; j < BLEND_SEAMS_UV_OFFSETS.length; j++) runLines(j); // step 3 blend around the triangle
    return { words: out, touched, magenta, inapplicable };
  }

  /**
   * `lm_denoise_inc.wgsl` (JNLM) for one texel and one lightmap layer —
   * `denoise_texel`. `rgb(x, y, layer)` is the un-denoised atlas (0
   * outside), `albedo` / `normal` the base set's atlases at the atlas slice,
   * `occlusion` its un-occlusion mask. Returns rgb.
   */
  function jnlmTexel(x, y, layer, sliceBase, isDirectional, strength, range, rgb, albedo, normal, occlusion) {
    const HALF_PATCH_WINDOW = 3;
    const PATCH_WINDOW_DIMENSION_SQUARE = 49;
    const EPSILON = 1e-6;
    const SIGMA_SPATIAL = 5;
    const SIGMA_LIGHT = strength;
    const SIGMA_ALBEDO = 1;
    const SIGMA_NORMAL = 0.1;
    const FILTER_VALUE = 10 * SIGMA_LIGHT; // filter_strength × sigma_light
    const TWO_SIGMA_SPATIAL_SQUARE = 2 * SIGMA_SPATIAL * SIGMA_SPATIAL;
    const TWO_SIGMA_LIGHT_SQUARE = 2 * SIGMA_LIGHT * SIGMA_LIGHT;
    const TWO_SIGMA_ALBEDO_SQUARE = 2 * SIGMA_ALBEDO * SIGMA_ALBEDO;
    const TWO_SIGMA_NORMAL_SQUARE = 2 * SIGMA_NORMAL * SIGMA_NORMAL;
    const FILTER_SQUARE_TWO_SIGMA_LIGHT_SQUARE = FILTER_VALUE * FILTER_VALUE * TWO_SIGMA_LIGHT_SQUARE;

    const inputAlbedo = albedo(x, y);
    const inputNormal = normal(x, y);
    const inputRgb = rgb(x, y, layer);
    const len = Math.hypot(inputNormal[0], inputNormal[1], inputNormal[2]);
    if (!(len > EPSILON)) return { rgb: inputRgb, empty: true };

    // The texel's own 7×7 patch, sampled once — the kernel re-reads it for
    // every search position; the arithmetic is the same.
    const ownPatch = new Float64Array(3 * 49);
    for (let oy = -HALF_PATCH_WINDOW, k = 0; oy <= HALF_PATCH_WINDOW; oy++) {
      for (let ox = -HALF_PATCH_WINDOW; ox <= HALF_PATCH_WINDOW; ox++, k += 3) {
        const a = rgb(x + ox, y + oy, sliceBase);
        ownPatch[k] = a[0];
        ownPatch[k + 1] = a[1];
        ownPatch[k + 2] = a[2];
      }
    }

    const denoised = [0, 0, 0];
    let sumWeights = 0;
    for (let sy = -range; sy <= range; sy++) {
      for (let sx = -range; sx <= range; sx++) {
        const px = x + sx;
        const py = y + sy;
        const searchRgb = rgb(px, py, layer);
        const searchAlbedo = albedo(px, py);
        const searchNormal = normal(px, py);
        const searchOcclusion = occlusion(px, py);
        // An empty normal or a fully occluded search position weighs nothing
        // (step(), `1 − occlusion`): the kernel still computes its patch
        // distance, to multiply the weight by — the product is 0 either way.
        const searchNormalLength = Math.hypot(searchNormal[0], searchNormal[1], searchNormal[2]);
        if (searchNormalLength <= EPSILON || searchOcclusion >= 1) continue;
        let patch = 0;
        const kDir = isDirectional ? 4 : 1;
        for (let oy = -HALF_PATCH_WINDOW, k = 0; oy <= HALF_PATCH_WINDOW; oy++) {
          for (let ox = -HALF_PATCH_WINDOW; ox <= HALF_PATCH_WINDOW; ox++, k += 3) {
            const b = rgb(px + ox, py + oy, sliceBase);
            const d0 = ownPatch[k] - b[0];
            const d1 = ownPatch[k + 1] - b[1];
            const d2 = ownPatch[k + 2] - b[2];
            patch += kDir * kDir * (d0 * d0 + d1 * d1 + d2 * d2) - TWO_SIGMA_LIGHT_SQUARE;
          }
        }
        patch = Math.max(0, patch / (3 * PATCH_WINDOW_DIMENSION_SQUARE));
        // The spatial, patch, albedo, normal and occlusion weights (bounds
        // and empty normals are handled above: out-of-atlas accessors return
        // an empty normal).
        let weight = 1;
        weight *= Math.exp(-(sx * sx + sy * sy) / TWO_SIGMA_SPATIAL_SQUARE);
        weight *= Math.exp(-patch / FILTER_SQUARE_TWO_SIGMA_LIGHT_SQUARE);
        const da0 = inputAlbedo[0] - searchAlbedo[0];
        const da1 = inputAlbedo[1] - searchAlbedo[1];
        const da2 = inputAlbedo[2] - searchAlbedo[2];
        weight *= Math.exp(-(da0 * da0 + da1 * da1 + da2 * da2) / TWO_SIGMA_ALBEDO_SQUARE);
        const dn0 = inputNormal[0] - searchNormal[0];
        const dn1 = inputNormal[1] - searchNormal[1];
        const dn2 = inputNormal[2] - searchNormal[2];
        weight *= Math.exp(-(dn0 * dn0 + dn1 * dn1 + dn2 * dn2) / TWO_SIGMA_NORMAL_SQUARE);
        weight *= 1 - searchOcclusion;
        denoised[0] += weight * searchRgb[0];
        denoised[1] += weight * searchRgb[1];
        denoised[2] += weight * searchRgb[2];
        sumWeights += weight;
      }
    }
    return sumWeights > EPSILON ? { rgb: denoised.map((v) => v / sumWeights), empty: false } : { rgb: inputRgb, empty: false };
  }

  /* ---------------------------------------------------------------- */
  /* checking machinery                                                */
  /* ---------------------------------------------------------------- */

  const newReport = () => ({ checked: 0, mismatches: 0, maxUlp: 0, maxRel: 0, worst: null });

  /** Record one texel's rgb against its reference. `tol` = { ulp, rel } (0 = bit for bit). */
  function recordTexel(st, where, got, want, tol = { ulp: 0, rel: 0 }) {
    st.checked++;
    let bad = false;
    let worstDev = 0;
    for (let c = 0; c < 3; c++) {
      const g = got[c];
      const w = want[c];
      if (Number.isNaN(g) || Number.isNaN(w)) {
        bad = true;
        worstDev = Infinity;
        continue;
      }
      const ulps = Math.abs(g - w) / ulp16(w);
      const rel = Math.abs(g - w) / Math.max(Math.abs(w), 1e-6);
      st.maxUlp = Math.max(st.maxUlp, ulps);
      st.maxRel = Math.max(st.maxRel, w === 0 ? 0 : rel);
      if (ulps > tol.ulp + 1e-9 && rel > tol.rel + 1e-12) bad = true;
      worstDev = Math.max(worstDev, ulps / Math.max(tol.ulp, 1e-9));
    }
    if (bad) {
      st.mismatches++;
      if (!st.worst) st.worst = { where, got: got.map((v) => +v.toFixed(5)), want: want.map((v) => +v.toFixed(5)), deviation: worstDev === Infinity ? 'NaN' : +worstDev.toFixed(2) };
    }
  }

  const round3 = (v) => (typeof v === 'number' ? +v.toFixed(3) : v);

  const texel = (img, x, y) => {
    const i = (y * img.width + x) * 4;
    return [wordToF32(img.data[i]), wordToF32(img.data[i + 1]), wordToF32(img.data[i + 2]), wordToF32(img.data[i + 3])];
  };

  /** Run one bake, collecting uncaptured GPU errors; resolves to the readbacks (the GPU side is freed). */
  async function bake(scene, options) {
    const result = await bakeLightmap(scene, { quality: 'low', bounces: 1, raysPerPass: 32, regionSize: 64, ...options });
    if (!result.ok) throw new Error(`bake failed: ${result.error}`);
    const out = {
      atlasSize: result.atlasSize,
      atlasSlices: result.atlasSlices,
      meshRects: result.meshRects,
      rawLightmap: result.rawLightmap,
      lightmap: result.lightmap,
      shadowmasks: result.shadowmasks,
      warnings: result.warnings,
    };
    result.destroy();
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* mesh builders (mirror demos/cornell/src/fixture.ts)                */
  /* ---------------------------------------------------------------- */

  function pushQuad(mesh, q, chart) {
    const uvs = [
      [chart.u0, chart.v0],
      [chart.u1, chart.v0],
      [chart.u1, chart.v1],
      [chart.u0, chart.v1],
    ];
    // Clockwise front faces (Godot): seen from the side the chart order reads
    // counter-clockwise, the front normal points AT that viewer.
    for (const tri of [[0, 2, 1], [0, 3, 2]]) {
      for (const k of tri) {
        mesh.positions.push(...q[k]);
        mesh.uv2.push(...uvs[k]);
      }
    }
  }

  /** The 6 outward faces of a box in fixture order (+x, −x, +y, −y, +z, −z). */
  const boxFaces = (c, hx, hy, hz) => {
    const [cx, cy, cz] = c;
    return [
      [[cx + hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz]],
      [[cx - hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx - hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz - hz]],
      [[cx - hx, cy + hy, cz + hz], [cx + hx, cy + hz, cz + hz], [cx + hx, cy + hz, cz - hz], [cx - hx, cy + hz, cz - hz]],
      [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hz, cz + hz]],
      [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hz, cz + hz]],
      [[cx + hx, cy - hy, cz - hz], [cx - hx, cy - hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx + hx, cy + hz, cz - hz]],
    ];
  };

  const meshOf = (mesh) => ({ positions: new Float32Array(mesh.positions), uv2: new Float32Array(mesh.uv2) });

  /* ---------------------------------------------------------------- */
  /* scene 1 — a slab over a floor (dilate, denoise, shadowmask)        */
  /* ---------------------------------------------------------------- */

  const SLAB = { cx: 0.7, cy: 0.45, cz: 0.6, hx: 0.4, hy: 0.1, hz: 0.4 };
  const FLOOR_CHART = { u0: 1.4 / 48, u1: 28.6 / 48, v0: 1.4 / 32, v1: 30.6 / 32 };
  const SLAB_CELLS = boxFaces([0, 0, 0], 1, 1, 1).map((_, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    return { u0: (31 + 5 * col) / 48, u1: (35.5 + 5 * col) / 48, v0: (1 + 16 * row) / 32, v1: (15 + 16 * row) / 32 };
  });

  /**
   * A floor under a floating closed slab, in one mesh (two chart groups of
   * one lightmap image, so search windows of the denoiser cross from the
   * floor's charts into the slab's). No seams: nothing shares an edge. The
   * albedo is explicit and two-tone on the floor, opaque all over the slab's
   * region (§9.3). A dynamic directional light — straight down, no size —
   * is added on request: its shadowmask is the slab's footprint.
   */
  function slabFloorScene(dynamicLight, BakeScene) {
    const scene = new BakeScene();
    const mesh = { positions: [], uv2: [] };
    // floor (−y face): inward +y — u = +x, v = −z
    pushQuad(mesh, [[-0.5, 0.03, 1.5], [1.5, 0.03, 1.5], [1.5, 0.03, -0.5], [-0.5, 0.03, -0.5]], FLOOR_CHART);
    const { cx, cy, cz, hx, hy, hz } = SLAB;
    boxFaces([cx, cy, cz], hx, hy, hz).forEach((face, i) => pushQuad(mesh, face, SLAB_CELLS[i]));
    const n = 48 * 32;
    const albedo = new Uint8Array(n * 4);
    const emission = new Uint16Array(n * 4);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 48; x++) {
        const o = (y * 48 + x) * 4;
        const cxT = x + 0.5;
        const cyT = y + 0.5;
        if (cxT >= 1.4 && cxT <= 28.6 && cyT >= 1.4 && cyT <= 30.6) {
          const worldX = -0.5 + ((cxT - 1.4) / 27.2) * 2;
          const warm = worldX < 0.5;
          albedo[o] = warm ? 229 : 77;
          albedo[o + 1] = warm ? 102 : 115;
          albedo[o + 2] = warm ? 77 : 229;
          albedo[o + 3] = 255;
        } else if (cxT >= 29.5) {
          albedo[o] = 218;
          albedo[o + 1] = 218;
          albedo[o + 2] = 204;
          albedo[o + 3] = 255;
        }
      }
    }
    scene.addMesh({
      ...meshOf(mesh),
      lightmapSizeHint: [48, 32],
      albedoOnUv2: { width: 48, height: 32, data: albedo },
      emissionOnUv2: { width: 48, height: 32, data: emission },
    });
    scene.addOmniLight({ position: [0.2, 1.6, 0.3], range: 6, energy: 2.5, size: 0.15 });
    scene.addDirectionalLight({ direction: [0, -1, 0], energy: 0.8 });
    if (dynamicLight > 0) {
      for (let i = 0; i < dynamicLight; i++) scene.addDirectionalLight({ direction: [0, -1, 0], energy: 0.7, static: false });
    }
    return scene;
  }

  /**
   * The albedo atlas of a bake as the kernel reads it: each mesh's image at
   * its rect, empty elsewhere. `images[i]` belongs to mesh i.
   */
  function albedoAtlasOf(result, images) {
    const [W, H] = result.atlasSize;
    const perSlice = [];
    for (let s = 0; s < result.atlasSlices; s++) perSlice.push(new Float32Array(W * H * 3));
    result.meshRects.forEach((rect, i) => {
      const img = images[i];
      const ox = Math.round(rect.offset[0] * W);
      const oy = Math.round(rect.offset[1] * H);
      if (Math.abs(rect.offset[0] * W - ox) > 1e-6 || Math.abs(rect.offset[1] * H - oy) > 1e-6) {
        throw new Error(`mesh rect ${i} does not start on a texel: ${rect.offset}`);
      }
      if (Math.round(rect.scale[0] * W) !== img.width || Math.round(rect.scale[1] * H) !== img.height) {
        throw new Error(`mesh rect ${i} is ${rect.scale[0] * W}×${rect.scale[1] * H} texels, its image ${img.width}×${img.height}`);
      }
      const atlas = perSlice[rect.slice];
      for (let y = 0; y < img.height; y++) {
        for (let x = 0; x < img.width; x++) {
          const o = ((oy + y) * W + (ox + x)) * 3;
          atlas[o] = img.data[(y * img.width + x) * 4] / 255;
          atlas[o + 1] = img.data[(y * img.width + x) * 4 + 1] / 255;
          atlas[o + 2] = img.data[(y * img.width + x) * 4 + 2] / 255;
        }
      }
    });
    return (slice) => (x, y) => {
      if (x < 0 || y < 0 || x >= W || y >= H) return [0, 0, 0];
      const o = (y * W + x) * 3;
      const a = perSlice[slice];
      return [a[o], a[o + 1], a[o + 2]];
    };
  }

  /**
   * One G-buffer per scene and denoiser RANGE: the un-occlusion reach is
   * `denoiser_range` with the denoiser on and 1 with it off, so two bakes
   * agree on their G-buffer when they agree on that.
   */
  const gbufferCache = new WeakMap();
  async function gbufferOf(scene, denoise) {
    let perScene = gbufferCache.get(scene);
    if (perScene === undefined) {
      perScene = new Map();
      gbufferCache.set(scene, perScene);
    }
    const key = denoise === null ? 'off' : `range ${denoise.range}`;
    if (!perScene.has(key)) {
      const g = await bakeGBuffer(scene, { quality: 'low', denoise });
      if (!g.ok) throw new Error(`G-buffer bake failed: ${g.error}`);
      const out = { atlasSize: g.atlasSize, atlasSlices: g.atlasSlices, meshRects: g.meshRects, position: g.position, unocclude: g.unocclude, normal: g.normal };
      g.destroy();
      perScene.set(key, out);
    }
    return perScene.get(key);
  }

  /** Insist a G-buffer bake laid the atlas out like the lightmap bake it explains. */
  function sameLayout(gbuffer, result, what) {
    if (gbuffer.atlasSize[0] !== result.atlasSize[0] || gbuffer.atlasSlices !== result.atlasSlices) {
      throw new Error(`${what}: the G-buffer bake laid the atlas out differently (${gbuffer.atlasSize} × ${gbuffer.atlasSlices}) from the lightmap bake (${result.atlasSize} × ${result.atlasSlices})`);
    }
  }

  /** Accessors into a G-buffer: normal (rgba32f words → rgb), un-occlusion mask and position per atlas texel. */
  function gbufferAccessors(gbuffer, slice) {
    const W = gbuffer.atlasSize[0];
    const H = gbuffer.atlasSize[1];
    const normalWords = gbuffer.normal[slice].data;
    const unocclude = gbuffer.unocclude[slice].data;
    const position = gbuffer.position[slice].data;
    const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H;
    return {
      W,
      H,
      normal: (x, y) => {
        if (!inside(x, y)) return [0, 0, 0];
        const o = (y * W + x) * 4;
        return [wordToF32(normalWords[o]), wordToF32(normalWords[o + 1]), wordToF32(normalWords[o + 2])];
      },
      occlusion: (x, y) => (inside(x, y) ? unocclude[(y * W + x) * 4] : 0),
      position: (x, y) => {
        const o = (y * W + x) * 4;
        return [position[o], position[o + 1], position[o + 2], position[o + 3]];
      },
    };
  }

  /** rgb accessor into an array of rgbah layers, 0 outside the atlas. */
  function rgbOf(layers, W, H) {
    return (x, y, layer) => {
      if (x < 0 || y < 0 || x >= W || y >= H) return [0, 0, 0];
      const o = (y * W + x) * 4;
      const data = layers[layer].data;
      return [wordToF32(data[o]), wordToF32(data[o + 1]), wordToF32(data[o + 2])];
    };
  }

  /**
   * The JNLM model over a whole bake: per atlas slice (× SH layers), every
   * texel with a valid normal gets `jnlmTexel`; the others keep their light.
   * Returns rgbah words per layer, then the dilate model over them.
   */
  function modeledFinishing(result, gbuffer, images, denoise, shLayers) {
    const [W, H] = result.atlasSize;
    const albedo = albedoAtlasOf(result, images);
    const raw = result.rawLightmap;
    const rgb = rgbOf(raw, W, H);
    const denoisedLayers = [];
    for (let slice = 0; slice < result.atlasSlices; slice++) {
      const gb = gbufferAccessors(gbuffer, slice);
      const sliceBase = slice * shLayers;
      for (let i = 0; i < shLayers; i++) {
        const layer = sliceBase + i;
        const out = Uint16Array.from(raw[layer].data);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const r = jnlmTexel(x, y, layer, sliceBase, shLayers === 4, denoise.strength, denoise.range, rgb, albedo(slice), gb.normal, gb.occlusion);
            if (r.empty) continue;
            const o = (y * W + x) * 4;
            out[o] = f16Word(r.rgb[0]);
            out[o + 1] = f16Word(r.rgb[1]);
            out[o + 2] = f16Word(r.rgb[2]);
          }
        }
        denoisedLayers.push({ width: W, height: H, data: out });
      }
    }
    return denoisedLayers.map((l) => ({ width: W, height: H, data: dilateAtlas(l.data, W, H).words }));
  }

  /** Compare a finished lightmap layer with a model layer, texel by texel (rgb; alpha must match exactly). */
  function compareLayer(report, gotImage, wantData) {
    const { width: W, height: H } = gotImage;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const o = (y * W + x) * 4;
        const g = gotImage.data;
        if (g[o + 3] !== wantData[o + 3]) {
          report.checked++;
          report.mismatches++;
          if (!report.worst) report.worst = { where: [x, y], alpha: 'got ' + g[o + 3] + ', want ' + wantData[o + 3] };
          continue;
        }
        recordTexel(report, [x, y], [wordToF32(g[o]), wordToF32(g[o + 1]), wordToF32(g[o + 2])], [wordToF32(wantData[o]), wordToF32(wantData[o + 1]), wordToF32(wantData[o + 2])], TOL_COPIED_OR_FILTERED);
      }
    }
    report.maxUlp = round3(report.maxUlp);
    report.maxRel = +report.maxRel.toExponential(2);
    report.ok = report.mismatches === 0;
    return report;
  }

  const TOL_COPIED_OR_FILTERED = { ulp: ULP_TOL, rel: REL_TOL };

  /** How much a finishing pass moved the light: mean |after − before| over texels lit in both, relative to the mean light. */
  function changeScale(before, after) {
    let sumDiff = 0;
    let sumAbs = 0;
    let n = 0;
    for (let i = 0; i < before.data.length; i += 4) {
      if (wordToF32(before.data[i + 3]) < 0.5 || wordToF32(after.data[i + 3]) < 0.5) continue;
      for (let c = 0; c < 3; c++) {
        const b = wordToF32(before.data[i + c]);
        const a = wordToF32(after.data[i + c]);
        sumDiff += Math.abs(a - b);
        sumAbs += Math.abs(b);
      }
      n += 3;
    }
    return n === 0 ? 0 : sumDiff / Math.max(sumAbs, 1e-12);
  }

  /* ---------------------------------------------------------------- */
  /* scene 2 — a 2×2 block of coplanar quads in four charts (seams)     */
  /* ---------------------------------------------------------------- */

  /** Chart cells of the block, in texels of its 40×24 image: col → U, row → V. */
  const BLOCK = { cols: [[2, 18], [22, 38]], rows: [[2, 10], [14, 22]], y: 0.04 };

  /**
   * Four coplanar floor quads, each mapped to its own chart with a gap to
   * the next: four seams along the block's cross — two vertical, two
   * horizontal — all at integer texel coordinates, so the seam lines run
   * through texel centers. A small closed box stands away from the plane so
   * the acceleration bounds are not symmetric about it (§9.5). An omni light
   * gives every cell its own level, so a blend is visible.
   */
  function blockScene(BakeScene) {
    const scene = new BakeScene();
    const block = { positions: [], uv2: [] };
    const cells = [];
    for (let row = 0; row < 2; row++) {
      for (let col = 0; col < 2; col++) {
        const [U0, U1] = BLOCK.cols[col];
        const [V0, V1] = BLOCK.rows[row];
        const q = [
          [col, BLOCK.y, row + 1],
          [col + 1, BLOCK.y, row + 1],
          [col + 1, BLOCK.y, row],
          [col, BLOCK.y, row],
        ]; // p00, p10, p11, p01
        const chart = { u0: U0 / 40, u1: U1 / 40, v0: V0 / 24, v1: V1 / 24 };
        pushQuad(block, q, chart);
        cells.push({
          corners: q.map((p, k) => {
            const uv = [
              [U0, V0],
              [U1, V0],
              [U1, V1],
              [U0, V1],
            ][k];
            return { world: p, atlas: uv };
          }),
        });
      }
    }
    const albedo = new Uint8Array(40 * 24 * 4);
    const emission = new Uint16Array(40 * 24 * 4);
    for (let y = 0; y < 24; y++) {
      for (let x = 0; x < 40; x++) {
        const cxT = x + 0.5;
        const cyT = y + 0.5;
        const inside = BLOCK.cols.some(([a, b]) => cxT >= a + 0.4 && cxT <= b - 0.4) && BLOCK.rows.some(([a, b]) => cyT >= a + 0.4 && cyT <= b - 0.4);
        if (inside) {
          const o = (y * 40 + x) * 4;
          albedo[o] = 200;
          albedo[o + 1] = 200;
          albedo[o + 2] = 200;
          albedo[o + 3] = 255;
        }
      }
    }
    scene.addMesh({
      ...meshOf(block),
      lightmapSizeHint: [40, 24],
      albedoOnUv2: { width: 40, height: 24, data: albedo },
      emissionOnUv2: { width: 40, height: 24, data: emission },
    });
    const box = { positions: [], uv2: [] };
    boxFaces([2.5, 0.8, 2.5], 0.3, 0.3, 0.3).forEach((face, i) => {
      const col = i % 3;
      const row = Math.floor(i / 3);
      pushQuad(box, face, { u0: (1 + 4.5 * col) / 16, u1: (5 + 4.5 * col) / 16, v0: (1 + 7 * row) / 16, v1: (7 + 7 * row) / 16 });
    });
    const boxAlbedo = new Uint8Array(16 * 16 * 4);
    for (let i = 0; i < 16 * 16; i++) boxAlbedo.set([150, 150, 160, 255], i * 4);
    scene.addMesh({
      ...meshOf(box),
      lightmapSizeHint: [16, 16],
      albedoOnUv2: { width: 16, height: 16, data: boxAlbedo },
      emissionOnUv2: { width: 16, height: 16, data: new Uint16Array(16 * 16 * 4) },
    });
    scene.addOmniLight({ position: [0.7, 1.6, 0.9], range: 7, energy: 3, size: 0.1 });
    return { scene, cells };
  }

  /** `Vector3::operator<`: lexicographic in x, then y, then z. */
  const lessPoint = (a, b) => a[0] < b[0] || (a[0] === b[0] && (a[1] < b[1] || (a[1] === b[1] && a[2] < b[2])));

  /**
   * The seams `LightmapperRD` finds in the block, in detection order: per
   * cell in mesh order, per triangle of the cell ([0,2,1] then [0,3,2]), per
   * edge, the first time an edge turns up that was seen before with other
   * UVs (`seams.sort()` keeps the order within a slice). `a` is the edge
   * being processed, `b` the one stored earlier.
   */
  function seamsOfCells(cells) {
    const seen = new Map();
    const seams = [];
    const key = (p) => p.map((v) => v.toFixed(6)).join(',');
    cells.forEach((cell, cellIndex) => {
      for (const tri of [[0, 2, 1], [0, 3, 2]]) {
        for (let k = 0; k < 3; k++) {
          const c0 = cell.corners[tri[k]];
          const c1 = cell.corners[tri[(k + 1) % 3]];
          // Canonical order by position (`if (edge.b < edge.a) SWAP(…)`).
          const [first, second] = lessPoint(c1.world, c0.world) ? [c1, c0] : [c0, c1];
          const k1 = key(first.world);
          const k2 = key(second.world);
          const id = k1 + '|' + k2;
          const previous = seen.get(id);
          if (previous === undefined) {
            seen.set(id, { cellIndex, a: [first.atlas, second.atlas] });
          } else if (previous.cellIndex !== cellIndex && (previous.a[0][0] !== first.atlas[0] || previous.a[0][1] !== first.atlas[1])) {
            seams.push({ a: [first.atlas, second.atlas], b: previous.a, cells: [previous.cellIndex, cellIndex] });
          }
        }
      }
    });
    return seams;
  }

  /**
   * Fill coverage of an atlas layer as the triangle pass leaves its depth:
   * per chart rectangle `[u0, u1) × [v0, v1)` in texels, a texel is covered
   * when its sample (x + 1, y + 1) lies in it — the top-left rule when the
   * edges are on texel boundaries (left and top edges own the sample, right
   * and bottom do not), the plain interior otherwise. `charts` are
   * `{ rect, u0, u1, v0, v1 }` with u/v in image texels of mesh `rect`.
   */
  function fillMask(result, slice, charts) {
    const [W, H] = result.atlasSize;
    const mask = new Uint8Array(W * H);
    for (const chart of charts) {
      const rect = result.meshRects[chart.rect];
      const ox = rect.offset[0] * W;
      const oy = rect.offset[1] * H;
      const u0 = chart.u0 + ox;
      const v0 = chart.v0 + oy;
      const u1 = chart.u1 + ox;
      const v1 = chart.v1 + oy;
      for (let y = Math.max(0, Math.floor(v0 - 1)); y <= Math.min(H - 1, Math.floor(v1)); y++) {
        for (let x = Math.max(0, Math.floor(u0 - 1)); x <= Math.min(W - 1, Math.floor(u1)); x++) {
          if (x + 1 >= u0 && x + 1 < u1 && y + 1 >= v0 && y + 1 < v1) mask[y * W + x] = 1;
        }
      }
    }
    return mask;
  }

  /** The block's cells as chart rectangles. */
  function blockCharts(cells) {
    return cells.map((cell) => ({ rect: 0, u0: cell.corners[0].atlas[0], v0: cell.corners[0].atlas[1], u1: cell.corners[1].atlas[0], v1: cell.corners[3].atlas[1] }));
  }

  /** The far box's charts: six faces in a 3×2 grid of its 16×16 image. */
  function boxCharts() {
    return Array.from({ length: 6 }, (_, i) => {
      const col = i % 3;
      const row = Math.floor(i / 3);
      return { rect: 1, u0: 1 + 4.5 * col, v0: 1 + 7 * row, u1: 5 + 4.5 * col, v1: 7 + 7 * row };
    });
  }

  /** Cross-check the assumed fill rule where it is unambiguous: samples well inside a chart are covered, far outside are not. */
  function coverageAgrees(gbuffer, result, cells, rectIndex) {
    const [W, H] = result.atlasSize;
    const rect = result.meshRects[rectIndex];
    const ox = rect.offset[0] * W;
    const oy = rect.offset[1] * H;
    const rectW = rect.scale[0] * W;
    const rectH = rect.scale[1] * H;
    const position = gbuffer.position[rect.slice].data;
    let inside = 0;
    let outside = 0;
    for (let y = Math.max(0, Math.floor(oy - 2)); y <= Math.min(H - 1, Math.ceil(oy + rectH + 1)); y++) {
      for (let x = Math.max(0, Math.floor(ox - 2)); x <= Math.min(W - 1, Math.ceil(ox + rectW + 1)); x++) {
        const sx = x + 1 - ox;
        const sy = y + 1 - oy;
        let depthIn = -Infinity; // distance inside the nearest chart (negative: outside)
        for (const cell of cells) {
          const u0 = cell.corners[0].atlas[0];
          const v0 = cell.corners[0].atlas[1];
          const u1 = cell.corners[1].atlas[0];
          const v1 = cell.corners[3].atlas[1];
          const d = Math.min(sx - u0, u1 - sx, sy - v0, v1 - sy);
          depthIn = Math.max(depthIn, d);
        }
        const covered = position[(y * W + x) * 4 + 3] >= 0.5;
        if (depthIn > 0.25) {
          inside++;
          if (!covered) return { ok: false, where: [x, y], problem: 'a sample well inside a chart is not covered' };
        } else if (depthIn < -1.6) {
          outside++;
          if (covered) return { ok: false, where: [x, y], problem: 'a sample far outside every chart is covered' };
        }
      }
    }
    return { ok: true, inside, outside };
  }

  /* ---------------------------------------------------------------- */
  /* Part 1 — the micro-scenes                                         */
  /* ---------------------------------------------------------------- */

  async function sceneChecks() {
    const out = {};

    /* --- dilate, bit for bit (denoiser off) --------------------------- */
    {
      const scene = slabFloorScene(0, BakeScene);
      const result = await bake(scene, { denoise: null });
      let texels = 0;
      let mismatches = 0;
      let shifted = 0;
      let filled = 0;
      let worst = null;
      for (let s = 0; s < result.atlasSlices; s++) {
        const raw = result.rawLightmap[s];
        const model = dilateAtlas(raw.data, raw.width, raw.height);
        const got = result.lightmap[s].data;
        for (let i = 0; i < got.length; i += 4) {
          texels++;
          const rawLit = wordToF32(raw.data[i + 3]) > 0.5;
          const modelLit = wordToF32(model.words[i + 3]) > 0.5;
          // §9.11: a lit texel whose left neighbor is lit takes THAT texel's light.
          if (rawLit && i >= 8 && wordToF32(raw.data[i - 1]) > 0.5 && (raw.data[i] !== raw.data[i - 4] || raw.data[i + 1] !== raw.data[i - 3] || raw.data[i + 2] !== raw.data[i - 2])) shifted++;
          if (!rawLit && modelLit) filled++;
          if (got[i] !== model.words[i] || got[i + 1] !== model.words[i + 1] || got[i + 2] !== model.words[i + 2] || got[i + 3] !== model.words[i + 3]) {
            mismatches++;
            if (!worst) worst = { texel: i / 4, got: Array.from(got.slice(i, i + 4)), want: Array.from(model.words.slice(i, i + 4)) };
          }
        }
      }
      out.dilateExact = { texels, mismatches, shifted, filled, worst, ok: mismatches === 0 };
    }

    /* --- denoise: three parameter sets, then SH ----------------------- */
    {
      const scene = slabFloorScene(0, BakeScene);
      const images = [scene.resolveMeshes()[0].albedoOnUv2];
      for (const [name, denoise, sh] of [
        ['range3', { strength: 1, range: 3 }, false],
        ['weak', { strength: 0.4, range: 3 }, false],
        ['range1', { strength: 1, range: 1 }, false],
        ['sh', { strength: 1, range: 2 }, true],
      ]) {
        const result = await bake(scene, { denoise, bakeDirectionalSH: sh });
        const gbuffer = await gbufferOf(scene, denoise);
        sameLayout(gbuffer, result, `denoise:${name}`);
        const shLayers = sh ? 4 : 1;
        const model = modeledFinishing(result, gbuffer, images, denoise, shLayers);
        const report = newReport();
        let moved = 0;
        let checksum = 0;
        for (let layer = 0; layer < model.length; layer++) {
          compareLayer(report, result.lightmap[layer], model[layer].data);
          moved = Math.max(moved, changeScale(result.rawLightmap[layer], result.lightmap[layer]));
          const data = result.lightmap[layer].data;
          for (let i = 0; i < data.length; i++) checksum += wordToF32(data[i]);
        }
        report.moved = round3(moved);
        // The finished lightmap's sum: parameter sets that reach the kernel give different sums.
        report.checksum = Math.round(checksum * 1e4) / 1e4;
        out['denoise:' + name] = report;
      }
    }

    /* --- seams -------------------------------------------------------- */
    {
      const { scene, cells } = blockScene(BakeScene);
      const seams = seamsOfCells(cells);
      const meshes = scene.resolveMeshes();
      const images = meshes.map((m) => m.albedoOnUv2);

      // debug: the seam lines paint yellow, everything else is untouched.
      {
        const result = await bake(scene, { denoise: null, blendSeamsDebug: true });
        const gbuffer = await gbufferOf(scene, null);
        sameLayout(gbuffer, result, 'seams:debug');
        out['seams:debug'] = seamReport(result, gbuffer, cells, images, null, 1, true);
      }
      {
        const result = await bake(scene, { denoise: null });
        const gbuffer = await gbufferOf(scene, null);
        out['seams:blend'] = seamReport(result, gbuffer, cells, images, null, 1, false);
      }
      {
        const result = await bake(scene, { denoise: { strength: 1, range: 3 } });
        const gbuffer = await gbufferOf(scene, { strength: 1, range: 3 });
        out['seams:full'] = seamReport(result, gbuffer, cells, images, { strength: 1, range: 3 }, 1, false);
      }
    }

    function seamReport(result, gbuffer, cells, images, denoise, shLayers, debug) {
      const [W, H] = result.atlasSize;
      sameLayout(gbuffer, result, 'seams');
      const coverage = coverageAgrees(gbuffer, result, cells, 0);
      if (!coverage.ok) return { ok: false, error: `${coverage.problem} at ${coverage.where}` };
      // The light as BLEND SEAMS finds it: the dilate of the un-finished
      // lightmap, or of the JNLM model when the denoiser ran.
      let before = result.rawLightmap;
      if (denoise !== null) before = modeledFinishing(result, gbuffer, images, denoise, shLayers);
      else before = before.map((l) => ({ width: l.width, height: l.height, data: dilateAtlas(l.data, l.width, l.height).words }));
      const rect = result.meshRects[0];
      const slice = rect.slice;
      const ox = rect.offset[0] * result.atlasSize[0];
      const oy = rect.offset[1] * result.atlasSize[1];
      // Every triangle of the slice is re-drawn for the mask: the block's cells, and the box's faces when it shares the slice.
      const mask = fillMask(result, slice, result.meshRects[1].slice === slice ? [...blockCharts(cells), ...boxCharts()] : blockCharts(cells));
      const seams = seamsOfCells(cells).map((s) => ({
        a: s.a.map((p) => [p[0] + ox, p[1] + oy]),
        b: s.b.map((p) => [p[0] + ox, p[1] + oy]),
      }));
      const model = simulateSeamBlend(before[slice].data, W, H, mask, seams, debug);
      const report = newReport();
      let yellow = 0;
      for (let i = 0; i < model.touched.length; i++) yellow += model.touched[i];
      const got = result.lightmap[slice].data;
      if (debug) {
        // Exactly the predicted line fragments are (1, 1, 0) with their
        // alpha kept, exactly the predicted chart texels are (1, 0, 1), and
        // everything else is bit for bit what the dilate left.
        let wrongPaint = 0;
        let wrongMask = 0;
        let wrongKeep = 0;
        const unpainted = [];
        const stray = [];
        for (let t = 0; t < W * H; t++) {
          const o = t * 4;
          const yellow = got[o] === f16Word(1) && got[o + 1] === f16Word(1) && got[o + 2] === f16Word(0);
          const pink = got[o] === f16Word(1) && got[o + 1] === f16Word(0) && got[o + 2] === f16Word(1);
          report.checked++;
          if (model.touched[t]) {
            if (!yellow || got[o + 3] !== before[slice].data[o + 3]) {
              report.mismatches++;
              wrongPaint++;
              if (unpainted.length < 24) unpainted.push([t % W, Math.floor(t / W), yellow ? 'alpha changed' : pink ? 'magenta' : 'untouched']);
            }
          } else if (model.magenta[t]) {
            if (!pink) {
              report.mismatches++;
              wrongMask++;
              if (stray.length < 24) stray.push([t % W, Math.floor(t / W), yellow ? 'yellow' : 'not magenta']);
            }
          } else if (yellow || pink || got[o] !== before[slice].data[o] || got[o + 1] !== before[slice].data[o + 1] || got[o + 2] !== before[slice].data[o + 2] || got[o + 3] !== before[slice].data[o + 3]) {
            report.mismatches++;
            wrongKeep++;
            if (stray.length < 24) stray.push([t % W, Math.floor(t / W), yellow ? 'yellow' : pink ? 'magenta' : 'changed']);
          }
          if (report.mismatches === 1 && !report.worst) report.worst = { where: [t % W, Math.floor(t / W)], got: Array.from(got.slice(o, o + 4)) };
        }
        let magentaCount = 0;
        for (let t = 0; t < W * H; t++) magentaCount += model.magenta[t];
        report.yellow = yellow;
        report.magenta = magentaCount;
        report.wrongPaint = wrongPaint;
        report.wrongMask = wrongMask;
        report.wrongKeep = wrongKeep;
        report.unpainted = unpainted;
        report.stray = stray;
      } else {
        const deviations = [];
        report.deviations = deviations;
        for (let t = 0; t < W * H; t++) {
          if (!model.touched[t]) continue;
          const o = t * 4;
          report.checked++;
          if (got[o + 3] !== model.words[o + 3]) {
            report.mismatches++;
            if (!report.worst) report.worst = { where: [t % W, Math.floor(t / W)], problem: 'alpha changed' };
            continue;
          }
          const beforeMismatch = report.mismatches;
          recordTexel(report, [t % W, Math.floor(t / W)], [wordToF32(got[o]), wordToF32(got[o + 1]), wordToF32(got[o + 2])], [wordToF32(model.words[o]), wordToF32(model.words[o + 1]), wordToF32(model.words[o + 2])], TOL_COPIED_OR_FILTERED);
          if (report.mismatches !== beforeMismatch && deviations.length < 40) {
            deviations.push({
              where: [t % W, Math.floor(t / W)],
              got: [wordToF32(got[o]), wordToF32(got[o + 2])],
              want: [wordToF32(model.words[o]), wordToF32(model.words[o + 2])],
              own: [wordToF32(before[slice].data[o]), wordToF32(before[slice].data[o + 2])],
            });
          }
        }
        // … and no other texel changed.
        for (let t = 0; t < W * H; t++) {
          if (model.touched[t]) continue;
          const o = t * 4;
          if (got[o] !== before[slice].data[o] || got[o + 1] !== before[slice].data[o + 1] || got[o + 2] !== before[slice].data[o + 2] || got[o + 3] !== before[slice].data[o + 3]) {
            report.checked++;
            report.mismatches++;
            if (!report.worst) report.worst = { where: [t % W, Math.floor(t / W)], problem: 'a texel no seam fragment reaches was changed' };
          }
        }
        report.blended = yellow;
        report.rect = [ox, oy];
      }
      report.seams = seams.length;
      report.inapplicable = model.inapplicable;
      report.coverage = coverage;
      report.maxUlp = round3(report.maxUlp);
      report.maxRel = +report.maxRel.toExponential(2);
      report.ok = report.mismatches === 0 && model.inapplicable === 0;
      return report;
    }

    /* --- shadowmasks -------------------------------------------------- */
    {
      /**
       * The raw shadowmask the primary kernel stores for a dynamic light
       * straight down: per texel, 0 when its normal has no upward
       * component (attenuation 0 → return before tracing), else 1 unless a
       * vertical ray from the texel's G-buffer position enters the slab.
       * `known` is false within a quarter texel of the umbra edge.
       */
      const analyticShadowmask = (gbuffer, slice) => {
        const gb = gbufferAccessors(gbuffer, slice);
        const { W, H } = gb;
        const words = new Uint16Array(W * H * 4);
        const known = new Uint8Array(W * H);
        const { cx, cz, hx, hz } = SLAB;
        const floorTexel = 2 / 27.2; // world units per floor texel
        const margin = 0.25 * floorTexel;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const o = (y * W + x) * 4;
            const n = gb.normal(x, y);
            if (Math.hypot(n[0], n[1], n[2]) < 0.5) continue; // empty texel: nothing stored
            words[o + 3] = f16Word(1);
            if (n[1] <= 1e-4) {
              words[o] = words[o + 1] = words[o + 2] = 0;
              known[y * W + x] = 1;
              continue;
            }
            const p = gb.position(x, y);
            if (p[1] > SLAB.cy) {
              words[o] = words[o + 1] = words[o + 2] = f16Word(1);
              known[y * W + x] = 1;
              continue;
            }
            const inX = Math.min(p[0] - (cx - hx), cx + hx - p[0]);
            const inZ = Math.min(p[2] - (cz - hz), cz + hz - p[2]);
            const inside = Math.min(inX, inZ);
            if (inside > margin) {
              words[o] = words[o + 1] = words[o + 2] = 0;
              known[y * W + x] = 1;
            } else if (inside < -margin) {
              words[o] = words[o + 1] = words[o + 2] = f16Word(1);
              known[y * W + x] = 1;
            } else {
              unknown++;
            }
          }
        }
        return { words, known, unknown };
      };

      /** Every known texel's byte against the model's; `tolerance` in bytes (0 = exact). */
      const shadowReport = (result, modelWords, modelKnown, tolerance) => {
        const [W, H] = result.atlasSize;
        let checked = 0;
        let mismatches = 0;
        let maxByte = 0;
        let worst = null;
        for (let s = 0; s < result.atlasSlices; s++) {
          const got = result.shadowmasks[s].data;
          for (let t = 0; t < W * H; t++) {
            if (!modelKnown[s][t]) continue;
            checked++;
            const o = t * 4;
            const want = Math.round(wordToF32(modelWords[s][o]) * 255);
            maxByte = Math.max(maxByte, Math.abs(got[t] - want));
            if (Math.abs(got[t] - want) > tolerance) {
              mismatches++;
              if (!worst) worst = { where: [s, t % W, Math.floor(t / W)], got: got[t], want };
            }
          }
        }
        return { checked, mismatches, maxByte, worst, ok: mismatches === 0 };
      };

      // raw: the dilate of the analytic shadowmask, byte for byte.
      {
        const scene = slabFloorScene(1, BakeScene);
        const result = await bake(scene, { denoise: null, bakeShadowmask: true });
        const gbuffer = await gbufferOf(scene, null);
        sameLayout(gbuffer, result, 'shadowmask:raw');
        const modelWords = [];
        const modelKnown = [];
        let unknown = 0;
        for (let s = 0; s < result.atlasSlices; s++) {
          const a = analyticShadowmask(gbuffer, s);
          unknown += a.unknown;
          const d = dilateAtlas(a.words, result.atlasSize[0], result.atlasSize[1]);
          modelWords.push(d.words);
          modelKnown.push(d.from.map((src, t) => (wordToF32(d.words[t * 4 + 3]) > 0.5 ? a.known[src] : 1)));
        }
        out['shadowmask:raw'] = shadowReport(result, modelWords, modelKnown);
        out['shadowmask:raw'].unknown = unknown;
        out['shadowmask:raw'].warnings = result.warnings;
      }
      // denoised: the JNLM (rgba8unorm) of the analytic shadowmask, then the dilate — within a byte.
      {
        const scene = slabFloorScene(1, BakeScene);
        const denoise = { strength: 1, range: 3 };
        const result = await bake(scene, { denoise, bakeShadowmask: true });
        const gbuffer = await gbufferOf(scene, denoise);
        sameLayout(gbuffer, result, 'shadowmask:denoised');
        const images = [scene.resolveMeshes()[0].albedoOnUv2];
        const albedo = albedoAtlasOf(result, images);
        const [W, H] = result.atlasSize;
        const modelWords = [];
        const modelKnown = [];
        for (let s = 0; s < result.atlasSlices; s++) {
          const a = analyticShadowmask(gbuffer, s);
          const gb = gbufferAccessors(gbuffer, s);
          // Unknown texels (the umbra's edge band) poison every texel whose
          // search or patch window touches them.
          const reach = denoise.range + 3;
          const nearUnknown = new Uint8Array(W * H);
          for (let t = 0; t < W * H; t++) {
            if (a.known[t]) continue;
            const x = t % W;
            const y = Math.floor(t / W);
            for (let dy = -reach; dy <= reach; dy++) for (let dx = -reach; dx <= reach; dx++) {
              const px = x + dx;
              const py = y + dy;
              if (px >= 0 && py >= 0 && px < W && py < H) nearUnknown[py * W + px] = 1;
            }
          }
          const rgb = (x, y) => {
            if (x < 0 || y < 0 || x >= W || y >= H) return [0, 0, 0];
            const o = (y * W + x) * 4;
            return [wordToF32(a.words[o]), wordToF32(a.words[o + 1]), wordToF32(a.words[o + 2])];
          };
          const denoised = Uint16Array.from(a.words);
          for (let y = 0; y < H; y++) {
            for (let x = 0; x < W; x++) {
              const n = gb.normal(x, y);
              if (Math.hypot(n[0], n[1], n[2]) <= 1e-6) continue;
              const r = jnlmTexel(x, y, 0, 0, false, denoise.strength, denoise.range, rgb, albedo(s), gb.normal, gb.occlusion);
              // The rgba8unorm store quantizes each channel to a byte (they are all equal).
              const v = Math.round(Math.max(0, Math.min(1, r.rgb[0])) * 255);
              const o = (y * W + x) * 4;
              denoised[o] = f16Word(v / 255);
              denoised[o + 1] = denoised[o];
              denoised[o + 2] = denoised[o];
            }
          }
          const known = a.known.map((k, t) => (k && !nearUnknown[t] ? 1 : 0));
          const d = dilateAtlas(denoised, W, H);
          modelWords.push(d.words);
          modelKnown.push(d.from.map((src, t) => (wordToF32(d.words[t * 4 + 3]) > 0.5 ? known[src] : 1)));
        }
        // A byte of difference is rounding: f32 and exp() on the GPU, f64 here.
        out['shadowmask:denoised'] = shadowReport(result, modelWords, modelKnown, 1);
      }
      // no dynamic directional light: no shadowmask, Godot's warning.
      {
        const result = await bake(slabFloorScene(0, BakeScene), { denoise: { strength: 1, range: 3 }, bakeShadowmask: true });
        out['shadowmask:none'] = {
          shadowmasks: result.shadowmasks,
          warnings: result.warnings,
          ok: result.shadowmasks === null && result.warnings.length === 1 && /Shadowmask disabled: no directional light/.test(result.warnings[0]),
        };
      }
      // two dynamic lights: the first is baked, Godot says so.
      {
        const result = await bake(slabFloorScene(2, BakeScene), { denoise: { strength: 1, range: 3 }, bakeShadowmask: true });
        out['shadowmask:two'] = {
          slices: result.shadowmasks === null ? null : result.shadowmasks.length,
          warnings: result.warnings,
          ok: result.shadowmasks !== null && result.shadowmasks.length === result.atlasSlices && result.warnings.length === 1 && /^2 directional lights detected for shadowmask baking/.test(result.warnings[0]),
        };
      }
    }

    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Part 2 — the autorun fixture bake                                 */
  /* ---------------------------------------------------------------- */
  function fixtureCheck(r) {
    const out = {};
    const sweep = (img) => {
      let lit = 0;
      let bad = 0;
      let worst = null;
      for (let i = 0; i < img.data.length; i += 4) {
        if (wordToF32(img.data[i + 3]) < 0.5) continue;
        lit++;
        for (let c = 0; c < 3; c++) {
          const x = wordToF32(img.data[i + c]);
          if (!(Number.isFinite(x) && x >= 0)) {
            bad++;
            if (!worst) worst = { texel: i / 4, c, x: String(x) };
          }
        }
      }
      return { lit, bad, worst };
    };
    // Mean absolute step between horizontal neighbours, both lit: the
    // denoiser must shrink it; the dilate's one-texel shift does not change it.
    const roughness = (img) => {
      let sum = 0;
      let n = 0;
      for (let y = 0; y < img.height; y++) {
        for (let x = 0; x + 1 < img.width; x++) {
          const a = (y * img.width + x) * 4;
          const b = a + 4;
          if (wordToF32(img.data[a + 3]) < 0.5 || wordToF32(img.data[b + 3]) < 0.5) continue;
          for (let c = 0; c < 3; c++) sum += Math.abs(wordToF32(img.data[a + c]) - wordToF32(img.data[b + c]));
          n += 3;
        }
      }
      return n === 0 ? 0 : sum / n;
    };
    if (!r || !r.ok) return { skipped: 'no autorun result' };
    out.atlas = r.atlasSize;
    out.slices = r.atlasSlices;
    out.rayCount = r.rayCount;
    out.warnings = r.warnings;
    out.shadowmasks = r.shadowmasks === null ? null : r.shadowmasks.length;
    let litMismatch = 0;
    let paddingExpected = 0;
    let checked = 0;
    let worst = null;
    let rawRough = 0;
    let finRough = 0;
    let rawMean = 0;
    let finMean = 0;
    for (let s = 0; s < r.atlasSlices; s++) {
      const raw = r.rawLightmap[s];
      const fin = r.lightmap[s];
      out['sweepRaw' + s] = sweep(raw);
      out['sweepFinished' + s] = sweep(fin);
      rawRough += roughness(raw);
      finRough += roughness(fin);
      const { width: W, height: H } = raw;
      const model = dilateAtlas(raw.data, W, H).words;
      for (let i = 0; i < fin.data.length; i += 4) {
        const rawLit = wordToF32(raw.data[i + 3]) > 0.5;
        const modelLit = wordToF32(model[i + 3]) > 0.5;
        const finLit = wordToF32(fin.data[i + 3]) > 0.5;
        if (rawLit) {
          rawMean += Math.max(wordToF32(raw.data[i]), wordToF32(raw.data[i + 1]), wordToF32(raw.data[i + 2]));
        }
        if (finLit) {
          finMean += Math.max(wordToF32(fin.data[i]), wordToF32(fin.data[i + 1]), wordToF32(fin.data[i + 2]));
        }
        if (!rawLit && modelLit) paddingExpected++;
        checked++;
        if (finLit !== modelLit) {
          litMismatch++;
          if (!worst) worst = { slice: s, texel: i / 4, rawLit, wantLit: modelLit, gotLit: finLit };
        }
      }
    }
    out.litSet = { checked, paddingExpected, mismatches: litMismatch, worst };
    out.roughness = { raw: round3(rawRough), finished: round3(finRough), ratio: +(finRough / Math.max(rawRough, 1e-12)).toFixed(4) };
    const rawSweepLit = r.atlasSlices === 0 ? 0 : Array.from({ length: r.atlasSlices }, (_, s) => out['sweepRaw' + s].lit).reduce((a, b) => a + b, 0);
    const finSweepLit = Array.from({ length: r.atlasSlices }, (_, s) => out['sweepFinished' + s].lit).reduce((a, b) => a + b, 0);
    out.meanLight = { raw: round3(rawMean / Math.max(1, rawSweepLit)), finished: round3(finMean / Math.max(1, finSweepLit)) };
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* run                                                                */
  /* ---------------------------------------------------------------- */

  // The reference math and the scene builders are pure: expose them for the
  // unit tests (packages/core/test/m5-selfcheck-harness.test.ts) — after
  // every definition, before anything needs a page.
  globalThis.__lightmapperM5Selfcheck = {
    f16Word, wordToF32, f16, ulp16, dilateAtlas, lineFragments, bilinear, simulateSeamBlend, jnlmTexel,
    DILATE_DIRECTIONS, BLEND_SEAMS_UV_OFFSETS, ULP_TOL, REL_TOL,
    slabFloorScene, blockScene, seamsOfCells, fillMask, blockCharts, boxCharts, coverageAgrees,
    albedoAtlasOf, gbufferAccessors, modeledFinishing, fixtureCheck, compareLayer,
    SLAB, SLAB_CELLS, FLOOR_CHART, BLOCK,
  };

  const dbg = globalThis.window.__lightmapperDebug;
  if (!dbg) return JSON.stringify({ error: 'no debug hook (window.__lightmapperDebug)' });
  const { BakeScene, bakeGBuffer, bakeLightmap } = dbg;

  const gpuErrors = [];
  const device = dbg.getDevice ? dbg.getDevice() : null;
  const onUncaptured = (event) => {
    gpuErrors.push(String((event.error && event.error.message) || event.error).split('\n')[0]);
  };
  if (device && device.addEventListener) device.addEventListener('uncapturederror', onUncaptured);
  const report = { gpuErrors, scenes: {} };
  try {
    report.scenes = await sceneChecks();
  } catch (error) {
    report.scenes.threw = String((error && error.stack) || error).slice(0, 1200);
  }
  report.fixture = fixtureCheck(globalThis.window.__lightmapperLastLightmap);
  if (device && device.removeEventListener) device.removeEventListener('uncapturederror', onUncaptured);
  return JSON.stringify(report);
})()
