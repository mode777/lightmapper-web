import { describe, expect, it } from 'vitest';
import { f16ToF32 } from '@lightmapper/core';
import { renderMaterialOnUv2 } from '../src/index.js';

/** A quad (2 triangles) covering the full 0–1 UV2 chart. */
function fullQuad(uv2 = new Float32Array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])): {
  positions: Float32Array;
  uv2: Float32Array;
  triangleCount: number;
} {
  return {
    positions: new Float32Array(6 * 3),
    uv2,
    triangleCount: 2,
  };
}

describe('renderMaterialOnUv2', () => {
  it('fills covered texels with base color and opacity', () => {
    const images = renderMaterialOnUv2(
      fullQuad(),
      { baseColor: [1, 0, 0], opacity: 0.5 },
      { width: 8, height: 8 },
    );
    expect(images.albedo.width).toBe(8);
    // Interior texel center (4+0.5)/8 = 0.5625 → inside.
    const idx = (4 * 8 + 4) * 4;
    expect(images.albedo.data[idx]).toBe(255);
    expect(images.albedo.data[idx + 1]).toBe(0);
    expect(images.albedo.data[idx + 2]).toBe(0);
    expect(images.albedo.data[idx + 3]).toBe(128); // 0.5 opacity rounded
    // Emission defaults to black (f16 zeros).
    expect(images.emission.data[idx + 1]).toBe(0);
  });

  it('metallic removes diffuse albedo (albedo × (1−metallic))', () => {
    const images = renderMaterialOnUv2(
      fullQuad(),
      { baseColor: [1, 1, 1], metallic: 1 },
      { width: 4, height: 4 },
    );
    const idx = (2 * 4 + 2) * 4;
    expect(images.albedo.data[idx]).toBe(0);
    expect(images.albedo.data[idx + 3]).toBe(255); // opacity untouched
  });

  it('emission × energy lands in rgbah', () => {
    const images = renderMaterialOnUv2(
      fullQuad(),
      { emission: [2, 4, 0.5], emissionEnergy: 2 },
      { width: 4, height: 4 },
    );
    const idx = (2 * 4 + 2) * 4;
    expect(f16ToF32(images.emission.data[idx])).toBeCloseTo(4, 5);
    expect(f16ToF32(images.emission.data[idx + 1])).toBeCloseTo(8, 4);
    expect(f16ToF32(images.emission.data[idx + 2])).toBeCloseTo(1, 6);
  });

  it('leaves uncovered texels black/transparent (chart padding)', () => {
    // Small triangle in the corner of the chart.
    const mesh = {
      positions: new Float32Array(9),
      uv2: new Float32Array([0, 0, 0.2, 0, 0, 0.2]),
      triangleCount: 1,
    };
    const images = renderMaterialOnUv2(mesh, { baseColor: [1, 1, 1] }, { width: 16, height: 16 });
    const far = (12 * 16 + 12) * 4;
    expect(images.albedo.data[far]).toBe(0);
    expect(images.albedo.data[far + 3]).toBe(0);
    const near = (1 * 16 + 1) * 4;
    expect(images.albedo.data[near + 3]).toBe(255);
  });

  it('samples the base color texture in the same UV space', () => {
    // 2×2 texture: red top-left, green bottom-right.
    const texture = {
      width: 2,
      height: 2,
      data: new Uint8Array([
        255, 0, 0, 255,
        0, 255, 0, 255,
        0, 255, 0, 255,
        255, 0, 0, 255,
      ]),
    };
    const images = renderMaterialOnUv2(fullQuad(), { baseColorTexture: texture }, { width: 8, height: 8 });
    // UV (0.3, 0.3) → texel (0,0) red; (0.7, 0.7) → (1,1) red; (0.3,0.7) → (0,1) green.
    const at = (u: number, v: number): readonly number[] => {
      const x = Math.min(7, Math.floor(u * 8));
      const y = Math.min(7, Math.floor(v * 8));
      const i = (y * 8 + x) * 4;
      return [images.albedo.data[i], images.albedo.data[i + 1], images.albedo.data[i + 2]];
    };
    expect(at(0.31, 0.31)[0]).toBe(255);
    expect(at(0.31, 0.71)[1]).toBe(255);
  });

  it('defaults to white diffuse for missing materials', () => {
    const images = renderMaterialOnUv2(fullQuad(), undefined, { width: 4, height: 4 });
    const idx = (2 * 4 + 2) * 4;
    expect(images.albedo.data[idx]).toBe(255);
    expect(images.albedo.data[idx + 1]).toBe(255);
    expect(images.albedo.data[idx + 3]).toBe(255);
  });
});

/** A full-chart quad whose texture coordinates are its chart coordinates flipped in v. */
function vFlippedUv(): Float32Array {
  return new Float32Array([0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]);
}

/** An 8-bit image split top / bottom: `top` above the middle row, `bottom` below. */
function splitTexture(top: number[], bottom: number[], width = 2, height = 2): { width: number; height: number; data: Uint8Array<ArrayBuffer> } {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      data.set(top, (y * width + x) * 4);
      if (y >= height / 2) data.set(bottom, (y * width + x) * 4);
    }
  }
  return { width, height, data };
}

describe('renderMaterialOnUv2 — material textures through the mesh UV (M6)', () => {
  const red = [255, 0, 0, 255];
  const green = [0, 255, 0, 255];

  it('a mesh without UV looks its texture up in chart space, clamped (the M2 behavior)', () => {
    const images = renderMaterialOnUv2(fullQuad(), { baseColorTexture: splitTexture(red, green) }, { width: 8, height: 8 });
    const at = (u: number, v: number): readonly number[] => {
      const i = (Math.floor(v * 8) * 8 + Math.floor(u * 8)) * 4;
      return [images.albedo.data[i]!, images.albedo.data[i + 1]!];
    };
    expect(at(0.5, 0.25)).toEqual([255, 0]); // chart top = texture top
    expect(at(0.5, 0.75)).toEqual([0, 255]);
  });

  it('a mesh with UV samples its texture through that UV, interpolated across the chart', () => {
    const mesh = { ...fullQuad(), uv: vFlippedUv() };
    const images = renderMaterialOnUv2(mesh, { baseColorTexture: splitTexture(red, green) }, { width: 8, height: 8 });
    const at = (u: number, v: number): readonly number[] => {
      const i = (Math.floor(v * 8) * 8 + Math.floor(u * 8)) * 4;
      return [images.albedo.data[i]!, images.albedo.data[i + 1]!];
    };
    // The UV flips v: the chart's top row reads the texture's bottom half.
    expect(at(0.5, 0.25)).toEqual([0, 255]);
    expect(at(0.5, 0.75)).toEqual([255, 0]);
    // …and the texture's alpha still carries the opacity.
    expect(images.albedo.data[3 + 0 * 4]).toBe(255);
  });

  it('UV outside 0–1 repeats, like glTF’s and Godot’s default sampler', () => {
    // A 2×2 texture of four colors: red, green (top row), blue, white (bottom).
    const tex = {
      width: 2,
      height: 2,
      data: new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]),
    };
    // UV spanning 0–2 in both axes: every 2×2 block of the 8×8 chart is one whole texture.
    const mesh = { ...fullQuad(), uv: new Float32Array([0, 0, 2, 0, 2, 2, 0, 0, 2, 2, 0, 2]) };
    const images = renderMaterialOnUv2(mesh, { baseColorTexture: tex }, { width: 8, height: 8 });
    const at = (x: number, y: number): string => Array.from(images.albedo.data.subarray((y * 8 + x) * 4, (y * 8 + x) * 4 + 3)).join(',');
    // The texture repeats in both directions: the same 2×2 pattern in every block.
    for (const [x, y, want] of [
      [1, 1, '255,0,0'],
      [3, 1, '0,255,0'],
      [1, 3, '0,0,255'],
      [3, 3, '255,255,255'],
      [5, 1, '255,0,0'],
      [7, 1, '0,255,0'],
      [1, 5, '255,0,0'],
      [7, 7, '255,255,255'],
    ] as const) {
      expect(at(x, y), `texel ${x},${y}`).toBe(want);
    }
  });

  it('a metallic-roughness texture scales metallic per texel: albedo × (1 − metallic × blue)', () => {
    // Blue 255 on the left half of the texture, 0 on the right; metallic 1.
    const mr = splitTexture([0, 0, 255, 255], [0, 0, 255, 255], 2, 1);
    mr.data.set([0, 0, 0, 255], 4); // right texel: blue 0
    const images = renderMaterialOnUv2(fullQuad(), { baseColor: [1, 1, 1], metallic: 1, metallicRoughnessTexture: mr }, { width: 8, height: 8 });
    const left = (3 * 8 + 2) * 4;
    const right = (3 * 8 + 5) * 4;
    expect([images.albedo.data[left]!, images.albedo.data[left + 3]!]).toEqual([0, 255]); // fully metallic: no diffuse, still opaque
    expect([images.albedo.data[right]!, images.albedo.data[right + 3]!]).toEqual([255, 255]);
  });

  it('an emissive texture is multiplied into emission × energy', () => {
    const half = splitTexture([255, 255, 255, 255], [0, 0, 0, 255], 1, 2); // white top, black bottom
    const images = renderMaterialOnUv2(fullQuad(), { emission: [1, 0.5, 0.25], emissionEnergy: 2, emissiveTexture: half }, { width: 8, height: 8 });
    const top = (1 * 8 + 4) * 4;
    const bottom = (6 * 8 + 4) * 4;
    expect([f16ToF32(images.emission.data[top]!), f16ToF32(images.emission.data[top + 1]!), f16ToF32(images.emission.data[top + 2]!)]).toEqual([2, 1, 0.5]);
    expect([f16ToF32(images.emission.data[bottom]!), f16ToF32(images.emission.data[bottom + 1]!)]).toEqual([0, 0]);
  });

  it('opacity is the material’s × the base color texture’s alpha', () => {
    const tex = splitTexture([255, 255, 255, 128], [255, 255, 255, 255], 1, 2);
    const images = renderMaterialOnUv2(fullQuad(), { opacity: 0.5, baseColorTexture: tex }, { width: 8, height: 8 });
    expect(images.albedo.data[(1 * 8 + 4) * 4 + 3]).toBe(Math.round(0.5 * (128 / 255) * 255)); // 64
    expect(images.albedo.data[(6 * 8 + 4) * 4 + 3]).toBe(128);
  });
});

describe('renderMaterialOnUv2 — alpha scissor (glTF alphaMode MASK)', () => {
  it('writes alpha 0 below the cutoff and 1 above it, nothing in between', () => {
    // A texture whose alpha rises along u: 0, 64, 128, 192, 255 …
    const w = 8;
    const tex = { width: w, height: 1, data: new Uint8Array(w * 4) };
    for (let x = 0; x < w; x++) tex.data.set([255, 255, 255, Math.round((x / (w - 1)) * 255)], x * 4);
    const images = renderMaterialOnUv2(fullQuad(), { baseColorTexture: tex, alphaCutoff: 0.5 }, { width: 8, height: 8 });
    const alphas = Array.from({ length: 8 }, (_, x) => images.albedo.data[(4 * 8 + x) * 4 + 3]!);
    expect(alphas).toEqual([0, 0, 0, 0, 255, 255, 255, 255]);
    // Without a cutoff the alpha is kept as it is.
    const plain = renderMaterialOnUv2(fullQuad(), { baseColorTexture: tex }, { width: 8, height: 8 });
    expect(Array.from({ length: 8 }, (_, x) => plain.albedo.data[(4 * 8 + x) * 4 + 3]!)).toEqual([0, 36, 73, 109, 146, 182, 219, 255]);
  });

  it('the cutoff applies to opacity × texture alpha', () => {
    const tex = splitTexture([255, 255, 255, 200], [255, 255, 255, 200], 1, 1);
    // 0.5 × 200/255 = 0.39 < 0.5: cut. 0.75 × 200/255 = 0.59: kept.
    const cut = renderMaterialOnUv2(fullQuad(), { opacity: 0.5, baseColorTexture: tex, alphaCutoff: 0.5 }, { width: 4, height: 4 });
    expect(cut.albedo.data[3]).toBe(0);
    const kept = renderMaterialOnUv2(fullQuad(), { opacity: 0.75, baseColorTexture: tex, alphaCutoff: 0.5 }, { width: 4, height: 4 });
    expect(kept.albedo.data[3]).toBe(255);
  });
});
