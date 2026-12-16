import { describe, expect, it } from 'vitest';
import { parseRadianceHdr } from '../src/hdr.js';

/** Encode an RGBE pixel from linear float RGB (the exact inverse of the decoder's E formula). */
function toRgbe(r: number, g: number, b: number): [number, number, number, number] {
  const max = Math.max(r, g, b);
  if (max <= 0) return [0, 0, 0, 0];
  const e = Math.floor(Math.log2(max)) + 129;
  const f = 2 ** (e - 136);
  return [
    Math.min(255, Math.round(r / f)),
    Math.min(255, Math.round(g / f)),
    Math.min(255, Math.round(b / f)),
    e,
  ];
}

function rleChannel(values: number[]): number[] {
  const out: number[] = [];
  let i = 0;
  while (i < values.length) {
    const v = values[i]!;
    let run = 1;
    while (i + run < values.length && values[i + run] === v && run < 127) run++;
    if (run >= 4) {
      out.push(128 + run, v);
      i += run;
    } else {
      // Literal run until a run of >= 4 or 128 bytes.
      let end = i;
      while (end < values.length && end - i < 128) {
        let r = 1;
        while (end + r < values.length && values[end + r] === values[end] && r < 4) r++;
        if (r >= 4 && end > i) break;
        end += 1;
      }
      const count = end - i;
      out.push(count, ...values.slice(i, end));
      i = end;
    }
  }
  return out;
}

function makeHdr(width: number, height: number, pixels: number[][], rle: boolean): Uint8Array {
  const header = `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`;
  const parts: number[] = [...new TextEncoder().encode(header)];
  for (let y = 0; y < height; y++) {
    const row = pixels.slice(y * width, (y + 1) * width);
    const rgbe = row.map((p) => toRgbe(p[0]!, p[1]!, p[2]!));
    if (rle) {
      parts.push(2, 2, (width >> 8) & 0xff, width & 0xff);
      for (let c = 0; c < 4; c++) parts.push(...rleChannel(rgbe.map((p) => p[c]!)));
    } else {
      for (const p of rgbe) parts.push(...p);
    }
  }
  return Uint8Array.from(parts);
}

describe('parseRadianceHdr', () => {
  const width = 8;
  const height = 3;
  const pixels = [
    [0, 0, 0], [1, 2, 0.5], [4, 0.25, 8], [0.1, 0.2, 0.3], [0, 0, 0], [2, 1, 0.5], [4, 0.25, 8], [0.1, 0.2, 0.3],
    [10, 10, 10], [0.5, 1.5, 2.5], [0, 0, 0], [3, 1, 0.125], [10, 10, 10], [0.5, 1.5, 2.5], [0, 0, 0], [3, 1, 0.125],
    [0.01, 0.02, 0.03], [100, 50, 25], [1, 1, 1], [2, 4, 8], [0.01, 0.02, 0.03], [100, 50, 25], [1, 1, 1], [2, 4, 8],
  ];

  it('decodes flat scanlines, preserving row order (top row = +Y) and linear HDR values', () => {
    const image = parseRadianceHdr(makeHdr(width, height, pixels, false));
    expect(image.width).toBe(width);
    expect(image.height).toBe(height);
    expect(image.data.length).toBe(width * height * 3);
    for (let i = 0; i < pixels.length; i++) {
      for (let c = 0; c < 3; c++) {
        // RGBE has 8-bit mantissa precision; values above 1 are HDR.
        expect(image.data[i * 3 + c]!).toBeCloseTo(pixels[i]![c]!, Math.max(0, Math.floor(Math.log10(pixels[i]![c]!)) - 1));
      }
    }
    expect(Math.max(...image.data)).toBeGreaterThan(50);
  });

  it('decodes new-style RLE scanlines identically to flat data', () => {
    const flat = parseRadianceHdr(makeHdr(width, height, pixels, false));
    const rle = parseRadianceHdr(makeHdr(width, height, pixels, true));
    expect(rle.width).toBe(width);
    expect(rle.height).toBe(height);
    expect(Array.from(rle.data)).toEqual(Array.from(flat.data));
  });

  it('supports wider RLE scanlines with long constant runs and literals', () => {
    const w = 32;
    const h = 2;
    const row: number[][] = [];
    for (let x = 0; x < w; x++) {
      row.push(x < 20 ? [2, 1, 0.5] : [x * 0.25, 1 / (x + 1), 3]);
    }
    const all = [...row, ...row];
    const flat = parseRadianceHdr(makeHdr(w, h, all, false));
    const rle = parseRadianceHdr(makeHdr(w, h, all, true));
    expect(Array.from(rle.data)).toEqual(Array.from(flat.data));
  });

  it('rejects malformed inputs with a descriptive error', () => {
    expect(() => parseRadianceHdr(new Uint8Array([1, 2, 3]))).toThrow(/too short/);
    const badMagic = new TextEncoder().encode('not-hdr\n\n-Y 1 +X 1\n');
    expect(() => parseRadianceHdr(badMagic)).toThrow(/missing/);
    const badFormat = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n');
    expect(() => parseRadianceHdr(badFormat)).toThrow(/unsupported FORMAT/);
    const badRes = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 0\n');
    expect(() => parseRadianceHdr(badRes)).toThrow(/resolution/);
    const truncated = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n');
    expect(() => parseRadianceHdr(truncated)).toThrow(/truncated/);
  });
});
