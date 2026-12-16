/**
 * Radiance RGBE (`.hdr`) equirectangular panorama decoder.
 *
 * A small, dependency-free reader for the Radiance HDR format used by HDRI
 * environment maps: parses the header and resolution line, decodes flat,
 * old-RLE and new-RLE scanlines, and converts RGBE words to linear float
 * RGB (`f = 2^(E − 136)` — the standard Radiance `ldexp(1, E − (128 + 8))`).
 * The result is directly consumable as `Environment.panorama` on a
 * `BakeScene` (`scene.setEnvironment({ panorama: parseRadianceHdr(bytes) })`).
 *
 * Not a port: `@lightmapper/core` takes environment panoramas as float data
 * or ImageBitmap; browsers cannot decode Radiance HDR into an ImageBitmap,
 * so this supplies the float form. Pixels are top row = +Y (the mapping
 * `trace_environment_color` expects: v = acos(y) / π, row 0 = up).
 */

export interface RadianceHdrImage {
  width: number;
  height: number;
  /** Linear RGB, 3 floats per pixel (`width * height * 3`), row 0 = top (+Y). */
  data: Float32Array<ArrayBuffer>;
}

function readLine(bytes: Uint8Array, offset: number): { line: string; next: number } {
  let end = offset;
  while (end < bytes.length && bytes[end] !== 0x0a) end++;
  if (end >= bytes.length) throw new Error('Radiance HDR: unexpected end of header');
  let line = '';
  for (let i = offset; i < end; i++) line += String.fromCharCode(bytes[i]!);
  if (line.endsWith('\r')) line = line.slice(0, -1);
  return { line, next: end + 1 };
}

function readToken(text: string, start: number): { token: string; next: number } {
  let i = start;
  while (i < text.length && (text[i] === ' ' || text[i] === '\t')) i++;
  let end = i;
  while (end < text.length && text[end] !== ' ' && text[end] !== '\t') end++;
  if (end === i) throw new Error('Radiance HDR: missing resolution token');
  return { token: text.slice(i, end), next: end };
}

function decodeRleChannel(
  bytes: Uint8Array,
  offset: number,
  width: number,
  out: Uint8Array,
  outOffset: number,
): number {
  let written = 0;
  while (written < width) {
    if (offset >= bytes.length) throw new Error('Radiance HDR: truncated RLE scanline');
    const code = bytes[offset++]!;
    if (code > 128) {
      const count = code - 128;
      if (count === 0 || written + count > width) throw new Error('Radiance HDR: invalid RLE run');
      if (offset >= bytes.length) throw new Error('Radiance HDR: truncated RLE scanline');
      const value = bytes[offset++]!;
      out.fill(value, outOffset + written, outOffset + written + count);
      written += count;
    } else {
      const count = code;
      if (count === 0 || written + count > width) throw new Error('Radiance HDR: invalid RLE literal');
      if (offset + count > bytes.length) throw new Error('Radiance HDR: truncated RLE scanline');
      out.set(bytes.subarray(offset, offset + count), outOffset + written);
      offset += count;
      written += count;
    }
  }
  return offset;
}

/**
 * Decode a Radiance `.hdr` file (RGBE, flat or RLE) to linear RGB floats.
 * Throws an `Error` with a descriptive message for malformed input.
 */
export function parseRadianceHdr(input: ArrayBuffer | Uint8Array): RadianceHdrImage {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.length < 10) throw new Error('Radiance HDR: input is too short');

  // Header: magic line, key=value lines, blank line, then the resolution line.
  let offset = 0;
  let magic = readLine(bytes, offset);
  offset = magic.next;
  if (!magic.line.startsWith('#?')) throw new Error('Radiance HDR: missing "#?RADIANCE"/"#?RGBE" header');
  let format: string | null = null;
  for (;;) {
    if (offset >= bytes.length) throw new Error('Radiance HDR: unterminated header');
    const { line, next } = readLine(bytes, offset);
    offset = next;
    if (line === '') break;
    if (line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq < 0) continue;
    const key = line.slice(0, eq).trim().toUpperCase();
    const value = line.slice(eq + 1).trim();
    if (key === 'FORMAT') format = value;
    else if (key === 'EXPOSURE') {
      // Radiance writes EXPOSURE lines as cumulative multipliers; the stored
      // RGBE pixels are returned as-is (like stb_image / most loaders).
      const parsed = Number(value);
      if (!(Number.isFinite(parsed) && parsed > 0)) {
        throw new Error(`Radiance HDR: invalid EXPOSURE value "${value}"`);
      }
    }
  }
  if (format !== null && format !== '32-bit_rle_rgbe') {
    throw new Error(`Radiance HDR: unsupported FORMAT "${format}" (only 32-bit_rle_rgbe is supported)`);
  }

  // Resolution line, e.g. "-Y 512 +X 1024".
  const resLine = readLine(bytes, offset);
  offset = resLine.next;
  const t = readToken(resLine.line, 0);
  const t2 = readToken(resLine.line, t.next);
  const t3 = readToken(resLine.line, t2.next);
  const t4 = readToken(resLine.line, t3.next);
  const axisSign0 = t.token[0];
  const axis0 = t.token[1];
  const axisSign1 = t3.token[0];
  const axis1 = t3.token[1];
  const dim0 = Number(t2.token);
  const dim1 = Number(t4.token);
  if (
    (axis0 !== 'Y' && axis0 !== 'X') ||
    (axis1 !== 'Y' && axis1 !== 'X') ||
    axis0 === axis1 ||
    (axisSign0 !== '+' && axisSign0 !== '-') ||
    (axisSign1 !== '+' && axisSign1 !== '-') ||
    !Number.isInteger(dim0) ||
    !Number.isInteger(dim1) ||
    dim0 <= 0 ||
    dim1 <= 0
  ) {
    throw new Error(`Radiance HDR: invalid resolution line "${resLine.line}"`);
  }
  if (axis0 !== 'Y' || axis1 !== 'X') {
    throw new Error(`Radiance HDR: unsupported scanline axis order "${resLine.line}" (expected -Y height +X width)`);
  }
  const height = dim0;
  const width = dim1;
  const flipY = axisSign0 === '+';
  const flipX = axisSign1 === '-';

  const data = new Float32Array(width * height * 3);
  const scan = new Uint8Array(width * 4);
  const channels = new Uint8Array(width * 4); // planar channels for RLE

  for (let y = 0; y < height; y++) {
    if (offset + 4 > bytes.length) throw new Error('Radiance HDR: truncated pixel data');
    const isNewRle =
      width >= 8 &&
      width <= 0x7fff &&
      bytes[offset] === 2 &&
      bytes[offset + 1] === 2 &&
      (((bytes[offset + 2]! << 8) | bytes[offset + 3]!) & 0xffff) === width;
    if (isNewRle) {
      offset += 4;
      for (let c = 0; c < 4; c++) {
        offset = decodeRleChannel(bytes, offset, width, channels, c * width);
      }
      for (let x = 0; x < width; x++) {
        scan[x * 4] = channels[x]!;
        scan[x * 4 + 1] = channels[width + x]!;
        scan[x * 4 + 2] = channels[width * 2 + x]!;
        scan[x * 4 + 3] = channels[width * 3 + x]!;
      }
    } else {
      // Flat RGBE or old-style RLE (1,1,1,count repeating the previous pixel).
      let x = 0;
      let last: [number, number, number, number] | null = null;
      while (x < width) {
        if (offset + 4 > bytes.length) throw new Error('Radiance HDR: truncated pixel data');
        let r = bytes[offset++]!;
        let g = bytes[offset++]!;
        let b = bytes[offset++]!;
        let e = bytes[offset++]!;
        if (r === 1 && g === 1 && b === 1 && last !== null) {
          let count = e;
          // Old RLE count encoding: scanline repeat count from high bytes (rare).
          while (count-- > 0 && x < width) {
            scan[x * 4] = last![0];
            scan[x * 4 + 1] = last![1];
            scan[x * 4 + 2] = last![2];
            scan[x * 4 + 3] = last![3];
            x++;
          }
          continue;
        }
        if (x >= width) throw new Error('Radiance HDR: scanline overflow');
        scan[x * 4] = r;
        scan[x * 4 + 1] = g;
        scan[x * 4 + 2] = b;
        scan[x * 4 + 3] = e;
        last = [r, g, b, e];
        x++;
      }
    }

    const outY = flipY ? height - 1 - y : y;
    for (let x = 0; x < width; x++) {
      const outX = flipX ? width - 1 - x : x;
      const si = x * 4;
      const r = scan[si]!;
      const g = scan[si + 1]!;
      const b = scan[si + 2]!;
      const e = scan[si + 3]!;
      const o = (outY * width + outX) * 3;
      if (e === 0) {
        data[o] = 0;
        data[o + 1] = 0;
        data[o + 2] = 0;
      } else {
        const f = 2 ** (e - 136);
        data[o] = r * f;
        data[o + 1] = g * f;
        data[o + 2] = b * f;
      }
    }
  }
  return { width, height, data };
}
