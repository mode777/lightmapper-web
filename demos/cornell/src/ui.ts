/**
 * Small DOM helpers shared by the demo's stage cards (M2–M6) — not a port.
 */

import { drawRgba8ToCanvas, type Rgba8Image } from '@lightmapper/core';

export function setText(id: string, html: string): void {
  const el = document.getElementById(id);
  if (el) el.innerHTML = html;
}

export function fmtBytes(n: number): string {
  if (n % (1024 * 1024) === 0) return `${n / (1024 * 1024)} MiB`;
  if (n % 1024 === 0) return `${n / 1024} KiB`;
  return `${n} B`;
}

/** A small labelled canvas of an rgba8 image (stage diagnostics). */
export function addSliceView(
  container: HTMLElement,
  title: string,
  image: Rgba8Image,
): void {
  const block = document.createElement('div');
  block.className = 'slice-view';
  const label = document.createElement('p');
  label.textContent = title;
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 320;
  const ctx = canvas.getContext('2d');
  if (ctx) drawRgba8ToCanvas(ctx, image);
  block.append(label, canvas);
  container.append(block);
}

/** A row of small download buttons. */
export function addDownloadRow(container: HTMLElement, actions: Array<{ label: string; save: () => Promise<void> }>): void {
  const row = document.createElement('div');
  row.className = 'download-row';
  for (const { label, save } of actions) {
    const button = document.createElement('button');
    button.className = 'stage-button secondary small';
    button.textContent = label;
    button.addEventListener('click', () => {
      button.setAttribute('disabled', 'true');
      void save()
        .catch((error: unknown) => {
          console.error('download failed', error);
        })
        .finally(() => button.removeAttribute('disabled'));
    });
    row.append(button);
  }
  container.append(row);
}

/** Offer a blob to the browser as a download. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

/** An rgba8 image as a PNG blob, through a 2D canvas (browser only). */
export function rgba8ToPngBlob(image: Rgba8Image): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext('2d');
  if (context === null) throw new Error('rgba8ToPngBlob: 2D canvas context unavailable');
  context.putImageData(new ImageData(new Uint8ClampedArray(image.data), image.width, image.height), 0, 0);
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => (blob === null ? reject(new Error('PNG encoding failed')) : resolve(blob)), 'image/png');
  });
}
