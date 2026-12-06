/**
 * Light-probe overlay for the M4 demo: the fixture's probes drawn as a
 * top-down map, one lattice level at a time, each probe colored by what a
 * white diffuse surface facing the selected direction would reflect there
 * — its SH irradiance / π (core/scene/probe-sh.ts, Godot's own evaluation).
 *
 * Not a port: presentation-only. "Debug spheres" are not attempted; the
 * roadmap accepts a colored grid of probes.
 */

import { probeIrradianceOverPi, toneMapRgb, type BakedLightProbes } from '@lightmapper/core';
import { FIXTURE_PLAN } from './fixture.js';

/** The probes of one lattice level (the generated ones share exact y values). */
export interface ProbeLayer {
  y: number;
  /** Probe indices, in probe order. */
  probes: number[];
}

/** Group probes by their y coordinate, bottom level first. */
export function groupProbesByY(positions: ArrayLike<number>): ProbeLayer[] {
  const byY = new Map<number, number[]>();
  const count = positions.length / 3;
  for (let probe = 0; probe < count; probe++) {
    const y = positions[probe * 3 + 1]!;
    const list = byY.get(y);
    if (list === undefined) byY.set(y, [probe]);
    else list.push(probe);
  }
  return [...byY.entries()].sort((a, b) => a[0] - b[0]).map(([y, probes]) => ({ y, probes }));
}

/** Directions a probe can be inspected from: the six axis normals. */
export const PROBE_DIRECTIONS = {
  up: [0, 1, 0],
  down: [0, -1, 0],
  px: [1, 0, 0],
  nx: [-1, 0, 0],
  pz: [0, 0, 1],
  nz: [0, 0, -1],
} as const;

export type ProbeDirectionKey = keyof typeof PROBE_DIRECTIONS;

/** Outgoing radiance (E / π) of a white diffuse surface facing `dir` at a probe. */
export function probeRadiance(probes: BakedLightProbes, probe: number, dir: readonly [number, number, number]): [number, number, number] {
  return probeIrradianceOverPi(probes.sh9, probe, dir[0], dir[1], dir[2]);
}

/** Display color of a probe: its radiance toward `dir`, tone-mapped (core/preview.ts). */
export function probeColor(probes: BakedLightProbes, probe: number, dir: readonly [number, number, number], exposure: number): [number, number, number] {
  return toneMapRgb(probeRadiance(probes, probe, dir), exposure);
}

/** World (x, z) → canvas (x, y) of the overlay, with the room centered and a margin. */
export function planTransform(width: number, height: number): (x: number, z: number) => [number, number] {
  const margin = 0.35;
  const scale = Math.min(width / (2 * (FIXTURE_PLAN.room.hx + margin)), height / (2 * (FIXTURE_PLAN.room.hz + margin)));
  return (x, z) => [width / 2 + x * scale, height / 2 + z * scale];
}

/** World-units-per-pixel of the overlay (for marker sizes). */
export function planScale(width: number, height: number): number {
  const margin = 0.35;
  return Math.min(width / (2 * (FIXTURE_PLAN.room.hx + margin)), height / (2 * (FIXTURE_PLAN.room.hz + margin)));
}

/**
 * Draw one probe level: the room's outline and the boxes' footprints for
 * orientation, then every probe of the level as a filled circle.
 */
export function drawProbeLayer(
  canvas: HTMLCanvasElement,
  probes: BakedLightProbes,
  layer: ProbeLayer,
  dir: readonly [number, number, number],
  exposure: number,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const { width, height } = canvas;
  const at = planTransform(width, height);
  const scale = planScale(width, height);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#0b0e12';
  ctx.fillRect(0, 0, width, height);

  // Room outline (the front wall at +z is at the bottom of the map).
  const { hx, hz } = FIXTURE_PLAN.room;
  ctx.strokeStyle = '#3b4654';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(at(-hx, -hz)[0], at(-hx, -hz)[1], 2 * hx * scale, 2 * hz * scale);
  // Box footprints, dashed: probes on top of a box are drawn over them.
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = '#5a6878';
  for (const box of FIXTURE_PLAN.boxes) {
    const [x, y] = at(box.cx - box.hx, box.cz - box.hz);
    ctx.strokeRect(x, y, 2 * box.hx * scale, 2 * box.hz * scale);
  }
  ctx.setLineDash([]);

  // Probes: E / π toward the chosen direction, tone-mapped; unlit ones get
  // an outline so "no light" reads as a probe, not as a hole.
  const radius = Math.max(5, scale * 0.24);
  for (const probe of layer.probes) {
    const [x, y] = at(probes.positions[probe * 3]!, probes.positions[probe * 3 + 2]!);
    const [r, g, b] = probeColor(probes, probe, dir, exposure);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    ctx.fill();
    ctx.strokeStyle = r + g + b < 60 ? '#46536a' : 'rgba(0, 0, 0, 0.35)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

/** The probe of `layer` under a canvas pixel, or −1 (for the hover readout). */
export function probeAt(canvas: HTMLCanvasElement, probes: BakedLightProbes, layer: ProbeLayer, px: number, py: number): number {
  const rect = canvas.getBoundingClientRect();
  const x = ((px - rect.left) * canvas.width) / rect.width;
  const y = ((py - rect.top) * canvas.height) / rect.height;
  const at = planTransform(canvas.width, canvas.height);
  const reach = Math.max(8, planScale(canvas.width, canvas.height) * 0.3);
  let best = -1;
  let bestD = reach * reach;
  for (const probe of layer.probes) {
    const [cx, cy] = at(probes.positions[probe * 3]!, probes.positions[probe * 3 + 2]!);
    const d = (cx - x) * (cx - x) + (cy - y) * (cy - y);
    if (d <= bestD) {
      bestD = d;
      best = probe;
    }
  }
  return best;
}
