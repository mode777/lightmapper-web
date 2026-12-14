/**
 * Private GPUDevice acquisition for the bake driver (browser only).
 *
 * Provenance (semantics): LightmapperRD::bake creates a *local rendering
 * device* off the RenderingServer (or a platform RenderingContextDriver)
 * @ 67421f36e5069e62573c44beb8dd2f8f91e065b0.
 * License: MIT (Godot Engine contributors; see NOTICE.md)
 *
 * PORT: the browser equivalent is a fresh GPUDevice from an adapter request
 * (`powerPreference` selects the GPU). No canvas is required — all bake
 * targets are offscreen (ARCHITECTURE §5).
 */

import { assertSpecConstants } from './gpu-constants.js';

export interface DeviceRequestOptions {
  /** Bring your own device (skips adapter/device creation). */
  device?: GPUDevice;
  powerPreference?: 'high-performance' | 'low-power';
  /**
   * Ask for a `maxStorageBufferBindingSize` of this many bytes when the
   * device is created — for scenes whose geometry buffer exceeds WebGPU's
   * core default of 128 MiB (roughly 800k triangles). Clamped to what the
   * adapter supports; a request within the default asks for nothing.
   * Ignored with `device`. (Exported for unit tests: `requiredLimitsFor`.)
   */
  maxStorageBufferBindingSize?: number;
}

export type DeviceRequestResult =
  | { ok: true; device: GPUDevice; owned: boolean }
  | { ok: false; error: 'noWebGPU' | 'noAdapter' | 'deviceRequestFailed' };

/** WebGPU's core default `maxStorageBufferBindingSize` (bytes). */
export const CORE_MAX_STORAGE_BUFFER_BINDING_SIZE = 128 * 1024 * 1024;
/** WebGPU's core default `maxBufferSize` (bytes). */
export const CORE_MAX_BUFFER_SIZE = 256 * 1024 * 1024;

/**
 * The `requiredLimits` of a device request that should allow storage
 * bindings of `requested` bytes. Nothing when the request is within the
 * core default; otherwise the raised binding size (clamped to the
 * adapter's maximum) with `maxBufferSize` raised in step — the pair must
 * stay ordered (`maxStorageBufferBindingSize ≤ maxBufferSize`) or the
 * request is invalid.
 */
export function requiredLimitsFor(
  adapterLimits: { maxStorageBufferBindingSize: number; maxBufferSize: number },
  requested: number | undefined,
): Record<string, number> {
  if (requested === undefined) {
    return {};
  }
  if (!Number.isSafeInteger(requested) || requested <= 0) {
    throw new RangeError(`maxStorageBufferBindingSize: ${requested} is not a positive integer number of bytes`);
  }
  if (requested <= CORE_MAX_STORAGE_BUFFER_BINDING_SIZE) {
    return {};
  }
  const binding = Math.min(requested, adapterLimits.maxStorageBufferBindingSize);
  const size = Math.min(adapterLimits.maxBufferSize, Math.max(binding, CORE_MAX_BUFFER_SIZE));
  return size >= binding ? { maxStorageBufferBindingSize: binding, maxBufferSize: size } : {};
}

/** Request the private device used by all bake stages. */
export async function requestBakeDevice(options: DeviceRequestOptions = {}): Promise<DeviceRequestResult> {
  // The driver uses spec-constant usage flags instead of the runtime
  // globals (node-testable); make sure this platform agrees with them.
  assertSpecConstants();
  if (options.device !== undefined) {
    return { ok: true, device: options.device, owned: false };
  }
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    return { ok: false, error: 'noWebGPU' };
  }
  let adapter: GPUAdapter | null = null;
  try {
    adapter = await navigator.gpu.requestAdapter({
      powerPreference: options.powerPreference ?? 'high-performance',
    });
  } catch {
    adapter = null;
  }
  if (adapter === null) {
    return { ok: false, error: 'noAdapter' };
  }
  try {
    const device = await adapter.requestDevice({
      requiredLimits: requiredLimitsFor(adapter.limits, options.maxStorageBufferBindingSize),
    });
    return { ok: true, device, owned: true };
  } catch {
    return { ok: false, error: 'deviceRequestFailed' };
  }
}

/**
 * Watch `device.lost`; resolves with the loss reason when the device dies.
 * The driver races this against stage execution (ARCHITECTURE §6).
 */
export function raceDeviceLost(device: GPUDevice): Promise<GPUDeviceLostInfo> {
  return new Promise<GPUDeviceLostInfo>((resolve) => {
    void device.lost.then((info) => resolve(info));
  });
}
