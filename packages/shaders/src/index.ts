/**
 * @lightmapper/shaders — the WGSL kernel sources of the WebGPU port of
 * Godot's lightmapper, exported as ready-to-compile source strings.
 *
 * The canonical sources are the `.wgsl` files in `../wgsl/` (validated by
 * `tools/wgsl-check` with naga in CI). PORT: WGSL has no preprocessor, so
 * Godot's `#include "lm_common_inc.glsl"` is reproduced with a tiny
 * same-directory `#include "name.wgsl"` resolution here — byte-for-byte the
 * same rule `tools/wgsl-check/src/main.rs` applies (keep them in lock-step).
 */

/// <reference path="./raw.d.ts" />

import lmCommonIncSource from '../wgsl/lm_common_inc.wgsl?raw';
import lmTraceIncSource from '../wgsl/lm_trace_inc.wgsl?raw';
import lmParamsIncSource from '../wgsl/lm_params_inc.wgsl?raw';
import lmDirectLightIncSource from '../wgsl/lm_direct_light_inc.wgsl?raw';
import lmIndirectLightIncSource from '../wgsl/lm_indirect_light_inc.wgsl?raw';
import lmDilateSource from '../wgsl/lm_dilate.wgsl?raw';
import lmPrimarySource from '../wgsl/lm_primary.wgsl?raw';
import lmRasterSource from '../wgsl/lm_raster.wgsl?raw';
import lmUnoccludeSource from '../wgsl/lm_unocclude.wgsl?raw';
import lmSecondarySource from '../wgsl/lm_secondary.wgsl?raw';
import lmLightProbesSource from '../wgsl/lm_light_probes.wgsl?raw';
import lmPackL1Source from '../wgsl/lm_pack_l1.wgsl?raw';

/** Include-name → source for every shared snippet. */
const INCLUDES: Record<string, string> = {
  'lm_common_inc.wgsl': lmCommonIncSource,
  'lm_trace_inc.wgsl': lmTraceIncSource,
  'lm_params_inc.wgsl': lmParamsIncSource,
  'lm_direct_light_inc.wgsl': lmDirectLightIncSource,
  'lm_indirect_light_inc.wgsl': lmIndirectLightIncSource,
};

/** Matches `#include "name.wgsl"` lines (same rule as tools/wgsl-check). */
const INCLUDE_RE = /^\s*#include\s+"([^"]+)"\s*$/;

/**
 * Inline `#include "name.wgsl"` directives (same-directory includes only).
 * Each file is inlined at most once per composition — the same include-once
 * semantics as Godot's shader preprocessor and tools/wgsl-check.
 * Kernels must be resolved before `createShaderModule`.
 */
export function resolveIncludes(source: string): string {
  const included = new Set<string>();
  const resolve = (src: string): string => {
    const out: string[] = [];
    for (const line of src.split('\n')) {
      const match = INCLUDE_RE.exec(line);
      if (match === null) {
        out.push(line);
        continue;
      }
      const name = match[1]!;
      if (included.has(name)) {
        continue; // already inlined (include-once)
      }
      const include = INCLUDES[name];
      if (include === undefined) {
        throw new Error(`resolveIncludes: unknown include ${name}`);
      }
      included.add(name);
      out.push(resolve(include));
    }
    return out.join('\n');
  };
  return resolve(source);
}

/** Shared declarations (port of `lm_common_inc.glsl`). Not a kernel. */
export const lmCommonInc = lmCommonIncSource;

/** Shared ray-traversal core (`ray_hits_triangle`, `ray_box_test`, `trace_ray`, its hit queries). Not a kernel. */
export const lmTraceInc = lmTraceIncSource;

/** Shared compute `Params` push constant (group 2, ADR-0003). Not a kernel. */
export const lmParamsInc = lmParamsIncSource;

/** Shared direct-light tracing (`trace_direct_light`, RNG, direction generators, sample disks). Not a kernel. */
export const lmDirectLightInc = lmDirectLightIncSource;

/** Shared indirect-light path loop (`trace_indirect_light`, `trace_environment_color`; declares `source_light`). Not a kernel. */
export const lmIndirectLightInc = lmIndirectLightIncSource;

/** G-buffer raster kernel (split pass A/B + edge expansion), render pipelines. */
export const lmRaster = resolveIncludes(lmRasterSource);

/** Un-occlude kernel (MODE_UNOCCLUDE), compute 8×8. */
export const lmUnocclude = resolveIncludes(lmUnoccludeSource);

/** Direct-light kernel (MODE_DIRECT_LIGHT), compute 8×8. */
export const lmPrimary = resolveIncludes(lmPrimarySource);

/** Indirect-light (bounce) kernel (MODE_BOUNCE_LIGHT), compute 8×8 — ray-chunked, ping-pong accumulation. */
export const lmSecondary = resolveIncludes(lmSecondarySource);

/** Light-probe kernel (MODE_LIGHT_PROBES), compute 64×1. */
export const lmLightProbes = resolveIncludes(lmLightProbesSource);

/** SH L0/L1 packing kernel (MODE_PACK_L1_COEFFS), compute 8×8. */
export const lmPackL1 = resolveIncludes(lmPackL1Source);

/** Dilate kernel (MODE_DILATE), compute 8×8 — the reference port. */
export const lmDilate = resolveIncludes(lmDilateSource);
