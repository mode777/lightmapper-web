import { describe, expect, it } from 'vitest';
import {
  lmDirectLightInc,
  lmDilate,
  lmParamsInc,
  lmPrimary,
  lmRaster,
  lmTraceInc,
  lmUnocclude,
  resolveIncludes,
} from '../src/index.js';

const KERNELS = { lmRaster, lmUnocclude, lmDilate, lmPrimary };

describe('resolveIncludes', () => {
  it('inlines shared snippets into kernels', () => {
    expect(lmRaster).toContain('struct BakeParameters');
    expect(lmRaster).toContain('fn vertex_main_impl');
    expect(lmUnocclude).toContain('fn trace_ray(');
    expect(lmDilate).toContain('fn main(');
    expect(lmPrimary).toContain('fn trace_direct_light(');
    expect(lmPrimary).toContain('fn main(');
  });

  it('inlines each file at most once (Godot preprocessor include-once)', () => {
    // lm_unocclude includes lm_common_inc directly *and* via lm_trace_inc.
    expect(lmUnocclude.match(/struct BakeParameters \{/g)).toHaveLength(1);
    // lm_primary lists all four includes itself AND reaches the first three
    // again through lm_direct_light_inc — one Params binding, one traversal core.
    expect(lmPrimary.match(/^struct Params \{/gm)).toHaveLength(1);
    expect(lmPrimary.match(/@group\(2\) @binding\(0\) var<uniform> params: Params;/g)).toHaveLength(1);
    expect(lmPrimary.match(/fn trace_ray\(/g)).toHaveLength(1);
    expect(lmPrimary.match(/fn hash\(/g)).toHaveLength(1);
    expect(lmPrimary.match(/struct BakeParameters \{/g)).toHaveLength(1);
  });

  it('drops the #include directives from the composed source', () => {
    for (const source of Object.values(KERNELS)) {
      expect(source).not.toMatch(/^\s*#include/m);
    }
  });

  it('keeps the shared snippets exportable on their own', () => {
    expect(lmTraceInc).toContain('fn trace_ray_closest_hit_distance');
    expect(lmParamsInc).toContain('@group(2) @binding(0) var<uniform> params: Params;');
    expect(lmDirectLightInc).toContain('#include "lm_params_inc.wgsl"');
  });

  it('throws on unknown includes', () => {
    expect(() => resolveIncludes('#include "nope.wgsl"')).toThrow(/unknown include/);
    expect(() => resolveIncludes('let x = 1;')).not.toThrow();
  });
});

describe('kernel provenance markers', () => {
  it('every kernel and include carries the pinned commit + license pointer', () => {
    for (const source of [lmRaster, lmUnocclude, lmDilate, lmPrimary, lmTraceInc, lmParamsInc, lmDirectLightInc]) {
      expect(source).toContain('67421f36e5069e62573c44beb8dd2f8f91e065b0');
      expect(source).toContain('NOTICE.md');
    }
  });
});

describe('lm_primary contract with the driver', () => {
  it('declares the kernel I/O bindings of docs/DESIGN.md §5 (0, 2, 3, 4, 5)', () => {
    // Upstream's binding 1 (source_light, "will be unused") is deliberately absent.
    for (const binding of [0, 2, 3, 4, 5]) {
      expect(lmPrimary).toContain(`@group(1) @binding(${binding}) var`);
    }
    expect(lmPrimary).not.toContain('@group(1) @binding(1)');
    expect(lmPrimary).not.toContain('@group(1) @binding(6)');
  });

  it('exposes the USE_SH_LIGHTMAPS / USE_SHADOWMASK variants as numeric overrides defaulting to off (ADR-0015)', () => {
    expect(lmPrimary).toContain('override USE_SH_LIGHTMAPS: u32 = 0u;');
    expect(lmPrimary).toContain('override USE_SHADOWMASK: u32 = 0u;');
    // No preprocessor leftovers in the composed kernel.
    expect(lmPrimary).not.toMatch(/^\s*#/m);
  });
});
