import { describe, expect, it } from 'vitest';
import {
  lmCommonInc,
  lmDirectLightInc,
  lmDilate,
  lmIndirectLightInc,
  lmLightProbes,
  lmPackL1,
  lmParamsInc,
  lmPrimary,
  lmRaster,
  lmSecondary,
  lmTraceInc,
  lmUnocclude,
  resolveIncludes,
} from '../src/index.js';

const KERNELS = { lmRaster, lmUnocclude, lmDilate, lmPrimary, lmSecondary, lmLightProbes, lmPackL1 };
const SOURCES = [lmRaster, lmUnocclude, lmDilate, lmPrimary, lmSecondary, lmLightProbes, lmPackL1, lmTraceInc, lmParamsInc, lmDirectLightInc, lmIndirectLightInc, lmCommonInc];

describe('resolveIncludes', () => {
  it('inlines shared snippets into kernels', () => {
    expect(lmRaster).toContain('struct BakeParameters');
    expect(lmRaster).toContain('fn vertex_main_impl');
    expect(lmUnocclude).toContain('fn trace_ray(');
    expect(lmDilate).toContain('fn main(');
    expect(lmPrimary).toContain('fn trace_direct_light(');
    expect(lmPrimary).toContain('fn main(');
    expect(lmSecondary).toContain('fn trace_indirect_light(');
    expect(lmLightProbes).toContain('fn trace_indirect_light(');
    expect(lmPackL1).toContain('fn main(');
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
    // The M4 kernels list all five includes and reach common/trace/params
    // twice more (through the direct-light and indirect-light includes) —
    // one RNG, one Params binding, one `source_light`, one path loop.
    for (const source of [lmSecondary, lmLightProbes]) {
      expect(source.match(/fn hash\(/g)).toHaveLength(1);
      expect(source.match(/fn trace_indirect_light\(/g)).toHaveLength(1);
      expect(source.match(/@group\(2\) @binding\(0\) var<uniform> params: Params;/g)).toHaveLength(1);
      expect(source.match(/@group\(1\) @binding\(1\) var source_light/g)).toHaveLength(1);
      expect(source.match(/fn generate_ray_dir_from_normal\(/g)).toHaveLength(1);
    }
  });

  it('drops the #include directives from the composed source', () => {
    for (const source of Object.values(KERNELS)) {
      expect(source).not.toMatch(/^\s*#/m);
    }
  });

  it('keeps the shared snippets exportable on their own', () => {
    expect(lmTraceInc).toContain('fn trace_ray_closest_hit_distance');
    expect(lmParamsInc).toContain('@group(2) @binding(0) var<uniform> params: Params;');
    expect(lmDirectLightInc).toContain('#include "lm_params_inc.wgsl"');
    expect(lmIndirectLightInc).toContain('#include "lm_direct_light_inc.wgsl"');
  });

  it('throws on unknown includes', () => {
    expect(() => resolveIncludes('#include "nope.wgsl"')).toThrow(/unknown include/);
    expect(() => resolveIncludes('let x = 1;')).not.toThrow();
  });
});

describe('kernel provenance markers', () => {
  it('every kernel and include carries the pinned commit + license pointer', () => {
    for (const source of SOURCES) {
      expect(source, source.slice(0, 40)).toContain('67421f36e5069e62573c44beb8dd2f8f91e065b0');
      expect(source, source.slice(0, 40)).toContain('NOTICE.md');
    }
  });
});

/** The source without its comment lines — what the GPU compiler sees (comments may quote other variants). */
function code(source: string): string {
  return source
    .split('\n')
    .filter((line) => !line.trimStart().startsWith('//'))
    .join('\n');
}

/** Every `@group(g) @binding(b) var` declaration of a composed source, as `g.b` (sorted). */
function bindings(source: string): string[] {
  return [...source.matchAll(/@group\((\d+)\) @binding\((\d+)\) var/g)].map((m) => `${m[1]}.${m[2]}`).sort();
}

describe('lm_primary contract with the driver', () => {
  it('declares the kernel I/O bindings of docs/DESIGN.md §5 (0, 2, 3, 4, 5)', () => {
    // Upstream's binding 1 (source_light, "will be unused") is deliberately absent.
    expect(bindings(lmPrimary).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.2', '1.3', '1.4', '1.5']);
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

describe('lm_secondary contract with the driver (M4)', () => {
  it('declares group 1 bindings 0, 1, 2, 3, 4, 5 — nothing at 6 (area lights are post-M6)', () => {
    expect(bindings(lmSecondary).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.1', '1.2', '1.3', '1.4', '1.5']);
    expect(bindings(lmSecondary).filter((b) => b.startsWith('2.'))).toEqual(['2.0']);
  });

  it('is the ping-pong form of the accumulation: a sampled source at 4, a write-only destination at 0', () => {
    // Read-write storage textures are not portable for rgba16float
    // (core WebGPU guarantees them for r32* only).
    expect(lmSecondary).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;');
    expect(lmSecondary).toContain('@group(1) @binding(4) var accum_light: texture_2d_array<f32>;');
    expect(code(lmSecondary)).not.toContain('read_write');
    // … and the kernel reads the one and writes the other.
    expect(lmSecondary).toContain('textureLoad(accum_light, atlas_pos, slice, 0)');
    expect(lmSecondary).toContain('textureStore(dest_light, atlas_pos, slice, vec4<f32>(accum.rgb + light_accum / f32(params.ray_count), accum.a))');
  });

  it('reads the environment through the include’s function parameter (upstream binding 5)', () => {
    expect(lmSecondary).toContain('@group(1) @binding(5) var environment: texture_2d<f32>;');
    expect(lmSecondary).toContain('trace_indirect_light(position, ray_dir, &noise, texel_size_world_space, environment)');
  });

  it('carries the SH-lightmap variant as an override and seeds each ray chunk separately', () => {
    expect(lmSecondary).toContain('override USE_SH_LIGHTMAPS: u32 = 0u;');
    expect(lmSecondary).toContain('var noise = random_seed(vec3<i32>(bitcast<i32>(params.ray_from), atlas_pos));');
    expect(lmSecondary).toContain('for (var i: u32 = params.ray_from; i < params.ray_to; i++)');
    expect(lmSecondary).not.toMatch(/^\s*#/m);
  });
});

describe('lm_light_probes contract with the driver (M4)', () => {
  it('declares group 1 bindings 0 (read_write buffer), 1 (source_light, via the include) and 2 (environment)', () => {
    expect(bindings(lmLightProbes).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.1', '1.2']);
    expect(lmLightProbes).toContain('@group(1) @binding(0) var<storage, read_write> light_probes: array<vec4<f32>>;');
    expect(lmLightProbes).toContain('@group(1) @binding(2) var environment: texture_2d<f32>;');
  });

  it('runs one invocation per probe at 64×1 and accumulates across dispatches', () => {
    expect(lmLightProbes).toContain('@compute @workgroup_size(64, 1, 1)');
    expect(lmLightProbes).toContain('if (probe_index >= params.probe_count)');
    expect(lmLightProbes).toContain('if (params.ray_from > 0u)');
    expect(lmLightProbes).toContain('if (params.ray_to == params.ray_count)');
    expect(lmLightProbes).toContain('probe_sh_accum[j] *= 4.0 / f32(params.ray_count)');
    expect(lmLightProbes).not.toMatch(/^\s*#/m);
  });
});

describe('lm_indirect_light_inc (shared by the M4 kernels)', () => {
  it('declares source_light at upstream’s binding 1 and the USE_LIGHT_TEXTURE_FOR_BOUNCES variant as an override', () => {
    expect(lmIndirectLightInc).toContain('@group(1) @binding(1) var source_light: texture_2d_array<f32>;');
    expect(lmIndirectLightInc).toContain('override USE_LIGHT_TEXTURE_FOR_BOUNCES: u32 = 0u;');
    expect(code(lmIndirectLightInc).match(/if \(USE_LIGHT_TEXTURE_FOR_BOUNCES != 0u\)/g)).toHaveLength(2); // RAY_FRONT + RAY_BACK
  });

  it('takes the environment as a function parameter — it sits at different bindings in the two kernels', () => {
    expect(lmIndirectLightInc).toContain('fn trace_environment_color(environment: texture_2d<f32>, ray_dir: vec3<f32>)');
    expect(lmIndirectLightInc).not.toMatch(/@group\(1\) @binding\(2\)/);
    expect(lmIndirectLightInc).not.toMatch(/@group\(1\) @binding\(5\)/);
  });
});

describe('lm_pack_l1 contract with the driver', () => {
  it('declares group 1 bindings 0 (dest, write) and 1 (source)', () => {
    expect(bindings(lmPackL1).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.1']);
    expect(lmPackL1).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;');
    expect(lmPackL1).toContain('@group(1) @binding(1) var source_light: texture_2d_array<f32>;');
  });

  it('keeps the ×8 + 1e-6 divisor and the 0.5-centered clamp', () => {
    expect(lmPackL1).toContain('(base_coeff.rgb * 8.0 + vec3<f32>(1e-6)) + vec3<f32>(0.5)');
    expect(lmPackL1).toContain('let slice = i32(params.atlas_slice) * 4;');
  });
});
