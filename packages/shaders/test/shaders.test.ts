import { describe, expect, it } from 'vitest';
import {
  lmBlendSeamsLines,
  lmBlendSeamsTriangles,
  lmCommonInc,
  lmDirectLightInc,
  lmDenoise,
  lmDenoiseInc,
  lmDenoiseShadowmask,
  lmDilate,
  lmDilateInc,
  lmDilateShadowmask,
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

const KERNELS = {
  lmRaster, lmUnocclude, lmDilate, lmDilateShadowmask, lmPrimary, lmSecondary, lmLightProbes, lmPackL1,
  lmDenoise, lmDenoiseShadowmask, lmBlendSeamsLines, lmBlendSeamsTriangles,
};
const SOURCES = [
  ...Object.values(KERNELS), lmTraceInc, lmParamsInc, lmDirectLightInc, lmIndirectLightInc, lmDilateInc, lmDenoiseInc, lmCommonInc,
];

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
    // M5: the finishing kernels compose their shared bodies.
    expect(lmDenoise).toContain('fn denoise_texel(');
    expect(lmDenoiseShadowmask).toContain('fn denoise_texel(');
    expect(lmDilate).toContain('fn dilate_texel(');
    expect(lmDilateShadowmask).toContain('fn dilate_texel(');
    expect(lmBlendSeamsLines).toContain('fn vs_main(');
    expect(lmBlendSeamsTriangles).toContain('fn vs_main(');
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
    expect(lmDilateInc).toContain('#include "lm_common_inc.wgsl"');
    expect(lmDenoiseInc).toContain('#include "lm_params_inc.wgsl"');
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

describe('lm_denoise contract with the driver (M5)', () => {
  it('declares group 1 bindings 0 (dest), 1 (source), 2 (normal), 3 (unocclude), 4 (DenoiseParams) and names no override', () => {
    for (const kernel of [lmDenoise, lmDenoiseShadowmask]) {
      expect(bindings(kernel).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.1', '1.2', '1.3', '1.4']);
      expect(bindings(kernel).filter((b) => b.startsWith('2.'))).toEqual(['2.0']);
      expect(kernel).toContain('@group(1) @binding(1) var source_light: texture_2d_array<f32>;');
      expect(kernel).toContain('@group(1) @binding(2) var source_normal: texture_2d_array<f32>;');
      expect(kernel).toContain('@group(1) @binding(3) var unocclude_mask: texture_2d_array<f32>;');
      expect(kernel).toContain('@group(1) @binding(4) var<uniform> denoise_params: DenoiseParams;');
      // Nothing this kernel reaches uses the shared include's cluster
      // override (its only reader is `load_cluster_aabb`, which the kernel
      // never calls), so it is not in the module's interface and the driver
      // must name no constant (playbook §5.21; the recording fake device in
      // packages/core/test/m5-driver.test.ts applies the real rule).
      expect(code(kernel).match(/load_cluster_aabb/g)).toHaveLength(1);
      expect(kernel).not.toMatch(/^\s*#/m);
    }
  });

  it('the lightmap module stores rgba16float, the shadowmask module rgba8unorm — and nothing else differs', () => {
    expect(lmDenoise).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;');
    expect(lmDenoiseShadowmask).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba8unorm, write>;');
    const strip = (source: string) => code(source).replace(/rgba(16float|8unorm)/g, 'FORMAT');
    expect(strip(lmDenoiseShadowmask)).toBe(strip(lmDenoise));
  });

  it('denoises slice_count layers per dispatch and keeps the texel alpha', () => {
    expect(lmDenoise).toContain('let slice_count = denoise_params.slice_count;');
    expect(lmDenoise).toContain('let slice_base = params.atlas_slice * slice_count;');
    expect(lmDenoise).toContain('let is_directional = (slice_count == 4u);');
    expect(lmDenoise).toContain('for (var i: u32 = 0u; i < slice_count; i++)');
    expect(lmDenoise).toContain('textureStore(dest_light, atlas_pos, lightmap_slice, vec4<f32>(denoised_rgb, input_light.a));');
    expect(code(lmDenoise)).not.toContain('read_write');
  });

  it('carries the JNLM constants, the ×4 L0 patch distance and the MIT attribution block verbatim', () => {
    expect(lmDenoiseInc).toContain('const HALF_PATCH_WINDOW: i32 = 3;');
    expect(lmDenoiseInc).toContain('const EPSILON: f32 = 1e-6;');
    expect(code(lmDenoiseInc)).toContain('patch_square_dist += dot(offset_delta_rgb, offset_delta_rgb) - TWO_SIGMA_LIGHT_SQUARE;');
    expect(code(lmDenoiseInc)).toContain('patch_square_dist = max(0.0, patch_square_dist / (3.0 * f32(PATCH_WINDOW_DIMENSION_SQUARE)));');
    expect(code(lmDenoiseInc)).toContain('offset_delta_rgb *= 4.0;');
    // The patch distances always come from L0 of the slice, the averaged
    // color from the layer being denoised.
    expect(code(lmDenoiseInc)).toContain('textureLoad(source_light, offset_input_pos, slice_base, 0).rgb');
    expect(code(lmDenoiseInc)).toContain('textureLoad(source_light, offset_search_pos, slice_base, 0).rgb');
    expect(code(lmDenoiseInc)).toContain('textureLoad(source_light, search_pos, lightmap_slice, 0).rgb');
    expect(code(lmDenoiseInc)).toContain('weight *= 1.0 - search_occlusion;');
    expect(code(lmDenoiseInc)).toContain('return select(input_rgb, denoised_rgb / sum_weights, sum_weights > EPSILON);');
    // ADR-0010: the attribution block of YoctoImageDenoiser travels with the code.
    expect(lmDenoiseInc).toContain('Copyright (c) 2020 ManuelPrandini');
    expect(lmDenoiseInc).toContain('Permission is hereby granted, free of charge, to any person obtaining a copy');
    expect(lmDenoiseInc).toContain('THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND');
    expect(lmDenoiseInc).toContain('https://github.com/ManuelPrandini/YoctoImageDenoiser/blob/06e19489dd64e47792acffde536393802ba48607');
  });

  it('binds DenoiseParams with the std140 field order of docs/DESIGN.md §4.7', () => {
    expect(lmDenoiseInc).toContain(
      'spatial_bandwidth: f32, light_bandwidth: f32, albedo_bandwidth: f32, normal_bandwidth: f32, half_search_window: i32, filter_strength: f32, slice_count: u32, pad_: u32,'
        .replaceAll(', ', ',\n  '),
    );
  });
});

describe('lm_dilate contract with the driver (M5)', () => {
  it('declares group 1 bindings 0 (dest, write) and 1 (source) and names no override', () => {
    for (const kernel of [lmDilate, lmDilateShadowmask]) {
      expect(bindings(kernel).filter((b) => b.startsWith('1.'))).toEqual(['1.0', '1.1']);
      expect(bindings(kernel).filter((b) => b.startsWith('2.'))).toEqual(['2.0']);
      expect(code(kernel).match(/load_cluster_aabb/g)).toHaveLength(1); // never traces: no override in its interface (§5.21)
      expect(kernel).not.toMatch(/^\s*#/m);
    }
    expect(lmDilate).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;');
    expect(lmDilateShadowmask).toContain('@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba8unorm, write>;');
    expect(code(lmDilateShadowmask).replace('rgba8unorm', 'rgba16float')).toBe(code(lmDilate));
  });

  it('keeps the search of the reference kernel: first lit neighbor in the 8-direction order, lit centers included (§9.11)', () => {
    // M0 pinned this source; the body moved into the include unchanged.
    for (const line of [
      'for (var radius = 1; radius <= max_radius; radius++)',
      'let sample_pos = atlas_pos + directions[i] * radius;',
      'if (neighbor_color.a > 0.5) {',
      'texel_color = neighbor_color;',
      'done = true;',
      'if (texel_color.a > 0.5) {',
    ]) {
      expect(lmDilateInc).toContain(line);
    }
    expect(code(lmDilateInc).match(/var<private> directions = array<vec2<i32>, 8>\(\s*vec2<i32>\(-1, 0\),\s*vec2<i32>\(0, 1\),\s*vec2<i32>\(1, 0\),\s*vec2<i32>\(0, -1\),\s*vec2<i32>\(-1, -1\),\s*vec2<i32>\(-1, 1\),\s*vec2<i32>\(1, -1\),\s*vec2<i32>\(1, 1\),\s*\);/g)).toHaveLength(1);
    expect(lmDilateInc).toContain('let max_radius = i32(4.0 * bake_params.supersampling_factor);');
    expect(lmDilate).toContain('textureStore(dest_light, atlas_pos, slice, dilate_texel(source_light, atlas_pos, slice));');
  });
});

describe('lm_blendseams contract with the driver (M5)', () => {
  const paramsStruct = `struct RasterSeamsParams {
  base_index: u32,
  slice: u32,
  uv_offset: vec2<f32>,
  debug_: u32, // GLSL: bool debug
  blend: f32,
  pad_: vec2<u32>, // GLSL: uint pad[2]
}`;

  it('both passes take the 32-byte RasterSeamsParams at group 2 and src_color_tex at group 1 binding 0', () => {
    for (const kernel of [lmBlendSeamsLines, lmBlendSeamsTriangles]) {
      expect(bindings(kernel).filter((b) => b.startsWith('1.'))).toEqual(['1.0']);
      expect(bindings(kernel).filter((b) => b.startsWith('2.'))).toEqual(['2.0']);
      expect(kernel).toContain('@group(1) @binding(0) var src_color_tex: texture_2d_array<f32>;');
      expect(kernel).toContain(paramsStruct);
      expect(kernel).not.toMatch(/^\s*#/m);
    }
  });

  it('pairs the seam vertices b→a and a→b: position from the destination edge + uv_offset, uv from the source edge', () => {
    const lines = code(lmBlendSeamsLines);
    expect(lines).toContain('let seam_idx = params.base_index + vertex_index / 4u;');
    expect(lines).toContain('let seam_subidx = vertex_index % 4u;');
    for (const [sub, src, dst] of [
      [0, 'b.x', 'a.x'],
      [1, 'b.y', 'a.y'],
      [2, 'a.x', 'b.x'],
      [3, 'a.y', 'b.y'],
    ] as const) {
      expect(lines).toContain(`src_idx = seams[seam_idx].${src};`);
      expect(lines).toContain(`dst_idx = seams[seam_idx].${dst};`);
    }
    expect(lines.indexOf('src_idx = seams[seam_idx].b.x;')).toBeLessThan(lines.indexOf('src_idx = seams[seam_idx].a.x;'));
    expect(lines).toContain('let dst_uv = vertices[dst_idx].uv + params.uv_offset;');
    expect(lines).toContain('out.uv_interp = vec3<f32>(src_uv, f32(params.slice));');
    expect(lines).toContain('let clip = dst_uv * 2.0 - vec2<f32>(1.0);');
    // PORT: the Y flip of every raster kernel (playbook §5.14), z = 0.0001.
    expect(lines).toContain('out.position = vec4<f32>(clip.x, -clip.y, 0.0001, 1.0);');
  });

  it('the triangle pass rasterizes the G-buffer vertices again, with the push constant’s uv_offset', () => {
    const triangles = code(lmBlendSeamsTriangles);
    expect(triangles).toContain('let triangle_idx = params.base_index + vertex_index / 3u;');
    expect(triangles).toContain('let triangle_subidx = vertex_index % 3u;');
    expect(triangles).toContain('uv = vertices[triangles[triangle_idx].indices.x].uv;');
    expect(triangles).toContain('uv = vertices[triangles[triangle_idx].indices.z].uv;');
    expect(triangles).toContain('let clip = (uv + params.uv_offset) * 2.0 - vec2<f32>(1.0);');
    expect(triangles).toContain('out.position = vec4<f32>(clip.x, -clip.y, 0.0001, 1.0);');
  });

  it('outputs the filtered source color with alpha = blend — or the debug swatch', () => {
    for (const [kernel, swatch] of [
      [lmBlendSeamsLines, 'vec4<f32>(1.0, 1.0, 0.0, 1.0)'],
      [lmBlendSeamsTriangles, 'vec4<f32>(1.0, 0.0, 1.0, 1.0)'],
    ] as const) {
      expect(kernel).toContain(`return FsOut(${swatch});`);
      expect(kernel).toContain('if (params.debug_ != 0u) {');
      expect(kernel).toContain(
        'let src_color = textureSampleLevel(src_color_tex, linear_sampler, in.uv_interp.xy, i32(params.slice), 0.0);',
      );
      expect(kernel).toContain('return FsOut(vec4<f32>(src_color.rgb, params.blend)); //mix');
    }
  });
});
