// lm_denoise.wgsl — WebGPU port of Godot's lightmapper "denoise" kernel
// (MODE_DENOISE): the JNLM (Joint Non-local means) denoiser over the lightmap
// atlases — every atlas slice, or with SH lightmaps all four layers of a
// slice in one dispatch (patch distances are always taken from L0).
// The filter itself is in lm_denoise_inc.wgsl; this module is the slice loop
// and the store into a rgba16float destination.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `denoise` (MODE_DENOISE) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0
// (Nov 20, 2026) — main() bounds-check prologue, the `#if defined(MODE_DILATE)
// || defined(MODE_DENOISE) || defined(MODE_PACK_L1_COEFFS)` set-1 group and
// the slice loop of the MODE_DENOISE block.
// License: MIT — Godot Engine contributors (the JNLM attribution block is in
// lm_denoise_inc.wgsl). See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl; albedo_tex at binding 8)
//   group 1 — kernel I/O:
//     binding 0: dest_light      — texture_storage_2d_array<rgba16float, write>
//     binding 1: source_light    — texture_2d_array<f32> (the un-denoised
//                                  lightmaps; must differ from dest_light)
//     binding 2: source_normal   — texture_2d_array<f32> (rgba16float)
//     binding 3: unocclude_mask  — texture_2d_array<f32> (rgba32float)
//     binding 4: denoise_params  — DenoiseParams uniform (lm_denoise_inc.wgsl)
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)
//
// Dispatched per ≤ region-size² block of every atlas slice by the driver,
// which submits and awaits between regions (Godot: "We denoise in fixed size
// regions and synchronize execution to avoid GPU timeouts. We use a region
// with 1/4 the amount of pixels if we're denoising SH lightmaps, as all four
// of them are denoised in the shader in one dispatch.").
//
// No pipeline override constant: nothing this kernel runs uses the shared
// include's `cluster_aabb_offset_u32` (playbook §5.21).

#include "lm_common_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_denoise_inc.wgsl"

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(1) var source_light: texture_2d_array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  let atlas_pos = vec2<i32>(gid.xy) + params.region_ofs;
  if (atlas_pos.x >= bake_params.atlas_size.x || atlas_pos.y >= bake_params.atlas_size.y) {
    return;
  }

  let slice_count = denoise_params.slice_count;
  let slice_base = params.atlas_slice * slice_count;
  let is_directional = (slice_count == 4u);

  for (var i: u32 = 0u; i < slice_count; i++) {
    // GLSL: `uint lightmap_slice = slice_base + i;` passed to texelFetch /
    // imageStore (uint → int).
    let lightmap_slice = i32(slice_base + i);
    let input_light = textureLoad(source_light, atlas_pos, lightmap_slice, 0);

    let denoised_rgb = denoise_texel(source_light, atlas_pos, lightmap_slice, i32(slice_base), is_directional, input_light);

    textureStore(dest_light, atlas_pos, lightmap_slice, vec4<f32>(denoised_rgb, input_light.a));
  }
}
