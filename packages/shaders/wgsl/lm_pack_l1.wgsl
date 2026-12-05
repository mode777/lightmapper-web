// lm_pack_l1.wgsl — WebGPU port of Godot's lightmapper "pack_coeffs" kernel
// (MODE_PACK_L1_COEFFS): packs the four SH lightmap layers of a slice
// (L0, L1n1, L1n0, L1p1) into the texture format the renderer samples.
// L0 is copied as is; each L1 coefficient becomes a ratio of L0:
//   c_i = clamp(c_i / (L0 * 8 + 1e-6) + 0.5, 0, 1)
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `pack_coeffs` (MODE_PACK_L1_COEFFS) @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — main()
// bounds-check prologue + the MODE_PACK_L1_COEFFS block, and the set-1
// bindings of its `#if defined(MODE_DILATE) || defined(MODE_DENOISE) ||
// defined(MODE_PACK_L1_COEFFS)` group.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl)
//   group 1 — kernel I/O:
//     binding 0: dest_light   — texture_storage_2d_array<rgba16float, write>
//     binding 1: source_light — texture_2d_array<f32> (sampled, texelFetch)
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)
//
// Dispatched once per slice over the whole atlas (region_ofs = 0); the
// source must be a different texture than the destination (upstream SWAPs
// its two light textures; the driver binds a second texture).
//
// GODOT-QUIRK (the "×8 + 1e-6 divisor"): each L1 coefficient is stored as a
// ratio of L0 on a 0.5-centered [0, 1] scale, p = c / (8·L0) + 0.5. The
// renderer (scene_forward_clustered.glsl) reconstructs it as
// L0 · (p − 0.5) · 2 · 4 = L0 · 4r — i.e. ratios up to ±4 are representable
// and larger ones saturate at the clamp; the 1e-6 only guards a zero L0.
// Kept as-is (it pairs with the "ratio (4) between L0 and L1" split of
// lm_primary.wgsl's USE_SH_LIGHTMAPS block).

#include "lm_common_inc.wgsl"
#include "lm_params_inc.wgsl"

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(1) var source_light: texture_2d_array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  let atlas_pos = vec2<i32>(gid.xy) + params.region_ofs;
  if (atlas_pos.x >= bake_params.atlas_size.x || atlas_pos.y >= bake_params.atlas_size.y) {
    return;
  }

  // GLSL: ivec3(atlas_pos, params.atlas_slice * 4) — uint × 4 + int.
  let slice = i32(params.atlas_slice) * 4;
  let base_coeff = textureLoad(source_light, atlas_pos, slice, 0);
  textureStore(dest_light, atlas_pos, slice, base_coeff);

  for (var i: i32 = 1; i < 4; i++) {
    var c = textureLoad(source_light, atlas_pos, slice + i, 0);
    // GLSL `c.rgb /= …; c.rgb = clamp(c.rgb + …)` — WGSL has no swizzle
    // assignment, so the two statements are one rebuilt vec4 (alpha kept).
    c = vec4<f32>(clamp(c.rgb / (base_coeff.rgb * 8.0 + vec3<f32>(1e-6)) + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), c.a);

    textureStore(dest_light, atlas_pos, slice + i, c);
  }
}
