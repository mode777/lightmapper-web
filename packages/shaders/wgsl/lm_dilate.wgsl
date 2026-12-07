// lm_dilate.wgsl — WebGPU port of Godot's lightmapper "dilate" kernel.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version `dilate`
// (MODE_DILATE) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026).
// Ported faithfully, including behavioral quirks (see GODOT-QUIRK notes).
//
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Purpose: fill padding texels of each lightmap atlas slice by copying the
// nearest lit texel (alpha > 0.5) within `4 * supersampling_factor` texels.
// The search itself (and its quirk) is in lm_dilate_inc.wgsl; the shadowmask
// run of the same kernel is lm_dilate_shadowmask.wgsl (a rgba8unorm store).
//
// Binding map (see docs/DESIGN.md §5 for the canonical map):
//   group 0 — shared "base" set (lm_common_inc.wgsl):
//     binding 0: BakeParameters uniform buffer
//   group 1 — kernel I/O:
//     binding 0: dest_light   — texture_storage_2d_array<rgba16float, write>
//     binding 1: source_light — texture_2d_array<f32> (sampled, texelFetch-style)
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003):
//     binding 0: Params uniform buffer (dynamic offset)
//
// Dispatched over the whole atlas (region_ofs = 0), one dispatch per atlas
// layer — every slice, or with SH lightmaps all four layers of each.

#include "lm_common_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_dilate_inc.wgsl"

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(1) var source_light: texture_2d_array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  let atlas_pos = vec2<i32>(gid.xy) + params.region_ofs;
  if (atlas_pos.x >= bake_params.atlas_size.x || atlas_pos.y >= bake_params.atlas_size.y) {
    return;
  }

  let slice = i32(params.atlas_slice);
  textureStore(dest_light, atlas_pos, slice, dilate_texel(source_light, atlas_pos, slice));
}
