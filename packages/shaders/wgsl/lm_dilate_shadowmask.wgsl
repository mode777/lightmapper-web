// lm_dilate_shadowmask.wgsl — the shadowmask run of Godot's lightmapper
// "dilate" kernel (MODE_DILATE): the same search as lm_dilate.wgsl
// (lm_dilate_inc.wgsl), stored into a rgba8unorm shadowmask atlas instead of
// a rgba16float lightmap. Godot bakes shadowmasks in this format
// (DATA_FORMAT_R8G8B8A8_UNORM) and dilates them with the lightmap kernel
// (`_dilate(…, shadowmask_tex2, shadowmask_tex, …)`).
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version `dilate`
// (MODE_DILATE) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026),
// and its shadowmask call site in lightmapper_rd.cpp `bake()`.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// PORT: upstream has ONE `dilate` SPIR-V, whose `dest_light` is declared
// `layout(rgba16f)`, and binds the rgba8 shadowmask atlas to it — undefined
// behaviour in Vulkan (the shader's image format does not match the view's);
// the hardware converts through the view's format, so the store is quantized
// to 8-bit unorm. WGSL binds the storage format into the binding's type, so
// the shadowmask run is this module: the identical kernel with `dest_light`
// declared rgba8unorm — the format the view always had (ADR-0019).
//
// Binding map (see docs/DESIGN.md §5) — as lm_dilate.wgsl, except:
//     binding 0: dest_light   — texture_storage_2d_array<rgba8unorm, write>
//     binding 1: source_light — texture_2d_array<f32> (the rgba8unorm
//                               shadowmask atlas before this pass)

#include "lm_common_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_dilate_inc.wgsl"

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba8unorm, write>;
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
