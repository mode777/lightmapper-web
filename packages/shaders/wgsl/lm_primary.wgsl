// lm_primary.wgsl — WebGPU port of Godot's lightmapper "primary" kernel
// (MODE_DIRECT_LIGHT): the direct-light pass. For every covered atlas texel
// it evaluates every light (lm_direct_light_inc.wgsl: Halton-disk texel
// anti-aliasing, Vogel-disk soft shadows, transparency) and stores
//   dest_light  = light_for_bounces — light × indirect_energy, which the
//                 bounce and probe passes read back (Godot's
//                 `2_light_primary_*.exr` dump),
//   accum_light = light_for_texture — the static lights' contribution,
//                 i.e. the lightmap the later passes accumulate into.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `primary` (MODE_DIRECT_LIGHT) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0
// (Nov 20, 2026) — main() bounds-check prologue + the MODE_DIRECT_LIGHT
// block, including its `#ifdef USE_SH_LIGHTMAPS` / `USE_SHADOWMASK` parts.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl)
//   group 1 — kernel I/O:
//     binding 0: dest_light      — texture_storage_2d_array<rgba16float, write>
//                                  (driver: light_source_tex)
//     binding 1: source_light    — NOT DECLARED. Upstream binds light_dest_tex
//                                  here with the comment "will be unused";
//                                  WebGPU only requires statically used
//                                  bindings, so neither the kernel nor the
//                                  driver wastes a texture on it (binding
//                                  number kept free for lm_secondary).
//     binding 2: source_position — texture_2d_array<f32> (rgba32float, the
//                                  post-unocclude position atlas)
//     binding 3: source_normal   — texture_2d_array<f32> (rgba16float)
//     binding 4: accum_light     — texture_storage_2d_array<rgba16float, write>
//                                  (driver: light_accum_tex)
//     binding 5: shadowmask      — texture_storage_2d_array<rgba8unorm, write>
//                                  (USE_SHADOWMASK; see the override note)
//     binding 6: area_light_atlas — post-M6, not declared.
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)
//
// PORT (ADR-0015): upstream compiles the `USE_SH_LIGHTMAPS` and
// `USE_SHADOWMASK` variants of this kernel from the same source through
// `#define`s. WGSL has no preprocessor, so they are pipeline override
// constants (u32 — the WebGPU `constants` are numeric, 0 = off) that the
// driver sets at pipeline creation; the plain file validates under naga with
// both off. Because an override does not remove a binding from a pipeline's
// interface, binding 5 always exists: with shadowmask off the driver binds a
// 1×1×1 dummy texture. SH lightmaps widen accum_light to 4 × atlas_slices
// layers (driver-side, M4/M5).
//
// Empty texels return early and leave both destinations at their cleared
// value. Godot clears light_source_tex / light_accum_tex to (0,0,0,0) after
// creating them; WebGPU textures are zero-initialized on creation, so the
// explicit clear has no equivalent here.

#include "lm_common_inc.wgsl"
#include "lm_trace_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_direct_light_inc.wgsl"

// GLSL: #ifdef USE_SH_LIGHTMAPS / #ifdef USE_SHADOWMASK (see header).
override USE_SH_LIGHTMAPS: u32 = 0u;
override USE_SHADOWMASK: u32 = 0u;

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(2) var source_position: texture_2d_array<f32>;
@group(1) @binding(3) var source_normal: texture_2d_array<f32>;
@group(1) @binding(4) var accum_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(5) var shadowmask: texture_storage_2d_array<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  let atlas_pos = vec2<i32>(gid.xy) + params.region_ofs;
  if (atlas_pos.x >= bake_params.atlas_size.x || atlas_pos.y >= bake_params.atlas_size.y) {
    return;
  }

  let slice = i32(params.atlas_slice);

  let normal = textureLoad(source_normal, atlas_pos, slice, 0).xyz;
  if (length(normal) < 0.5) {
    return; //empty texel, no process
  }
  let position = textureLoad(source_position, atlas_pos, slice, 0).xyz;
  var neighbor_position = textureLoad(source_position, atlas_pos + vec2<i32>(1, 0), slice, 0);
  if (neighbor_position.w < 0.001) {
    // Empty texel, try again.
    // GLSL `neighbor_position.xyz = …` — WGSL has no swizzle assignment.
    neighbor_position = vec4<f32>(
      textureLoad(source_position, atlas_pos + vec2<i32>(-1, 0), slice, 0).xyz,
      neighbor_position.w,
    );
  }
  let texel_size_world_space = distance(position, neighbor_position.xyz) * bake_params.supersampling_factor;

  var light_for_texture = vec3<f32>(0.0);
  var light_for_bounces = vec3<f32>(0.0);

  var shadowmask_value = 0.0;

  // Runtime-indexed below → var, not const.
  var sh_accum = array<vec4<f32>, 4>(
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
  );

  // Use atlas position and a prime number as the seed.
  var noise = random_seed(vec3<i32>(atlas_pos, 43573547));
  for (var i: u32 = 0u; i < bake_params.light_count; i++) {
    var light: vec3<f32>;
    var light_dir: vec3<f32>;
    var shadow: f32;
    trace_direct_light(position, normal, i, true, &light, &light_dir, &noise, texel_size_world_space, &shadow);

    if (lights[i].static_bake != 0u) {
      light_for_texture += light;

      if (USE_SH_LIGHTMAPS != 0u) {
        // For L0, light needs to be attenuated by dot(normal, light_dir) else it is oversaturated when sampled later.
        // For L1, light can't be attenuated by dot(normal, light_dir) since when sampling later, the dot product is done.
        // The output of trace_direct_light() is already attenuated by dot(normal, light_dir).
        // So L0 and L1 has the following relationship: L1 = L0 / dot(normal, light_dir).

        // For L1 packing to work, there needs to be a defined ratio (4) between L0 and L1 values.
        // This ratio is achieved with two coefficients c_l0 and c_l1, and ensuring that
        // 4 = (c_l0 * LO) / (c_l1 * L1)

        // For direct lights to look right, its effective "energy" needs to be 1 since it is not being integrated
        // unlike indirect lighting.
        // This binds c_l0 and c_l1 to the following relationship: 1 = c_l0 + c_l1

        let attenuation = dot(normal, light_dir);

        if (attenuation <= 0.0001) {
          // GODOT-QUIRK: `continue` skips the rest of the light's body —
          // including the light_for_bounces accumulation and the shadowmask
          // update below — not just the SH part.
          continue;
        }

        let c_l0 = 1.0 / (1.0 + 4.0 * attenuation);
        let c_l1 = 1.0 - c_l0;
        var c = array<f32, 4>(
          c_l0, //l0
          c_l1 / attenuation * light_dir.y, //l1n1
          c_l1 / attenuation * light_dir.z, //l1n0
          c_l1 / attenuation * light_dir.x, //l1p1
        );

        for (var j: u32 = 0u; j < 4u; j++) {
          sh_accum[j] = vec4<f32>(sh_accum[j].rgb + light * c[j] * bake_params.exposure_normalization, sh_accum[j].a);
        }
      }
    }

    light_for_bounces += light * lights[i].indirect_energy;

    if (USE_SHADOWMASK != 0u) {
      // GLSL compares `uint i` with the int field (int → uint conversion).
      if (lights[i].type_ == LIGHT_TYPE_DIRECTIONAL && i == bitcast<u32>(bake_params.shadowmask_light_idx)) {
        shadowmask_value = max(shadowmask_value, shadow);
      }
    }
  }

  light_for_bounces *= bake_params.exposure_normalization;
  textureStore(dest_light, atlas_pos, slice, vec4<f32>(light_for_bounces, 1.0));

  if (USE_SH_LIGHTMAPS != 0u) {
    // Keep for adding at the end.
    for (var j: u32 = 0u; j < 4u; j++) {
      textureStore(accum_light, atlas_pos, slice * 4 + i32(j), sh_accum[j]);
    }
  } else {
    light_for_texture *= bake_params.exposure_normalization;
    textureStore(accum_light, atlas_pos, slice, vec4<f32>(light_for_texture, 1.0));
  }

  if (USE_SHADOWMASK != 0u) {
    textureStore(shadowmask, atlas_pos, slice, vec4<f32>(shadowmask_value, shadowmask_value, shadowmask_value, 1.0));
  }
}
