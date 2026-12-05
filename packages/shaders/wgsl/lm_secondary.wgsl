// lm_secondary.wgsl — WebGPU port of Godot's lightmapper "secondary" kernel
// (MODE_BOUNCE_LIGHT): the indirect-light pass. For every covered atlas texel
// it casts the path chunk [params.ray_from, params.ray_to) of
// cosine-weighted rays from the surface (lm_indirect_light_inc.wgsl:
// `trace_indirect_light`) and adds their averaged light to the accumulated
// lightmap — one dispatch per ray chunk, accumulating across dispatches.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `secondary` (MODE_BOUNCE_LIGHT) @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — main()
// bounds-check prologue + the MODE_BOUNCE_LIGHT block, including its
// `#ifdef USE_SH_LIGHTMAPS` parts, and the set-1 bindings it reads.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl)
//   group 1 — kernel I/O:
//     binding 0: dest_light      — texture_storage_2d_array<rgba16float, write>
//                                  PORT: the accumulation DESTINATION.
//                                  Upstream binds light_dest_tex here with the
//                                  comment "Unused" because its accum_light
//                                  is a read_write image; see the note below.
//     binding 1: source_light    — texture_2d_array<f32>, declared by
//                                  lm_indirect_light_inc.wgsl (the same
//                                  binding number in lm_light_probes.wgsl):
//                                  the primary pass's light_source_tex.
//     binding 2: source_position — texture_2d_array<f32> (rgba32float, the
//                                  post-unocclusion position atlas)
//     binding 3: source_normal   — texture_2d_array<f32> (rgba16float)
//     binding 4: accum_light     — texture_2d_array<f32> (rgba16float) — the
//                                  accumulation SOURCE (see the note below)
//     binding 5: environment     — texture_2d<f32> (rgba16float, ADR-0006):
//                                  the equirect panorama, sampled on a miss
//     binding 6: area_light_atlas — post-M6, not declared.
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)
//
// PORT (ping-pong accumulation): upstream reads `accum_light` with
// imageLoad and writes it back with imageStore — a read_write rgba16f
// storage image. WebGPU only guarantees read-write storage textures for
// r32uint / r32sint / r32float (Dawn rejects rgba16float ReadWrite), so the
// kernel reads one texture and writes another of the same format. The f16
// texel arithmetic is unchanged (load → add in f32 → store); the driver
// alternates the two textures between ray chunks, exactly where upstream
// submits and syncs (driver/stages/indirect-light.ts).
//
// PORT (ADR-0015): the `USE_SH_LIGHTMAPS` variant is a pipeline override
// constant (u32 — WebGPU's `constants` are numeric, 0 = off); with it on,
// accum_light has 4 × atlas_slices layers (slice * 4 + coefficient) and the
// light is accumulated as L0/L1 SH coefficients instead of irradiance.
// `USE_LIGHT_TEXTURE_FOR_BOUNCES` comes from lm_indirect_light_inc.wgsl.
//
// Empty texels return early and are never written: the destination keeps its
// cleared value. Godot clears the light textures to (0,0,0,0) after creating
// them; WebGPU textures are zero-initialized on creation.

#include "lm_common_inc.wgsl"
#include "lm_trace_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_direct_light_inc.wgsl"
#include "lm_indirect_light_inc.wgsl"

// GLSL: #ifdef USE_SH_LIGHTMAPS (see header).
override USE_SH_LIGHTMAPS: u32 = 0u;

@group(1) @binding(0) var dest_light: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(2) var source_position: texture_2d_array<f32>;
@group(1) @binding(3) var source_normal: texture_2d_array<f32>;
@group(1) @binding(4) var accum_light: texture_2d_array<f32>;
@group(1) @binding(5) var environment: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  let atlas_pos = vec2<i32>(gid.xy) + params.region_ofs;
  if (atlas_pos.x >= bake_params.atlas_size.x || atlas_pos.y >= bake_params.atlas_size.y) {
    return;
  }

  // Runtime-indexed below → var, not const (same as lm_primary.wgsl).
  var sh_accum = array<vec4<f32>, 4>(
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
  );
  var light_accum = vec3<f32>(0.0);

  // Retrieve starting normal and position.
  let slice = i32(params.atlas_slice);
  let normal = textureLoad(source_normal, atlas_pos, slice, 0).xyz;
  if (length(normal) < 0.5) {
    // The pixel is empty, skip processing it.
    return;
  }

  let position = textureLoad(source_position, atlas_pos, slice, 0).xyz;
  // GLSL: int neighbor_offset = atlas_pos.x < bake_params.atlas_size.x - 1 ? 1 : -1;
  // (Unlike the primary pass, the neighbor is chosen by the atlas edge, not
  // by its coverage, and the texel size lacks the supersampling factor —
  // upstream differences, kept.)
  let neighbor_offset = select(-1, 1, atlas_pos.x < bake_params.atlas_size.x - 1);
  let neighbor_position = textureLoad(source_position, atlas_pos + vec2<i32>(neighbor_offset, 0), slice, 0).xyz;
  let texel_size_world_space = distance(position, neighbor_position);
  // GLSL: random_seed(ivec3(params.ray_from, atlas_pos)) — the ray chunk is
  // part of the seed, so every chunk casts a different set of paths (the
  // uint reaches the ivec3 by bitcast, as the implicit GLSL conversion does).
  var noise = random_seed(vec3<i32>(bitcast<i32>(params.ray_from), atlas_pos));
  for (var i: u32 = params.ray_from; i < params.ray_to; i++) {
    let ray_dir = generate_ray_dir_from_normal(normal, &noise);
    let light = trace_indirect_light(position, ray_dir, &noise, texel_size_world_space, environment);

    if (USE_SH_LIGHTMAPS != 0u) {
      // These coefficients include the factored out SH evaluation, diffuse convolution, and final application, as well as the BRDF 1/PI and the spherical monte carlo factor.
      // LO: 1/(2*sqrtPI) * 1/(2*sqrtPI) * PI * PI * 1/PI = 0.25
      // L1: sqrt(3/(4*pi)) * sqrt(3/(4*pi)) * (PI*2/3) * (2 * PI) * 1/PI = 1.0
      // Note: This only works because we aren't scaling, rotating, or combing harmonics, we are just directing applying them in the shader.

      var c = array<f32, 4>(
        0.25, //l0
        ray_dir.y, //l1n1
        ray_dir.z, //l1n0
        ray_dir.x //l1p1
      );

      for (var j: u32 = 0u; j < 4u; j++) {
        // GLSL `sh_accum[j].rgb += …` — WGSL has no swizzle assignment.
        sh_accum[j] = vec4<f32>(sh_accum[j].rgb + light * c[j], sh_accum[j].a);
      }
    } else {
      light_accum += light;
    }
  }

  // Add the averaged result to the accumulated light texture.
  if (USE_SH_LIGHTMAPS != 0u) {
    for (var i: i32 = 0; i < 4; i++) {
      // PORT: read the source, write the destination (upstream: imageLoad +
      // imageStore on the same image).
      let accum = textureLoad(accum_light, atlas_pos, slice * 4 + i, 0);
      textureStore(dest_light, atlas_pos, slice * 4 + i, vec4<f32>(accum.rgb + sh_accum[i].rgb / f32(params.ray_count), accum.a));
    }
  } else {
    // PORT: read the source, write the destination (upstream: imageLoad +
    // imageStore on the same image).
    let accum = textureLoad(accum_light, atlas_pos, slice, 0);
    textureStore(dest_light, atlas_pos, slice, vec4<f32>(accum.rgb + light_accum / f32(params.ray_count), accum.a));
  }
}
