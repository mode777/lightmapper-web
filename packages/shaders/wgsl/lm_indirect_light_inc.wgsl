// lm_indirect_light_inc.wgsl — WebGPU port of the indirect-light section of
// Godot's lightmapper compute shader: `trace_environment_color` and
// `trace_indirect_light` — the path loop behind the bounce (secondary) and
// light-probe kernels.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — the whole
// `#if defined(MODE_BOUNCE_LIGHT) || defined(MODE_LIGHT_PROBES)` block, plus
// the `source_light` binding the block reads (set 1, binding 1 — the same
// number in both kernels).
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Why an include: upstream compiles this section into two kernels —
// secondary (MODE_BOUNCE_LIGHT, lm_secondary.wgsl) and light_probes
// (MODE_LIGHT_PROBES, lm_light_probes.wgsl) — each with and without
// USE_LIGHT_TEXTURE_FOR_BOUNCES. All four variants include this file, so
// the path loop exists exactly once (lm_compute.glsl's block, 1:1).
//
// PORT notes:
//  - GLSL `inout`/`out` parameters become `ptr<function, T>` arguments.
//  - `vec3 uvw = vec3(uv, float(slice))` / `texelFetch`: the array layer is
//    an explicit `i32(…)` argument of textureSampleLevel.
//  - `#ifdef USE_LIGHT_TEXTURE_FOR_BOUNCES` is a pipeline override constant
//    (ADR-0015): `if (USE_LIGHT_TEXTURE_FOR_BOUNCES != 0u) { … } else { … }`
//    in source order. The override does not prune bindings, so
//    `source_light` is declared here unconditionally and the driver always
//    binds the primary pass's light_source_tex — also when the kernel
//    traces the lights itself.
//  - `environment` is a FUNCTION PARAMETER, not a binding of this include:
//    upstream binds the panorama at set 1 binding 5 in the secondary kernel
//    but at binding 2 in the light-probe kernel, and an include must stay
//    valid on its own (tools/wgsl-check validates every .wgsl). Each kernel
//    declares its own upstream binding and passes the texture in.
//  - u32 wrap-around is *used* by upstream and defined arithmetic in WGSL
//    (unsigned overflow is modulo 2^32): `depth -= 1u` at depth 0 followed
//    by the loop's `depth++` revisits the same depth (see GODOT-QUIRK).
//  - On a miss both `r_triangle`/`r_barycentric` outputs stay untouched
//    like the GLSL; WGSL zero-initializes them, and no caller reads them
//    after a miss.

#include "lm_common_inc.wgsl"
#include "lm_trace_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_direct_light_inc.wgsl"

// The primary pass's light_source_tex: every light × indirect_energy ×
// exposure_normalization, read at the hit (upstream set 1 binding 1).
@group(1) @binding(1) var source_light: texture_2d_array<f32>;

// GLSL: #ifdef USE_LIGHT_TEXTURE_FOR_BOUNCES (see header).
override USE_LIGHT_TEXTURE_FOR_BOUNCES: u32 = 0u;

// PORT (ADR-0006): the panorama is an rgba16float 2D texture here where
// Godot uploads rgba32f (float32-filterable is optional in WebGPU); the
// mapping is unchanged.
fn trace_environment_color(environment: texture_2d<f32>, ray_dir: vec3<f32>) -> vec3<f32> {
  // GLSL: mat3(bake_params.env_transform) — the upper-left 3×3 of the
  // mat3x4, i.e. the xyz of its three columns.
  let sky_dir = normalize(mat3x3<f32>(bake_params.env_transform[0].xyz, bake_params.env_transform[1].xyz, bake_params.env_transform[2].xyz) * ray_dir);
  var st = vec2<f32>(atan2(sky_dir.x, sky_dir.z) - PI, acos(sky_dir.y));
  if (st.x < 0.0) {
    st.x += PI * 2.0;
  }

  return textureSampleLevel(environment, linear_sampler, st / vec2<f32>(PI * 2.0, PI), 0.0).rgb;
}

fn trace_indirect_light(
  p_position: vec3<f32>,
  p_ray_dir: vec3<f32>,
  r_noise: ptr<function, u32>,
  p_texel_size: f32,
  environment: texture_2d<f32>,
) -> vec3<f32> {
  // The lower limit considers the case where the lightmapper might have bounces disabled but light probes are requested.
  var position = p_position;
  var ray_dir = p_ray_dir;
  let max_depth = max(bake_params.bounces, 1u);
  var transparency_rays_left = bake_params.transparency_rays;
  var throughput = vec3<f32>(1.0);
  var light = vec3<f32>(0.0);
  for (var depth: u32 = 0u; depth < max_depth; depth++) {
    var tidx: u32;
    var barycentric: vec3<f32>;
    let trace_result = trace_ray_closest_hit_triangle(
      position + ray_dir * bake_params.bias,
      position + ray_dir * length(bake_params.world_size),
      &tidx,
      &barycentric,
    );
    if (trace_result == RAY_FRONT) {
      let vert0 = vertices[triangles[tidx].indices.x];
      let vert1 = vertices[triangles[tidx].indices.y];
      let vert2 = vertices[triangles[tidx].indices.z];
      // GLSL: vec3 uvw = vec3(barycentric-interpolated uv, float(slice)).
      let uv = barycentric.x * vert0.uv + barycentric.y * vert1.uv + barycentric.z * vert2.uv;
      let slice = i32(triangles[tidx].slice);
      position = barycentric.x * vert0.position + barycentric.y * vert1.position + barycentric.z * vert2.position;

      let prev_normal = ray_dir;

      let norm0 = vec3<f32>(vert0.normal_xy, vert0.normal_z);
      let norm1 = vec3<f32>(vert1.normal_xy, vert1.normal_z);
      let norm2 = vec3<f32>(vert2.normal_xy, vert2.normal_z);
      var normal = barycentric.x * norm0 + barycentric.y * norm1 + barycentric.z * norm2;

      var direct_light = vec3<f32>(0.0);
      if (USE_LIGHT_TEXTURE_FOR_BOUNCES != 0u) {
        direct_light += textureSampleLevel(source_light, linear_sampler, uv, slice, 0.0).rgb;
      } else {
        // Trace the lights directly. Significantly more expensive but more accurate in scenarios
        // where the lightmap texture isn't reliable.
        for (var i: u32 = 0u; i < bake_params.light_count; i++) {
          var light: vec3<f32>; // shadows the path's `light`, as in the GLSL
          var light_dir: vec3<f32>;
          var shadow: f32;
          trace_direct_light(position, normal, i, false, &light, &light_dir, r_noise, p_texel_size, &shadow);
          direct_light += light * lights[i].indirect_energy;
        }

        direct_light *= bake_params.exposure_normalization;
      }

      // Bilinear lookups at the hit: a hit within about one lightmap texel
      // of the hit surface's chart edge blends with uncovered (alpha 0)
      // atlas texels — the same class of leak as the shadow ray's (§9.3),
      // here as a partly "transparent", darker edge.
      let albedo_alpha = textureSampleLevel(albedo_tex, linear_sampler, uv, slice, 0.0).rgba;
      var emissive = textureSampleLevel(emission_tex, linear_sampler, uv, slice, 0.0).rgb;
      emissive *= bake_params.exposure_normalization;

      light += throughput * emissive * albedo_alpha.a;
      throughput = mix(throughput, throughput * albedo_alpha.rgb, albedo_alpha.a);
      light += throughput * direct_light * bake_params.bounce_indirect_energy * albedo_alpha.a;

      if (albedo_alpha.a < 1.0) {
        // GODOT-QUIRK: a transparent hit does not consume a bounce — and it
        // relies on unsigned wrap-around to say so. At depth 0,
        // `depth -= 1u` yields 0xFFFFFFFF and the loop's `depth++` brings it
        // back to 0, so the same depth is revisited. The path is bounded by
        // the transparency budget instead (and by Russian roulette).
        transparency_rays_left -= 1u;
        depth -= 1u;
        if (transparency_rays_left <= 0u) {
          break;
        }

        // Either bounce off the transparent surface or keep going forward.
        // ("Keep going" is a fresh cosine-weighted lobe about the PREVIOUS
        // RAY, assigned to `normal` below — not a refraction.)
        let pa = albedo_alpha.a * albedo_alpha.a;
        if (randomize(r_noise) > pa) {
          normal = prev_normal;
        }

        position += normal * bake_params.bias;
      }

      // Use Russian Roulette to determine a probability to terminate the bounce earlier as an optimization.
      // <https://computergraphics.stackexchange.com/questions/2316/is-russian-roulette-really-the-answer>
      let p = max(max(throughput.x, throughput.y), throughput.z);
      if (randomize(r_noise) > p) {
        break;
      }

      // Boost the throughput from the probability of the ray being terminated early.
      throughput *= 1.0 / p;

      // Generate a new ray direction for the next bounce from this surface's normal.
      ray_dir = generate_ray_dir_from_normal(normal, r_noise);
    } else if (trace_result == RAY_MISS) {
      // Look for the environment color and stop bouncing.
      light += throughput * trace_environment_color(environment, ray_dir);
      break;
    } else if (trace_result == RAY_BACK) {
      let vert0 = vertices[triangles[tidx].indices.x];
      let vert1 = vertices[triangles[tidx].indices.y];
      let vert2 = vertices[triangles[tidx].indices.z];
      let uv = barycentric.x * vert0.uv + barycentric.y * vert1.uv + barycentric.z * vert2.uv;
      let slice = i32(triangles[tidx].slice);
      position = barycentric.x * vert0.position + barycentric.y * vert1.position + barycentric.z * vert2.position;

      let albedo_alpha = textureSampleLevel(albedo_tex, linear_sampler, uv, slice, 0.0).rgba;

      // GODOT-QUIRK: never true — albedo_tex is rgba8unorm, so alpha ≤ 1.
      if (albedo_alpha.a > 1.0) {
        break;
      }

      // Same transparency juggling as the RAY_FRONT branch (see above). The
      // `<= 0u` test only ever fires because the decrement precedes it; with
      // transparency_rays == 0 the u32 would wrap and never stop the path.
      transparency_rays_left -= 1u;
      depth -= 1u;
      if (transparency_rays_left <= 0u) {
        break;
      }

      let norm0 = vec3<f32>(vert0.normal_xy, vert0.normal_z);
      let norm1 = vec3<f32>(vert1.normal_xy, vert1.normal_z);
      let norm2 = vec3<f32>(vert2.normal_xy, vert2.normal_z);
      let normal = barycentric.x * norm0 + barycentric.y * norm1 + barycentric.z * norm2;

      var direct_light = vec3<f32>(0.0);
      if (USE_LIGHT_TEXTURE_FOR_BOUNCES != 0u) {
        direct_light += textureSampleLevel(source_light, linear_sampler, uv, slice, 0.0).rgb;
      } else {
        // Trace the lights directly. Significantly more expensive but more accurate in scenarios
        // where the lightmap texture isn't reliable.
        for (var i: u32 = 0u; i < bake_params.light_count; i++) {
          var light: vec3<f32>; // shadows the path's `light`, as in the GLSL
          var light_dir: vec3<f32>;
          var shadow: f32;
          trace_direct_light(position, normal, i, false, &light, &light_dir, r_noise, p_texel_size, &shadow);
          direct_light += light * lights[i].indirect_energy;
        }

        direct_light *= bake_params.exposure_normalization;
      }

      var emissive = textureSampleLevel(emission_tex, linear_sampler, uv, slice, 0.0).rgb;
      emissive *= bake_params.exposure_normalization;

      light += throughput * emissive * albedo_alpha.a;
      throughput = mix(mix(throughput, throughput * albedo_alpha.rgb, albedo_alpha.a), vec3<f32>(0.0), albedo_alpha.a);
      light += throughput * direct_light * bake_params.bounce_indirect_energy * albedo_alpha.a;

      // A back-face hit passes straight through: same ray, no new direction.
      position += ray_dir * bake_params.bias;
    }
  }

  return light;
}
