// lm_direct_light_inc.wgsl — WebGPU port of the direct-light section of
// Godot's lightmapper compute shader: the PCG hash RNG, the sample-direction
// generators, omni-light attenuation, the Halton texel / Vogel light sample
// disks and `trace_direct_light` — the per-texel, per-light shading with
// anti-aliasing, soft shadows and transparency.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — `hash`,
// `random_seed`, `randomize`, `PI`,
// `generate_hemisphere_cosine_weighted_direction`,
// `generate_sphere_uniform_direction`, `generate_ray_dir_from_normal`
// (the unconditional common section, complete) and the whole
// `#if defined(MODE_DIRECT_LIGHT) || defined(MODE_BOUNCE_LIGHT) ||
// defined(MODE_LIGHT_PROBES)` block: `get_omni_attenuation`, `AA_SAMPLES`,
// `halton_map`, `get_vogel_disk`, `trace_direct_light`.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Why an include: upstream compiles this section into three kernels —
// primary (M3), secondary without USE_LIGHT_TEXTURE_FOR_BOUNCES and the
// light probes (M4). Every one of those ports includes this file, so the
// port exists exactly once (lm_compute.glsl's common section + `#if`
// block, 1:1). The direction generators were added with M4: the bounce
// kernel samples its paths with `generate_ray_dir_from_normal`, the probe
// kernel with `generate_sphere_uniform_direction`.
//
// PORT notes:
//  - GLSL `inout`/`out` parameters become `ptr<function, T>` arguments.
//  - GLSL `cond ? a : b` becomes `select(a, b, cond)`; mixed int/uint/float
//    expressions get their implicit conversions spelled out.
//  - `distance` (first parameter of get_omni_attenuation) is a WGSL
//    built-in function name → `p_distance`. Reserved words `size`/`range`
//    are `size_`/`range_` on the Light struct (lm_common_inc.wgsl).
//  - The LIGHT_TYPE_AREA branch of trace_direct_light is NOT ported: it
//    lives in lm_area_lights_inc.glsl (master-only) and area lights are
//    post-M6 (docs/ROADMAP.md); the scene API cannot create them, so omni
//    and spot lights take the same `else` branch they take upstream.
//  - `p_position` is assigned by the hard-shadow branch (a copy, `in`
//    parameter in GLSL) → local `var`.
//  - `mat3(tangent, bitangent, normal)` takes its vectors as COLUMNS; so
//    does `mat3x3<f32>(…)` — `normal_mat * dir` is the same product.
//  - GLSL evaluates the two `randomize` calls of a generator in source
//    order; so do the `let`s here (the order in which the RNG is consumed
//    is part of the port — it decides which paths a seed produces).

#include "lm_common_inc.wgsl"
#include "lm_trace_inc.wgsl"
#include "lm_params_inc.wgsl"

// https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
fn hash(value: u32) -> u32 {
  let state = value * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn random_seed(seed: vec3<i32>) -> u32 {
  // GLSL: hash(seed.x ^ hash(seed.y ^ hash(seed.z))) — the int components
  // are converted to uint on their way into hash().
  return hash(bitcast<u32>(seed.x) ^ hash(bitcast<u32>(seed.y) ^ bitcast<u32>(seed.z)));
}

// generates a random value in range [0.0, 1.0)
fn randomize(value: ptr<function, u32>) -> f32 {
  *value = hash(*value);
  return f32(*value) / 4294967296.0;
}

const PI: f32 = 3.14159265;

// http://www.realtimerendering.com/raytracinggems/unofficial_RayTracingGems_v1.4.pdf (chapter 15)
fn generate_hemisphere_cosine_weighted_direction(r_noise: ptr<function, u32>) -> vec3<f32> {
  let noise1 = randomize(r_noise);
  let noise2 = randomize(r_noise) * 2.0 * PI;

  return vec3<f32>(sqrt(noise1) * cos(noise2), sqrt(noise1) * sin(noise2), sqrt(1.0 - noise1));
}

// Distribution generation adapted from "Generating uniformly distributed numbers on a sphere"
// <http://corysimon.github.io/articles/uniformdistn-on-sphere/>
fn generate_sphere_uniform_direction(r_noise: ptr<function, u32>) -> vec3<f32> {
  let theta = 2.0 * PI * randomize(r_noise);
  let phi = acos(1.0 - 2.0 * randomize(r_noise));
  return vec3<f32>(sin(phi) * cos(theta), sin(phi) * sin(theta), cos(phi));
}

fn generate_ray_dir_from_normal(normal: vec3<f32>, r_noise: ptr<function, u32>) -> vec3<f32> {
  // GLSL `abs(normal.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0)`.
  let v0 = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(normal.z) < 0.999);
  let tangent = normalize(cross(v0, normal));
  let bitangent = normalize(cross(tangent, normal));
  let normal_mat = mat3x3<f32>(tangent, bitangent, normal);
  return normal_mat * generate_hemisphere_cosine_weighted_direction(r_noise);
}

fn get_omni_attenuation(p_distance: f32, inv_range: f32, decay: f32) -> f32 {
  var nd = p_distance * inv_range;
  nd *= nd;
  nd *= nd; // nd^4
  nd = max(1.0 - nd, 0.0);
  nd *= nd; // nd^2
  return nd * pow(max(p_distance, 0.0001), -decay);
}

const AA_SAMPLES: u32 = 16u;

// Module-scope var (not const) so runtime indexing is portable across WGSL
// implementations (same as `directions` in lm_dilate.wgsl).
var<private> halton_map = array<vec2<f32>, 16>(
  vec2<f32>(0.5, 0.33333333),
  vec2<f32>(0.25, 0.66666667),
  vec2<f32>(0.75, 0.11111111),
  vec2<f32>(0.125, 0.44444444),
  vec2<f32>(0.625, 0.77777778),
  vec2<f32>(0.375, 0.22222222),
  vec2<f32>(0.875, 0.55555556),
  vec2<f32>(0.0625, 0.88888889),
  vec2<f32>(0.5625, 0.03703704),
  vec2<f32>(0.3125, 0.37037037),
  vec2<f32>(0.8125, 0.7037037),
  vec2<f32>(0.1875, 0.14814815),
  vec2<f32>(0.6875, 0.48148148),
  vec2<f32>(0.4375, 0.81481481),
  vec2<f32>(0.9375, 0.25925926),
  vec2<f32>(0.03125, 0.59259259),
);

fn get_vogel_disk(p_i: f32, p_rotation: f32, p_sample_count_sqrt: f32) -> vec2<f32> {
  const golden_angle: f32 = 2.4;

  let r = sqrt(p_i + 0.5) / p_sample_count_sqrt;
  let theta = p_i * golden_angle + p_rotation;

  return vec2<f32>(cos(theta), sin(theta)) * r;
}

fn trace_direct_light(
  p_position: vec3<f32>,
  p_normal: vec3<f32>,
  p_light_index: u32,
  p_soft_shadowing: bool,
  r_light: ptr<function, vec3<f32>>,
  r_light_dir: ptr<function, vec3<f32>>,
  r_noise: ptr<function, u32>,
  p_texel_size: f32,
  r_shadow: ptr<function, f32>,
) {
  const EPSILON: f32 = 0.00001;

  *r_light = vec3<f32>(0.0);
  *r_shadow = 0.0;
  // PORT: the GLSL leaves r_light_dir undefined on the early-return paths
  // below. WGSL zero-initializes function variables, so pin that here —
  // callers only read it for lights that returned a contribution.
  *r_light_dir = vec3<f32>(0.0);

  var light_pos: vec3<f32>;
  var dist: f32;
  var attenuation: f32;
  var soft_shadowing_disk_size: f32;
  // Only the (unported) area-light branch ever touches this.
  let light_texture_color = vec3<f32>(1.0);
  var shadow_dir: vec3<f32>;
  let light_data = lights[p_light_index];
  if (light_data.type_ == LIGHT_TYPE_DIRECTIONAL) {
    let light_vec = light_data.direction;
    light_pos = p_position - light_vec * length(bake_params.world_size);
    *r_light_dir = normalize(light_pos - p_position);
    shadow_dir = *r_light_dir;
    dist = length(bake_params.world_size);
    attenuation = 1.0;
    attenuation *= max(0.0, dot(p_normal, *r_light_dir));
    soft_shadowing_disk_size = light_data.size_;
  } else {
    // PORT: upstream's `else if (light_data.type == LIGHT_TYPE_AREA)`
    // branch goes here — see the header.
    light_pos = light_data.position;
    *r_light_dir = normalize(light_pos - p_position);
    shadow_dir = *r_light_dir;
    dist = distance(p_position, light_pos);
    if (dist > light_data.range_) {
      return;
    }

    soft_shadowing_disk_size = light_data.size_ / dist;

    attenuation = get_omni_attenuation(dist, 1.0 / light_data.range_, light_data.attenuation);

    if (light_data.type_ == LIGHT_TYPE_SPOT) {
      let rel = normalize(p_position - light_pos);
      let cos_spot_angle = light_data.cos_spot_angle;
      let cos_angle = dot(rel, light_data.direction);

      if (cos_angle < cos_spot_angle) {
        return;
      }

      let scos = max(cos_angle, cos_spot_angle);
      let spot_rim = max(0.0001, (1.0 - scos) / (1.0 - cos_spot_angle));
      attenuation *= 1.0 - pow(spot_rim, light_data.inv_spot_attenuation);
    }
    attenuation *= max(0.0, dot(p_normal, *r_light_dir));
  }

  if (attenuation * light_data.energy <= 0.0001) {
    return;
  }

  var penumbra = 0.0;
  var penumbra_color = vec3<f32>(0.0);
  if (p_soft_shadowing) {
    let use_soft_shadows = light_data.size_ > 0.0;
    let ray_count: u32 = AA_SAMPLES;
    let total_ray_count = select(ray_count, params.ray_count, use_soft_shadows);
    let shadowing_rays_check_penumbra_denom: u32 = 2u;
    let shadowing_ray_count = max(1u, params.ray_count / ray_count);
    let shadowing_ray_count_sqrt = sqrt(f32(total_ray_count));

    // Setup tangent pass to calculate AA samples over the current texel.
    //
    // GODOT-QUIRK: the helper vector is chosen from the SIGNED normal.y (the
    // sibling function generate_ray_dir_from_normal uses abs(normal.z)). For
    // a surface facing straight DOWN — normal (0, -1, 0), any flat ceiling —
    // y = -1 < 0.777 picks aux = up, which is antiparallel to the normal:
    // cross() is the zero vector and normalize(0) is NaN. The NaN propagates
    // into `origin` below, every shadow ray of that texel starts at a NaN
    // position and misses, so downward-facing surfaces receive NO direct
    // shadows at all (penumbra = 1 for every light). The same expression for
    // light_aux degenerates for a ray pointing exactly straight down (the
    // texel exactly beneath a light). Verified on software WebGPU with
    // mirrored floor/ceiling scenes (tools/selfcheck/m3-direct-light.js) and
    // still present upstream (4.6). Kept as-is; fixing it needs an ADR.
    let aux = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), p_normal.y < 0.777);
    let tangent = normalize(cross(p_normal, aux));
    let bitan = normalize(cross(p_normal, tangent));

    // Setup light tangent pass to calculate samples over disk aligned towards the light
    let light_to_point = -shadow_dir;
    let light_aux = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), light_to_point.y < 0.777);
    let light_to_point_tan = normalize(cross(light_to_point, light_aux));
    let light_to_point_bitan = normalize(cross(light_to_point, light_to_point_tan));

    var aa_power = 0.0;
    for (var i: u32 = 0u; i < ray_count; i++) {
      // Create a random sample within the texel.
      let disk_sample = (halton_map[i] - vec2<f32>(0.5)) * p_texel_size * light_data.shadow_blur;
      // Align the sample to world space.
      let disk_aligned = disk_sample.x * tangent + disk_sample.y * bitan;
      var origin = p_position - disk_aligned;
      let light_dir = normalize(light_pos - origin);

      var power = 0.0;
      var light_color = vec3<f32>(0.0);
      var power_accm: u32 = 0u;
      let prev_pos = origin;
      if (use_soft_shadows) {
        var soft_shadow_hits: u32 = 0u;
        for (var j: u32 = 0u; j < shadowing_ray_count; j++) {
          origin = prev_pos;

          // Optimization:
          // Once already traced an important proportion of rays, if all are hits or misses,
          // assume we're not in the penumbra so we can infer the rest would have the same result.
          //
          // GODOT-QUIRK: `soft_shadow_hits` below is incremented for *every
          // traced ray* — misses and hits alike — so against opaque
          // geometry it always equals `j` here: the "assume totally lit"
          // inference always fires once half the per-sample rays are traced
          // and the "totally dark" branch is unreachable. Only the first
          // `shadowing_ray_count / 2` rays of each AA sample are therefore
          // ever traced (low: 1, medium: 4, high: 16, ultra: 64). With
          // `ray_count` < 32 (`shadowing_ray_count == 1`) the check fires at
          // j == 0 before any ray is traced, and the `power /
          // float(power_accm)` average below divides 0 by 0 — a NaN
          // lightmap for lights with `size > 0`. Both are upstream
          // behavior at the pinned commit and are kept as-is.
          if (j == shadowing_ray_count / shadowing_rays_check_penumbra_denom) {
            if (soft_shadow_hits == j) {
              // Assume totally lit
              soft_shadow_hits = shadowing_ray_count;
              break;
            } else if (soft_shadow_hits == 0u) {
              // Assume totally dark
              soft_shadow_hits = 0u;
              break;
            }
          }

          let a = randomize(r_noise) * 2.0 * PI;
          // Start from (total_ray_count - 1) so we check the outer points first.
          let vogel_index = f32(total_ray_count - 1u - (i * shadowing_ray_count + j));
          let light_disk_sample = get_vogel_disk(vogel_index, a, shadowing_ray_count_sqrt) * soft_shadowing_disk_size * light_data.shadow_blur;
          let light_disk_to_point = normalize(light_to_point + light_disk_sample.x * light_to_point_tan + light_disk_sample.y * light_to_point_bitan);
          var sample_penumbra = 0.0;
          var sample_penumbra_color = light_data.color * light_texture_color;
          var sample_did_hit = false;

          for (var iter: u32 = 0u; iter < bake_params.transparency_rays; iter++) {
            var hit_albedo = vec4<f32>(1.0);
            var hit_position: vec3<f32>;
            // Offset the ray origin for AA, offset the light position for soft shadows.
            let ret = trace_ray_closest_hit_triangle_albedo_alpha(
              origin - light_disk_to_point * (bake_params.bias + length(disk_sample)),
              p_position - light_disk_to_point * dist,
              &hit_albedo,
              &hit_position,
            );
            if (ret == RAY_MISS) {
              if (!sample_did_hit) {
                sample_penumbra = 1.0;
              }
              soft_shadow_hits += 1u;
              break;
            } else if (ret == RAY_FRONT || ret == RAY_BACK) {
              let contribute = ret == RAY_FRONT || !sample_did_hit;
              if (!sample_did_hit) {
                sample_penumbra = 1.0;
                sample_did_hit = true;
              }

              soft_shadow_hits += 1u;

              if (contribute) {
                sample_penumbra_color = mix(sample_penumbra_color, sample_penumbra_color * hit_albedo.rgb, hit_albedo.a);
                sample_penumbra *= 1.0 - hit_albedo.a;
              }
              origin = hit_position + shadow_dir * bake_params.bias;

              if (sample_penumbra - EPSILON <= 0.0) {
                break;
              }
            }
          }

          power += sample_penumbra;
          light_color += sample_penumbra_color;
          power_accm++;
        }
      } else { // No soft shadows (size == 0).
        var sample_penumbra = 0.0;
        var sample_penumbra_color = light_data.color * light_texture_color;
        var sample_did_hit = false;
        for (var iter: u32 = 0u; iter < bake_params.transparency_rays; iter++) {
          var hit_albedo = vec4<f32>(1.0);
          var hit_position: vec3<f32>;
          // Offset the ray origin for AA, offset the light position for soft shadows.
          let ret = trace_ray_closest_hit_triangle_albedo_alpha(
            origin + light_dir * (bake_params.bias + length(disk_sample)),
            light_pos,
            &hit_albedo,
            &hit_position,
          );
          if (ret == RAY_MISS) {
            if (!sample_did_hit) {
              sample_penumbra = 1.0;
            }
            break;
          } else if (ret == RAY_FRONT || ret == RAY_BACK) {
            let contribute = ret == RAY_FRONT || !sample_did_hit;
            if (!sample_did_hit) {
              sample_penumbra = 1.0;
              sample_did_hit = true;
            }

            if (contribute) {
              sample_penumbra_color = mix(sample_penumbra_color, sample_penumbra_color * hit_albedo.rgb, hit_albedo.a);
              sample_penumbra *= 1.0 - hit_albedo.a;
            }
            origin = hit_position + shadow_dir * bake_params.bias;

            if (sample_penumbra - EPSILON <= 0.0) {
              break;
            }
          }
        }
        power = sample_penumbra;
        light_color = sample_penumbra_color;
        power_accm = 1u;
      }
      aa_power += power / f32(power_accm);
      penumbra_color += light_color / f32(power_accm);
    }
    penumbra = aa_power / f32(ray_count);
    penumbra_color = penumbra_color / f32(ray_count);
  } else { // No soft shadows and anti-aliasing (disabled via parameter).
    var position = p_position;
    var did_hit = false;
    penumbra = 0.0;
    penumbra_color = light_data.color * light_texture_color;
    for (var iter: u32 = 0u; iter < bake_params.transparency_rays; iter++) {
      var hit_albedo = vec4<f32>(1.0);
      var hit_position: vec3<f32>;
      let ret = trace_ray_closest_hit_triangle_albedo_alpha(
        position + shadow_dir * bake_params.bias,
        light_pos,
        &hit_albedo,
        &hit_position,
      );
      if (ret == RAY_MISS) {
        if (!did_hit) {
          penumbra = 1.0;
        }
        break;
      } else if (ret == RAY_FRONT || ret == RAY_BACK) {
        let contribute = ret == RAY_FRONT || !did_hit;
        if (!did_hit) {
          penumbra = 1.0;
          did_hit = true;
        }

        if (contribute) {
          penumbra_color = mix(penumbra_color, penumbra_color * hit_albedo.rgb, hit_albedo.a);
          penumbra *= 1.0 - hit_albedo.a;
        }

        position = hit_position + shadow_dir * bake_params.bias;

        if (penumbra - EPSILON <= 0.0) {
          break;
        }
      }
    }

    penumbra = clamp(penumbra, 0.0, 1.0);
  }

  *r_shadow = penumbra;
  *r_light = vec3<f32>(light_data.energy * attenuation * penumbra) * penumbra_color;
}
