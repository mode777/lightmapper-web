// lm_denoise_inc.wgsl — the body of Godot's lightmapper "denoise" kernel
// (MODE_DENOISE): the JNLM (Joint Non-local means) denoiser. WGSL binds the
// storage format into a binding's type, and upstream runs this one kernel on
// two different textures — the rgba16f lightmaps and the rgba8 shadowmasks —
// so the filter lives here once and the two kernel modules only differ in
// their `dest_light` format (DESIGN §5, ADR-0019):
//   lm_denoise.wgsl            — dest_light: rgba16float (the lightmaps)
//   lm_denoise_shadowmask.wgsl — dest_light: rgba8unorm (the shadowmasks)
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `denoise` (MODE_DENOISE) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0
// (Nov 20, 2026) — the set-1 bindings the denoise adds (2, 3, 4) and the
// MODE_DENOISE block of main(), MIT attribution block included (ADR-0010).
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5) — the part the denoise adds to the
// dilate/pack set (dest_light at 0 and source_light at 1 are the kernel
// modules' own; the kernel passes `source_light` to `denoise_texel`):
//   group 1:
//     binding 2: source_normal   — texture_2d_array<f32> (rgba16float)
//     binding 3: unocclude_mask  — texture_2d_array<f32> (rgba32float)
//     binding 4: denoise_params  — DenoiseParams uniform (32 bytes)
//   group 0 — shared base set (lm_common_inc.wgsl): albedo_tex (binding 8)
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)

#include "lm_common_inc.wgsl"
#include "lm_params_inc.wgsl"

// Mirrors the GLSL `DenoiseParams` uniform block (std140, 32 bytes —
// docs/DESIGN.md §4.7; the TS writer `writeDenoiseParams` is pinned by tests).
struct DenoiseParams {
  spatial_bandwidth: f32,
  light_bandwidth: f32,
  albedo_bandwidth: f32,
  normal_bandwidth: f32,
  half_search_window: i32,
  filter_strength: f32,
  slice_count: u32,
  pad_: u32, // GLSL: pad
}

@group(1) @binding(2) var source_normal: texture_2d_array<f32>;
@group(1) @binding(3) var unocclude_mask: texture_2d_array<f32>;
@group(1) @binding(4) var<uniform> denoise_params: DenoiseParams;

// Joint Non-local means (JNLM) denoiser.
//
// Based on YoctoImageDenoiser's JNLM implementation with corrections from "Nonlinearly Weighted First-order Regression for Denoising Monte Carlo Renderings".
//
// <https://github.com/ManuelPrandini/YoctoImageDenoiser/blob/06e19489dd64e47792acffde536393802ba48607/libs/yocto_extension/yocto_extension.cpp#L207>
// <https://benedikt-bitterli.me/nfor/nfor.pdf>
//
// MIT License
//
// Copyright (c) 2020 ManuelPrandini
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Most of the constants below have been hand-picked to fit the common scenarios lightmaps
// are generated with, but they can be altered freely to experiment and achieve better results.

// Half the size of the patch window around each pixel that is weighted to compute the denoised pixel.
// A value of 1 represents a 3x3 window, a value of 2 a 5x5 window, etc.
const HALF_PATCH_WINDOW: i32 = 3;

// Formula constants.
const PATCH_WINDOW_DIMENSION: i32 = (HALF_PATCH_WINDOW * 2 + 1);
const PATCH_WINDOW_DIMENSION_SQUARE: i32 = (PATCH_WINDOW_DIMENSION * PATCH_WINDOW_DIMENSION);
const EPSILON: f32 = 1e-6;

/**
 * The MODE_DENOISE body for one atlas texel and one lightmap layer:
 * returns the denoised rgb. `input_light` is the texel as stored in
 * `source_light` at `lightmap_slice` (the kernel keeps its alpha).
 * `slice_base` is the layer the patch distances are taken from — always
 * L0 of the slice (see `is_directional`).
 */
fn denoise_texel(
  source_light: texture_2d_array<f32>,
  atlas_pos: vec2<i32>,
  lightmap_slice: i32,
  slice_base: i32,
  is_directional: bool,
  input_light: vec4<f32>,
) -> vec3<f32> {
  // Half the size of the search window around each pixel that is denoised and weighted to compute the denoised pixel.
  let HALF_SEARCH_WINDOW = denoise_params.half_search_window;

  // For all of the following sigma values, smaller values will give less weight to pixels that have a bigger distance
  // in the feature being evaluated. Therefore, smaller values are likely to cause more noise to appear, but will also
  // cause less features to be erased in the process.

  // Controls how much the spatial distance of the pixels influences the denoising weight.
  let SIGMA_SPATIAL = denoise_params.spatial_bandwidth;

  // Controls how much the light color distance of the pixels influences the denoising weight.
  let SIGMA_LIGHT = denoise_params.light_bandwidth;

  // Controls how much the albedo color distance of the pixels influences the denoising weight.
  let SIGMA_ALBEDO = denoise_params.albedo_bandwidth;

  // Controls how much the normal vector distance of the pixels influences the denoising weight.
  let SIGMA_NORMAL = denoise_params.normal_bandwidth;

  // Strength of the filter. The original paper recommends values around 10 to 15 times the Sigma parameter.
  let FILTER_VALUE = denoise_params.filter_strength * SIGMA_LIGHT;

  let TWO_SIGMA_SPATIAL_SQUARE = 2.0 * SIGMA_SPATIAL * SIGMA_SPATIAL;
  let TWO_SIGMA_LIGHT_SQUARE = 2.0 * SIGMA_LIGHT * SIGMA_LIGHT;
  let TWO_SIGMA_ALBEDO_SQUARE = 2.0 * SIGMA_ALBEDO * SIGMA_ALBEDO;
  let TWO_SIGMA_NORMAL_SQUARE = 2.0 * SIGMA_NORMAL * SIGMA_NORMAL;
  let FILTER_SQUARE_TWO_SIGMA_LIGHT_SQUARE = FILTER_VALUE * FILTER_VALUE * TWO_SIGMA_LIGHT_SQUARE;

  let albedo_slice = i32(params.atlas_slice);
  let input_albedo = textureLoad(albedo_tex, atlas_pos, albedo_slice, 0).rgb;
  let input_normal = textureLoad(source_normal, atlas_pos, albedo_slice, 0).xyz;
  if (length(input_normal) > EPSILON) {
    // Compute the denoised pixel if the normal is valid.
    var denoised_rgb = vec3<f32>(0.0);
    var sum_weights = 0.0;
    let input_rgb = input_light.rgb;
    for (var search_y = -HALF_SEARCH_WINDOW; search_y <= HALF_SEARCH_WINDOW; search_y++) {
      for (var search_x = -HALF_SEARCH_WINDOW; search_x <= HALF_SEARCH_WINDOW; search_x++) {
        let search_pos = atlas_pos + vec2<i32>(search_x, search_y);
        let search_rgb = textureLoad(source_light, search_pos, lightmap_slice, 0).rgb;
        let search_albedo = textureLoad(albedo_tex, search_pos, albedo_slice, 0).rgb;
        let search_normal = textureLoad(source_normal, search_pos, albedo_slice, 0).xyz;
        let search_occlusion = textureLoad(unocclude_mask, search_pos, albedo_slice, 0).r;
        var patch_square_dist = 0.0;
        for (var offset_y = -HALF_PATCH_WINDOW; offset_y <= HALF_PATCH_WINDOW; offset_y++) {
          for (var offset_x = -HALF_PATCH_WINDOW; offset_x <= HALF_PATCH_WINDOW; offset_x++) {
            let offset_input_pos = atlas_pos + vec2<i32>(offset_x, offset_y);
            let offset_search_pos = search_pos + vec2<i32>(offset_x, offset_y);
            let offset_input_rgb = textureLoad(source_light, offset_input_pos, slice_base, 0).rgb;
            let offset_search_rgb = textureLoad(source_light, offset_search_pos, slice_base, 0).rgb;
            var offset_delta_rgb = offset_input_rgb - offset_search_rgb;

            if (is_directional) {
              // Since L0 data is 1/4 the value of a regular lightmap,
              // we have to multiply it by 4.
              offset_delta_rgb *= 4.0;
            }

            patch_square_dist += dot(offset_delta_rgb, offset_delta_rgb) - TWO_SIGMA_LIGHT_SQUARE;
          }
        }

        // GLSL `max(0.0f, x / (3.0f * PATCH_WINDOW_DIMENSION_SQUARE))` — the
        // int constant converted to float.
        patch_square_dist = max(0.0, patch_square_dist / (3.0 * f32(PATCH_WINDOW_DIMENSION_SQUARE)));

        var weight = 1.0;

        // Ignore weight if search position is out of bounds.
        // GLSL `step(0, search_pos.x) * step(search_pos.x, bake_params.atlas_size.x - 1)`
        // — int arguments converted to float.
        weight *= step(0.0, f32(search_pos.x)) * step(f32(search_pos.x), f32(bake_params.atlas_size.x - 1));
        weight *= step(0.0, f32(search_pos.y)) * step(f32(search_pos.y), f32(bake_params.atlas_size.y - 1));

        // Ignore weight if normal is zero length.
        weight *= step(EPSILON, length(search_normal));

        // Weight with pixel distance.
        let pixel_delta = vec2<f32>(f32(search_x), f32(search_y));
        let pixel_square_dist = dot(pixel_delta, pixel_delta);
        weight *= exp(-pixel_square_dist / TWO_SIGMA_SPATIAL_SQUARE);

        // Weight with patch.
        weight *= exp(-patch_square_dist / FILTER_SQUARE_TWO_SIGMA_LIGHT_SQUARE);

        // Weight with albedo.
        let albedo_delta = input_albedo - search_albedo;
        let albedo_square_dist = dot(albedo_delta, albedo_delta);
        weight *= exp(-albedo_square_dist / TWO_SIGMA_ALBEDO_SQUARE);

        // Weight with normal.
        let normal_delta = input_normal - search_normal;
        let normal_square_dist = dot(normal_delta, normal_delta);
        weight *= exp(-normal_square_dist / TWO_SIGMA_NORMAL_SQUARE);

        // Weight with occlusion.
        weight *= 1.0 - search_occlusion;

        denoised_rgb += weight * search_rgb;
        sum_weights += weight;
      }
    }

    // Avoid division by zero if no weights were accumulated.
    return select(input_rgb, denoised_rgb / sum_weights, sum_weights > EPSILON);
  }
  // Ignore pixels where the normal is empty, just copy the light color.
  return input_light.rgb;
}
