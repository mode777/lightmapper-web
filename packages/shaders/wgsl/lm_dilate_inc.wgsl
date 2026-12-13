// lm_dilate_inc.wgsl — the body of Godot's lightmapper "dilate" kernel
// (MODE_DILATE): the neighbor search that fills padding texels. WGSL binds
// the storage format into a binding's type, and upstream runs this one kernel
// on two different textures — the rgba16f lightmaps and the rgba8 shadowmasks
// — so the search lives here once and the two kernel modules only differ in
// their `dest_light` format (DESIGN §5, ADR-0019):
//   lm_dilate.wgsl            — dest_light: rgba16float (the lightmaps)
//   lm_dilate_shadowmask.wgsl — dest_light: rgba8unorm (the shadowmasks)
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version `dilate`
// (MODE_DILATE) @ 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) —
// the `directions` table and the search loops of the MODE_DILATE block.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// No bindings of its own: `source_light` (the kernel modules' binding 1) is
// a function parameter; `bake_params` comes from the shared base set
// (lm_common_inc.wgsl).

#include "lm_common_inc.wgsl"

// Module-scope var (not const) so runtime indexing is portable across WGSL
// implementations.
var<private> directions = array<vec2<i32>, 8>(
  vec2<i32>(-1, 0),
  vec2<i32>(0, 1),
  vec2<i32>(1, 0),
  vec2<i32>(0, -1),
  vec2<i32>(-1, -1),
  vec2<i32>(-1, 1),
  vec2<i32>(1, -1),
  vec2<i32>(1, 1),
);

/**
 * The MODE_DILATE search for one texel of one atlas layer: the color to
 * store — starting from the texel's own, then the *first* lit neighbor
 * (alpha > 0.5) in the 8-direction order at the smallest radius that has
 * one, up to `4 * supersampling_factor` texels out.
 *
 * Purpose: fill padding texels of each lightmap atlas slice by copying the
 * nearest lit texel (alpha > 0.5) within `4 * supersampling_factor` texels.
 *
 * GODOT-QUIRK: the original nests an early `break` out of two loops. The
 * `done` flag reproduces the exact traversal order: per radius, scan the 8
 * directions and take the *first* lit neighbor — even if the center texel
 * itself is already lit (a lit center can still be overwritten by the
 * radius-1 scan before the outer break triggers). In a lit region that
 * replaces every texel by its left neighbor's color — the final lightmap is
 * the baked one shifted by one texel (docs/PORTING_PLAYBOOK.md §9.11).
 */
fn dilate_texel(source_light: texture_2d_array<f32>, atlas_pos: vec2<i32>, slice: i32) -> vec4<f32> {
  let dims = vec2<i32>(textureDimensions(source_light));
  let max_radius = i32(4.0 * bake_params.supersampling_factor);

  var texel_color = textureLoad(source_light, atlas_pos, slice, 0);

  var done = false;
  for (var radius = 1; radius <= max_radius; radius++) {
    if (done) {
      break;
    }
    for (var i = 0; i < 8; i++) {
      if (done) {
        break;
      }
      let sample_pos = atlas_pos + directions[i] * radius;
      // Texture bounds check for robustness.
      if (sample_pos.x < 0 || sample_pos.y < 0 || sample_pos.x >= dims.x || sample_pos.y >= dims.y) {
        continue;
      }
      let neighbor_color = textureLoad(source_light, sample_pos, slice, 0);
      if (neighbor_color.a > 0.5) {
        texel_color = neighbor_color;
        done = true;
      }
    }

    if (texel_color.a > 0.5) {
      done = true;
    }
  }

  return texel_color;
}
