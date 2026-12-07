// lm_blendseams_triangles.wgsl — WebGPU port of Godot's lightmapper
// seam-blending shader, version `triangles` (MODE_TRIANGLES): the depth-only
// re-draw of the scene in UV2 space between the two line passes. The driver
// sets `blend` to 0 for it, so nothing visible is written — the pass exists
// for its depth: with depth compare LESS and the lines at the same clip z,
// it masks every texel a chart covers, and the shifted seam lines that
// follow can only land outside the charts ("use triangles to mask the
// interior" / "do not draw them, just fill the z-buffer so its used as a
// mask").
//
// Provenance: godot/modules/lightmapper_rd/lm_blendseams.glsl @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — vertex +
// fragment stages of the `triangles` version, verbatim.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl): vertices (1), triangles
//             (2) in the vertex stage; linear_sampler (10) in the fragment
//             stage (reached only with `debug` off).
//   group 1 — kernel I/O:
//     binding 0: src_color_tex — texture_2d_array<f32> (light_accum_tex2)
//   group 2 — RasterSeamsParams uniform buffer (dynamic offset, ADR-0003)
//
// GODOT-QUIRK: the driver does not set `uv_offset` for this pass — the push
// constant keeps the half-pixel offset (−0.5/atlas) of the first line draw,
// so the mask is rasterized exactly like the G-buffer's fill pass (stages/
// blendseams.ts says the same about the schedule).
//
// PORT: clip-space Y is flipped at the end of the vertex stage, exactly as
// in lm_raster.wgsl. PORT: `bool debug` is a u32 (docs/DESIGN.md §4.9).

#include "lm_common_inc.wgsl"

// Mirrors the GLSL push-constant `Params` of lm_blendseams.glsl (32 bytes,
// std430 — byte-identical to C++ `RasterSeamsPushConstant`).
struct RasterSeamsParams {
  base_index: u32,
  slice: u32,
  uv_offset: vec2<f32>,
  debug_: u32, // GLSL: bool debug
  blend: f32,
  pad_: vec2<u32>, // GLSL: uint pad[2]
}

@group(2) @binding(0) var<uniform> params: RasterSeamsParams;

struct VsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv_interp: vec3<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
  let triangle_idx = params.base_index + vertex_index / 3u;
  let triangle_subidx = vertex_index % 3u;

  var uv: vec2<f32>;
  if (triangle_subidx == 0u) {
    uv = vertices[triangles[triangle_idx].indices.x].uv;
  } else if (triangle_subidx == 1u) {
    uv = vertices[triangles[triangle_idx].indices.y].uv;
  } else {
    uv = vertices[triangles[triangle_idx].indices.z].uv;
  }

  var out: VsOut;
  out.uv_interp = vec3<f32>(uv, f32(params.slice));
  // PORT: Vulkan clip-space Y points DOWN, WebGPU's points UP (lm_raster.wgsl).
  let clip = (uv + params.uv_offset) * 2.0 - vec2<f32>(1.0);
  out.position = vec4<f32>(clip.x, -clip.y, 0.0001, 1.0);
  return out;
}

@group(1) @binding(0) var src_color_tex: texture_2d_array<f32>;

struct FsOut {
  @location(0) dst_color: vec4<f32>,
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
  if (params.debug_ != 0u) {
    return FsOut(vec4<f32>(1.0, 0.0, 1.0, 1.0));
  }
  // PORT: GLSL samples the layer from the interpolated `uv_interp.z`. WGSL
  // wants an integer array index, and truncating a float that every vertex
  // of the draw set to the same value could round below it — so the layer is
  // read where the vertex stage got it: `params.slice` (the same number).
  let src_color = textureSampleLevel(src_color_tex, linear_sampler, in.uv_interp.xy, i32(params.slice), 0.0);
  return FsOut(vec4<f32>(src_color.rgb, params.blend)); //mix
}
