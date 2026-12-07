// lm_blendseams_lines.wgsl — WebGPU port of Godot's lightmapper seam-blending
// shader, version `lines` (MODE_LINES): the line-list pass that pulls the
// light of one side of a seam onto the other. Every seam is two vertices per
// edge: the rasterized position is one edge of the seam (plus the driver's
// `uv_offset`), the interpolated "uv" is the matching point of the OTHER
// edge — so each fragment of edge A is blended (alpha = `blend`) with the
// bilinearly filtered light of the corresponding point of edge B.
//
// Provenance: godot/modules/lightmapper_rd/lm_blendseams.glsl @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — vertex +
// fragment stages of the `lines` version, verbatim.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl): vertices (1), seams (5)
//             in the vertex stage; linear_sampler (10) in the fragment stage.
//   group 1 — kernel I/O:
//     binding 0: src_color_tex — texture_2d_array<f32> (light_accum_tex2,
//                  the copy taken before the pass)
//   group 2 — RasterSeamsParams uniform buffer (dynamic offset, ADR-0003):
//             the push constant of lm_blendseams.glsl (32 bytes, std430).
//
// Drawn twice per atlas layer by the driver (stages/blendseams.ts): once on
// the seams themselves, then eight more times shifted by one texel — always
// under the depth mask the `triangles` version leaves behind, so a fragment
// is never blended twice and chart interiors stay untouched.
//
// PORT: clip-space Y is flipped at the end of the vertex stage, exactly as
// in lm_raster.wgsl (Vulkan's clip-space Y points down, WebGPU's points up;
// without the flip every line would land on the mirrored texel).
//
// PORT: `bool debug` of the push constant is a u32 here — WGSL has no bool
// in uniform buffers (docs/DESIGN.md §4.9).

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
  let seam_idx = params.base_index + vertex_index / 4u;
  let seam_subidx = vertex_index % 4u;

  var src_idx: u32;
  var dst_idx: u32;

  if (seam_subidx == 0u) {
    src_idx = seams[seam_idx].b.x;
    dst_idx = seams[seam_idx].a.x;
  } else if (seam_subidx == 1u) {
    src_idx = seams[seam_idx].b.y;
    dst_idx = seams[seam_idx].a.y;
  } else if (seam_subidx == 2u) {
    src_idx = seams[seam_idx].a.x;
    dst_idx = seams[seam_idx].b.x;
  } else {
    // GLSL: `else if (seam_subidx == 3u)` — the last case of a % 4 remainder.
    src_idx = seams[seam_idx].a.y;
    dst_idx = seams[seam_idx].b.y;
  }

  let src_uv = vertices[src_idx].uv;
  let dst_uv = vertices[dst_idx].uv + params.uv_offset;

  var out: VsOut;
  out.uv_interp = vec3<f32>(src_uv, f32(params.slice));
  // PORT: Vulkan clip-space Y points DOWN (framebuffer row 0 is clip y = -1),
  // WebGPU's points UP. Flip Y so the lines land on the texels the compute
  // kernels address (lm_raster.wgsl does the same for the G-buffer).
  let clip = dst_uv * 2.0 - vec2<f32>(1.0);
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
    return FsOut(vec4<f32>(1.0, 1.0, 0.0, 1.0));
  }
  // PORT: GLSL samples the layer from the interpolated `uv_interp.z`. WGSL
  // wants an integer array index, and truncating a float that every vertex
  // of the draw set to the same value could round below it — so the layer is
  // read where the vertex stage got it: `params.slice` (the same number).
  let src_color = textureSampleLevel(src_color_tex, linear_sampler, in.uv_interp.xy, i32(params.slice), 0.0);
  return FsOut(vec4<f32>(src_color.rgb, params.blend)); //mix
}
