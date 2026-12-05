// lm_params_inc.wgsl — the per-dispatch `Params` struct every *compute*
// kernel of Godot's lightmapper receives as its push constant
// (lm_compute.glsl `layout(push_constant, std430) uniform Params`).
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026).
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// PORT (ADR-0003): WebGPU has no push constants, so the struct is a uniform
// buffer at group 2 binding 0 bound with a dynamic offset out of the
// driver's 256 B-aligned ring buffer — one write per dispatch. The 32-byte
// layout is byte-identical to the GLSL (docs/DESIGN.md §4.6; the TS writer
// `writeParams` is offset-pinned by tests).
//
// Include snippets must stay valid standalone (`tools/wgsl-check` validates
// every .wgsl file on its own), which is why shared declarations that
// reference `params` live in their own include instead of a kernel file.
// The M2 kernels (lm_unocclude, lm_dilate) still carry their own identical
// copy of this declaration; new kernels include this file instead.

struct Params {
  atlas_slice: u32,
  ray_count: u32,
  ray_from: u32,
  ray_to: u32,

  region_ofs: vec2<i32>,
  probe_count: u32,
  denoiser_range: u32,
}

@group(2) @binding(0) var<uniform> params: Params;
