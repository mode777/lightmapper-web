// lm_light_probes.wgsl — WebGPU port of Godot's lightmapper "light_probes"
// kernel (MODE_LIGHT_PROBES): the light-probe pass. One invocation per
// probe casts the path chunk [params.ray_from, params.ray_to) of uniformly
// distributed rays from the probe position (lm_indirect_light_inc.wgsl:
// `trace_indirect_light`) and projects their light onto the SH basis up to
// L2 — accumulated across the dispatches of a probe bake in the probe
// buffer itself.
//
// Provenance: godot/modules/lightmapper_rd/lm_compute.glsl, version
// `light_probes` (MODE_LIGHT_PROBES) @
// 67421f36e5069e62573c44beb8dd2f8f91e065b0 (Nov 20, 2026) — the local-size
// declaration, its set-1 bindings, main()'s probe-index bounds check and the
// MODE_LIGHT_PROBES block.
// License: MIT — Godot Engine contributors. See NOTICE.md.
//
// Binding map (docs/DESIGN.md §5):
//   group 0 — shared base set (lm_common_inc.wgsl; the probe positions are
//             binding 6)
//   group 1 — kernel I/O:
//     binding 0: light_probes  — storage buffer, array<vec4<f32>>,
//                                read_write: 9 coefficients per probe
//                                (rgb + unused alpha), 144 B per probe.
//                                Read-modify-write across dispatches: this
//                                is the port's one read_write buffer, and
//                                with the base set's seven it fills WebGPU's
//                                core guarantee of 8 storage buffers per
//                                stage exactly (ADR-0005).
//     binding 1: source_light  — texture_2d_array<f32>, declared by
//                                lm_indirect_light_inc.wgsl (the same
//                                binding number in lm_secondary.wgsl).
//     binding 2: environment   — texture_2d<f32> (rgba16float, ADR-0006)
//     binding 6: area_light_atlas — post-M6, not declared.
//   group 2 — per-dispatch Params (push-constant replacement, ADR-0003;
//             lm_params_inc.wgsl)
//
// Cross-dispatch accumulation: each ray-chunk dispatch adds its sum to the
// coefficients the previous chunks left in the buffer (`ray_from > 0`), and
// the final chunk (`ray_to == ray_count`) scales the total by
// `4 / ray_count`. The driver therefore submits one chunk at a time and
// waits for the GPU between them (ADR-0009) — upstream does the same
// (`submit()` + `sync()` per chunk).
//
// The buffer must start zeroed: WebGPU zeroes storage buffers on creation,
// which is what Godot relies on too (`storage_buffer_create` without data).
//
// `USE_LIGHT_TEXTURE_FOR_BOUNCES` comes from lm_indirect_light_inc.wgsl as a
// pipeline override constant (ADR-0015).

#include "lm_common_inc.wgsl"
#include "lm_trace_inc.wgsl"
#include "lm_params_inc.wgsl"
#include "lm_direct_light_inc.wgsl"
#include "lm_indirect_light_inc.wgsl"

@group(1) @binding(0) var<storage, read_write> light_probes: array<vec4<f32>>;
@group(1) @binding(2) var environment: texture_2d<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Check if invocation is out of bounds.
  // GLSL: int probe_index = int(gl_GlobalInvocationID.x);
  //       if (probe_index >= params.probe_count) — int vs uint, compared as
  //       uint; probe counts are far below 2^31 either way.
  let probe_index = gid.x;
  if (probe_index >= params.probe_count) {
    return;
  }

  let position = probe_positions[probe_index].xyz;

  // Runtime-indexed below → var, not const (same as lm_primary.wgsl).
  var probe_sh_accum = array<vec4<f32>, 9>(
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
  );

  // GLSL: random_seed(ivec3(params.ray_from, probe_index, 49502741)).
  var noise = random_seed(vec3<i32>(bitcast<i32>(params.ray_from), i32(probe_index), 49502741 /* some prime */));
  for (var i: u32 = params.ray_from; i < params.ray_to; i++) {
    let ray_dir = generate_sphere_uniform_direction(&noise);
    // The probe integrates the whole sphere of directions, so it has no
    // "texel": p_texel_size is 0.0 (only the traced-lights variant of the
    // hard-shadow branch would read it — and it does not).
    let light = trace_indirect_light(position, ray_dir, &noise, 0.0, environment);

    var c = array<f32, 9>(
      0.282095, //l0
      0.488603 * ray_dir.y, //l1n1
      0.488603 * ray_dir.z, //l1n0
      0.488603 * ray_dir.x, //l1p1
      1.092548 * ray_dir.x * ray_dir.y, //l2n2
      1.092548 * ray_dir.y * ray_dir.z, //l2n1
      0.315392 * (3.0 * ray_dir.z * ray_dir.z - 1.0), //l20
      1.092548 * ray_dir.x * ray_dir.z, //l2p1
      0.546274 * (ray_dir.x * ray_dir.x - ray_dir.y * ray_dir.y) //l2p2
    );

    for (var j: u32 = 0u; j < 9u; j++) {
      // GLSL `probe_sh_accum[j].rgb += …` — WGSL has no swizzle assignment.
      probe_sh_accum[j] = vec4<f32>(probe_sh_accum[j].rgb + light * c[j], probe_sh_accum[j].a);
    }
  }

  if (params.ray_from > 0u) {
    for (var j: u32 = 0u; j < 9u; j++) { //accum from existing
      probe_sh_accum[j] += light_probes[probe_index * 9u + j];
    }
  }

  if (params.ray_to == params.ray_count) {
    for (var j: u32 = 0u; j < 9u; j++) { //accum from existing
      // 4 / ray_count: the mean over the sphere's rays, times 4 — the
      // Monte-Carlo estimate of the SH projection ∫ L(ω) Y_lm(ω) dω for
      // uniformly distributed directions (4π solid angle · 1/4π · 1/N …).
      // GODOT-QUIRK: the scale is applied on the FINAL CHUNK ONLY, by
      // testing `ray_to == ray_count`; a last chunk that fell short of
      // ray_count would leave the probe unscaled. With the driver's
      // chunking (ray_to = min((k + 1) * rays, ray_count)) it never does.
      probe_sh_accum[j] *= 4.0 / f32(params.ray_count);
    }
  }

  for (var j: u32 = 0u; j < 9u; j++) { //accum from existing
    light_probes[probe_index * 9u + j] = probe_sh_accum[j];
  }
}
