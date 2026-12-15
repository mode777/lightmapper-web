// viewer.wgsl — the M6 demo's result viewer: draws a scene the way its bake
// is meant to be consumed (docs/DESIGN.md §6, "Outputs").
//
// Not a port. Static meshes are lit by the finished lightmap (sampled
// bilinearly per fragment at each surface's UV2 mapped into its atlas
// rect); a dynamic object is lit by the scene's light probes, evaluating
// the baked L2 spherical harmonics with the renderer's own math and
// constants (scene_forward_clustered.glsl's `lightmap_captures` block — the
// same formula as `probeIrradiance` in core/scene/probe-sh.ts); the probe
// markers are drawn unlit through the same pipeline.
//
// Front faces are clockwise (ADR-0014), as the bake's meshes are wound; a
// right-handed Y-up projection puts them clockwise in framebuffer
// coordinates, so the pipelines set frontFace 'cw' and cull back faces.

struct View {
  view_proj: mat4x4<f32>,
  eye: vec4<f32>, // xyz eye position, w display exposure
  misc: vec4<f32>, // x = unused (reserved)
};

struct Draw {
  model: mat4x4<f32>, // identity for static meshes (their vertices are world-space)
  base_color: vec4<f32>, // linear rgb; a = opacity
  emission: vec4<f32>, // linear rgb × energy
  uv_rect: vec4<f32>, // lightmap UV scale.xy, offset.zw
  params: vec4<f32>, // x = atlas slice, y = flags, z/w reserved
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var lightmap: texture_2d_array<f32>;
@group(0) @binding(2) var lightmap_sampler: sampler;
@group(1) @binding(0) var<uniform> draw: Draw;
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var albedo_sampler: sampler;

const FLAG_DYNAMIC: u32 = 1u;
const FLAG_UNLIT: u32 = 2u;

// The renderer's diffuse SH weights (scene_forward_clustered.glsl `c[5]`).
const SH_C0: f32 = 0.886227;
const SH_C1: f32 = 1.023327;
const SH_C2: f32 = 0.858086;
const SH_C3: f32 = 0.247708;
const SH_C4: f32 = 0.429043;

// Each basis function's normalization times its cosine-lobe convolution
// factor: the ambient radiance of a white diffuse surface facing `n`.
fn probe_irradiance(sh: array<vec3<f32>, 9>, n: vec3<f32>) -> vec3<f32> {
  return SH_C0 * sh[0]
    + SH_C1 * sh[1] * n.y
    + SH_C1 * sh[2] * n.z
    + SH_C1 * sh[3] * n.x
    + SH_C2 * (sh[4] * n.x * n.y + sh[5] * n.y * n.z + sh[7] * n.x * n.z)
    + SH_C3 * sh[6] * (3.0 * n.z * n.z - 1.0)
    + SH_C4 * sh[8] * (n.x * n.x - n.y * n.y);
}

// Display tone map: the previews' 1 − e^(−x·exposure), then the sRGB transfer
// curve (the target is a plain rgba8unorm / bgra8unorm canvas, not an *-srgb one).
fn tone_map(linear: vec3<f32>, exposure: f32) -> vec3<f32> {
  let mapped = max(vec3<f32>(0.0), 1.0 - exp(-max(linear, vec3<f32>(0.0)) * exposure));
  let lo = mapped * 12.92;
  let hi = 1.055 * pow(mapped, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, mapped <= vec3<f32>(0.0031308));
}

/* ------------------------------------------------------------------ */
/* Static meshes: lit by the finished lightmap                         */
/* ------------------------------------------------------------------ */

struct StaticIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) uv2: vec2<f32>,
};

struct StaticOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) uv2: vec2<f32>,
  @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_static(in: StaticIn) -> StaticOut {
  var out: StaticOut;
  let world = draw.model * vec4<f32>(in.position, 1.0);
  out.clip = view.view_proj * world;
  out.uv = in.uv;
  out.uv2 = in.uv2 * draw.uv_rect.xy + draw.uv_rect.zw;
  out.world_pos = world.xyz;
  return out;
}

@fragment
fn fs_static(in: StaticOut) -> @location(0) vec4<f32> {
  let albedo = textureSample(albedo_tex, albedo_sampler, in.uv).rgb * draw.base_color.rgb;
  let slice = i32(draw.params.x);
  let light = textureSample(lightmap, lightmap_sampler, in.uv2, slice).rgb;
  var color = albedo * light + draw.emission.rgb;
  if ((u32(draw.params.y) & FLAG_UNLIT) != 0u) {
    color = albedo;
  }
  return vec4<f32>(tone_map(color, view.eye.w), 1.0);
}

/* ------------------------------------------------------------------ */
/* Dynamic objects: lit by the light probes, per vertex                */
/* ------------------------------------------------------------------ */

struct DynamicIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) sh0: vec3<f32>,
  @location(3) sh1: vec3<f32>,
  @location(4) sh2: vec3<f32>,
  @location(5) sh3: vec3<f32>,
  @location(6) sh4: vec3<f32>,
  @location(7) sh5: vec3<f32>,
  @location(8) sh6: vec3<f32>,
  @location(9) sh7: vec3<f32>,
  @location(10) sh8: vec3<f32>,
};

struct DynamicOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) ambient: vec3<f32>,
  @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_dynamic(in: DynamicIn) -> DynamicOut {
  var out: DynamicOut;
  let world = draw.model * vec4<f32>(in.position, 1.0);
  out.clip = view.view_proj * world;
  // The model matrix is rigid + uniform scale for the demo's dynamic meshes,
  // so rotating the normal by it keeps it a unit vector.
  let n = normalize((draw.model * vec4<f32>(in.normal, 0.0)).xyz);
  let sh = array<vec3<f32>, 9>(in.sh0, in.sh1, in.sh2, in.sh3, in.sh4, in.sh5, in.sh6, in.sh7, in.sh8);
  out.ambient = probe_irradiance(sh, n);
  out.world_pos = world.xyz;
  return out;
}

@fragment
fn fs_dynamic(in: DynamicOut) -> @location(0) vec4<f32> {
  let albedo = draw.base_color.rgb;
  var color = albedo * in.ambient + draw.emission.rgb;
  if ((u32(draw.params.y) & FLAG_UNLIT) != 0u) {
    // Probe markers: the base color is the probe's own color.
    color = albedo;
  }
  return vec4<f32>(tone_map(color, view.eye.w), 1.0);
}
