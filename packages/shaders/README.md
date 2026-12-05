# @lightmapper/shaders

WGSL ports of Godot's lightmapper shaders
(`godot/modules/lightmapper_rd/*.glsl` @ `67421f36e5069e62573c44beb8dd2f8f91e065b0`).

## Conventions (binding to follow for every new kernel)

See `docs/PORTING_PLAYBOOK.md` and `docs/DESIGN.md §5` for the full contract:

- `group(0)` — the shared base set, mirroring `lm_common_inc.glsl`
  (declared once in `lm_common_inc.wgsl`):
  - `@binding(0)` `BakeParameters` uniform buffer
  - `@binding(1..6)` storage buffers (vertices, triangles, triangle indices,
    lights, seams, probes) — note: Godot numbering is preserved but the
    cluster buffers are merged into one (ADR-0005)
  - `@binding(7)` grid `texture_3d<u32>`
  - `@binding(8,9)` albedo/emission `texture_2d_array<f32>`
  - `@binding(10,11)` samplers
  - `@binding(12)` merged cluster data (indices + AABBs; the AABB-region
    start is the `cluster_aabb_offset_u32` pipeline override constant)
- `group(1)` — kernel-specific I/O, mirroring the GLSL set 1.
- `group(2)` — `Params` uniform buffer with **dynamic offset**: the
  push-constant replacement (ADR-0003). One write per dispatch, one bind group.
- One file per Godot shader *version* where practical, named `lm_*.wgsl`
  (`lm_primary.wgsl`, `lm_secondary.wgsl`, `lm_unocclude.wgsl`,
  `lm_light_probes.wgsl`, `lm_dilate.wgsl`, `lm_denoise.wgsl`,
  `lm_pack_l1.wgsl`, `lm_raster.wgsl`, `lm_blendseams_*.wgsl`).
- Shared declarations live in include snippets — `lm_common_inc.wgsl`
  (the port of Godot's `lm_common_inc.glsl`), `lm_trace_inc.wgsl`
  (`ray_hits_triangle` / `trace_ray` traversal core + its `albedo_alpha`
  shadow-ray query), `lm_params_inc.wgsl` (the compute `Params` push
  constant, group 2) and `lm_direct_light_inc.wgsl` (the direct-light
  section shared by the primary, bounce and probe kernels: PCG RNG, omni
  attenuation, Halton/Vogel disks, `trace_direct_light`). Kernels pull them
  in with `#include "name.wgsl"`, resolved **before compilation** by
  `@lightmapper/shaders` (`resolveIncludes`) and `tools/wgsl-check`
  (same-directory, include-once — the same semantics as Godot's shader
  preprocessor). PORT: WGSL has no preprocessor of its own. An include must
  stay valid on its own (`tools/wgsl-check` validates every `.wgsl`), so a
  snippet that needs `params` includes `lm_params_inc.wgsl` itself.
- Variants Godot compiles with `#define` are **pipeline override
  constants** (`override USE_SH_LIGHTMAPS: u32 = 0u;`, …, ADR-0015): the
  driver sets them in `createComputePipeline({ constants })`. Numeric, not
  `bool` — WebGPU's `constants` are numbers. A variant that adds a binding
  keeps that binding in every pipeline's interface.
- Every file starts with a provenance header (source file, version, commit,
  license) and marks deliberate deviations with `// PORT:` and preserved
  behavioral quirks with `// GODOT-QUIRK:`.

## Status

| Kernel | Godot source | Status |
|---|---|---|
| `lm_dilate.wgsl` | `lm_compute.glsl#dilate` | ✅ ported (reference example) |
| `lm_unocclude.wgsl` | `lm_compute.glsl#unocclude` | ✅ ported (M2) — ping-pong (sampled sources + write-only destinations; upstream's read_write rgba32f images are not portable) |
| `lm_primary.wgsl` | `lm_compute.glsl#primary` | ✅ ported (M3) — `USE_SH_LIGHTMAPS` / `USE_SHADOWMASK` as override constants (ADR-0015; **compiled and naga-validated, not yet executed on a GPU** — the driver support lands with M4/M5); upstream binding 1 ("will be unused") not declared; verified analytically on software WebGPU (`tools/verify-demo-remote.py --stage m3`) |
| `lm_secondary.wgsl` | `lm_compute.glsl#secondary` | ⬜ M4 |
| `lm_light_probes.wgsl` | `lm_compute.glsl#light_probes` | ⬜ M4 |
| `lm_pack_l1.wgsl` | `lm_compute.glsl#pack_coeffs` | ⬜ M5 |
| `lm_denoise.wgsl` | `lm_compute.glsl#denoise` (JNLM) | ⬜ M5 |
| `lm_raster.wgsl` (split pass A/B + edge expansion) | `lm_raster.glsl` | ✅ ported (M2) — flips clip-space Y (Vulkan Y-down → WebGPU Y-up) |
| `lm_blendseams_lines.wgsl` | `lm_blendseams.glsl#lines` | ⬜ M5 |
| `lm_blendseams_triangles.wgsl` | `lm_blendseams.glsl#triangles` | ⬜ M5 |
| `lm_common_inc.wgsl` (shared) | `lm_common_inc.glsl` | ✅ ported (M2) |
| `lm_trace_inc.wgsl` (shared) | `lm_compute.glsl` traversal core | ✅ ported (M2; `trace_ray_closest_hit_triangle_albedo_alpha` added in M3) |
| `lm_params_inc.wgsl` (shared) | `lm_compute.glsl` push constant | ✅ ported (M3) |
| `lm_direct_light_inc.wgsl` (shared) | `lm_compute.glsl#(direct light)` | ✅ ported (M3) — area-light branch omitted (post-M6) |

All files are validated by `tools/wgsl-check` (naga) in CI
(`npm run check:shaders` locally if you have Rust installed).

Several `GODOT-QUIRK` markers in the M3 kernels describe upstream *defects*
that the port reproduces on purpose (no direct shadows on down-facing
normals, soft shadows tracing only half their rays, a NaN for ray counts
below 32, light leaks at occluder silhouettes). They are listed with
evidence in `docs/PORTING_PLAYBOOK.md §9`; changing one needs an ADR.

Before asking for visual verification of a raster stage, run
`python3 tools/verify-demo-remote.py` (see `docs/PORTING_PLAYBOOK.md §7`):
naga only proves a kernel *parses*, and WebGPU validation errors never throw.
