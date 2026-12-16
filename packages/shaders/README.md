# @lightmapper/shaders

WGSL ports of Godot's lightmapper shaders
(`godot/modules/lightmapper_rd/*.glsl` @ `67421f36e5069e62573c44beb8dd2f8f91e065b0`),
exported as ready-to-compile source strings.

## Install & usage

```sh
npm install @lightmapper/shaders
```

```ts
import { lmPrimary, resolveIncludes } from '@lightmapper/shaders';

const code = resolveIncludes(lmPrimary); // inlines #include "*.wgsl" once, Godot preprocessor style
const module = device.createShaderModule({ code });
```

Each kernel is exported as a resolved WGSL source string (`lmRaster`,
`lmUnocclude`, `lmPrimary`, `lmSecondary`, `lmLightProbes`, `lmPackL1`,
`lmDenoise`, `lmDenoiseShadowmask`, `lmDilate`, `lmDilateShadowmask`,
`lmBlendSeamsLines`, `lmBlendSeamsTriangles`), alongside the raw shared
snippets (`lmCommonInc`, `lmTraceInc`, `lmParamsInc`, `lmDirectLightInc`,
`lmIndirectLightInc`, `lmDilateInc`, `lmDenoiseInc`) and `resolveIncludes`.
Usually you do not compile these yourself — `@lightmapper/core` bundles and
drives them — but they are published for custom pipelines and inspection.
The package is ESM-only, dependency-free, and works in any browser/Node
environment.

Full contract and upstream decisions:
[`docs/DESIGN.md`](https://github.com/mode777/lightmapper-web/blob/main/docs/DESIGN.md),
[`docs/PORTING_PLAYBOOK.md`](https://github.com/mode777/lightmapper-web/blob/main/docs/PORTING_PLAYBOOK.md).

## Conventions (binding to follow for every new kernel)

See `docs/PORTING_PLAYBOOK.md` and `docs/DESIGN.md §5` for the full contract (in the [repository](https://github.com/mode777/lightmapper-web/blob/main/docs)).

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
- WGSL binds a storage texture's format into the binding's type. Where
  Godot runs one kernel over textures of two formats (the denoise and the
  dilate, over rgba16f lightmaps and rgba8 shadowmasks), the body lives in
  an include and each format gets a three-line module:
  `lm_denoise_inc.wgsl` → `lm_denoise.wgsl` + `lm_denoise_shadowmask.wgsl`,
  `lm_dilate_inc.wgsl` → `lm_dilate.wgsl` + `lm_dilate_shadowmask.wgsl`
  (ADR-0019).
- Shared declarations live in include snippets — `lm_common_inc.wgsl`
  (the port of Godot's `lm_common_inc.glsl`), `lm_trace_inc.wgsl`
  (`ray_hits_triangle` / `trace_ray` traversal core + its `albedo_alpha`
  shadow-ray query), `lm_params_inc.wgsl` (the compute `Params` push
  constant, group 2), `lm_direct_light_inc.wgsl` (the direct-light
  section shared by the primary, bounce and probe kernels: PCG RNG, omni
  attenuation, Halton/Vogel disks, `trace_direct_light`),
  `lm_dilate_inc.wgsl` (the dilate's neighbor search) and
  `lm_denoise_inc.wgsl` (the JNLM body with its bindings and the MIT
  attribution block). Kernels pull them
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
| `lm_dilate.wgsl` + `lm_dilate_shadowmask.wgsl` | `lm_compute.glsl#dilate` | ✅ ported (reference example; wired in M5) — the search is `dilate_texel` in `lm_dilate_inc.wgsl`, with the quirk that a lit texel takes its first lit neighbor too (playbook §9.11); the shadowmask twin stores rgba8unorm (ADR-0019); verified bit for bit (`--stage m5`) |
| `lm_unocclude.wgsl` | `lm_compute.glsl#unocclude` | ✅ ported (M2) — ping-pong (sampled sources + write-only destinations; upstream's read_write rgba32f images are not portable) |
| `lm_primary.wgsl` | `lm_compute.glsl#primary` | ✅ ported (M3) — `USE_SH_LIGHTMAPS` / `USE_SHADOWMASK` as override constants (ADR-0015); both variants run end to end (SH since M4 with `bakeDirectionalSH`, shadowmask since M5 with `bakeShadowmask`); upstream binding 1 ("will be unused") not declared; verified analytically on software WebGPU (`tools/verify-demo-remote.py --stage m3`, the shadowmask through `--stage m5`) |
| `lm_secondary.wgsl` | `lm_compute.glsl#secondary` | ✅ ported (M4) — ping-pong accumulation instead of a read_write rgba16f image (ADR-0018); the path loop is in `lm_indirect_light_inc.wgsl`; the panorama is a function parameter (binding 5 here, 2 in the probes kernel); verified analytically (`--stage m4`: 15 light-map checks) |
| `lm_light_probes.wgsl` | `lm_compute.glsl#light_probes` | ✅ ported (M4) — read_write storage buffer across ray chunks (the port's one); `4 / ray_count` on the final chunk; verified analytically (`--stage m4`: 7 probe checks) |
| `lm_pack_l1.wgsl` | `lm_compute.glsl#pack_coeffs` | ✅ ported (M4) — L1 as ratios of `8·L0` on a 0.5-centred scale; names no pipeline override constant (playbook §5.21); verified by the `shLightmaps` checks |
| `lm_denoise.wgsl` + `lm_denoise_shadowmask.wgsl` | `lm_compute.glsl#denoise` (JNLM) | ✅ ported (M5) — verbatim in `lm_denoise_inc.wgsl`, MIT attribution block included (ADR-0010); SH's four layers in one dispatch, patch distances ×4 from L0; the shadowmask twin stores rgba8unorm (ADR-0019); names no pipeline override constant; verified against a model of the kernel — every texel to the last f16 unit at three parameter sets, one unit at most on SH lightmaps (`--stage m5`) |
| `lm_raster.wgsl` (split pass A/B + edge expansion) | `lm_raster.glsl` | ✅ ported (M2) — flips clip-space Y (Vulkan Y-down → WebGPU Y-up) |
| `lm_blendseams_lines.wgsl` | `lm_blendseams.glsl#lines` | ✅ ported (M5) — position from one edge of a seam + `uv_offset`, interpolated uv from the other; clip-space Y flipped; the layer read from `params.slice` (WGSL needs an integer array index); blend with alpha = `blend`, the destination alpha kept |
| `lm_blendseams_triangles.wgsl` | `lm_blendseams.glsl#triangles` | ✅ ported (M5) — the depth mask between the line passes (`blend` 0, depth LESS); both seam passes verified on software WebGPU: with Godot's debug flag exactly the predicted 223 texels painted and 609 masked, then the blend equal to the model to the last f16 unit (`--stage m5`) |
| `lm_dilate_inc.wgsl` (shared) | `lm_compute.glsl#dilate` search | ✅ ported (M5) — included by both dilate modules |
| `lm_denoise_inc.wgsl` (shared) | `lm_compute.glsl#denoise` body + bindings 2–4 | ✅ ported (M5) — included by both denoise modules |
| `lm_common_inc.wgsl` (shared) | `lm_common_inc.glsl` | ✅ ported (M2) |
| `lm_trace_inc.wgsl` (shared) | `lm_compute.glsl` traversal core | ✅ ported (M2; `trace_ray_closest_hit_triangle_albedo_alpha` added in M3, `trace_ray_closest_hit_triangle` in M4) |
| `lm_params_inc.wgsl` (shared) | `lm_compute.glsl` push constant | ✅ ported (M3) |
| `lm_direct_light_inc.wgsl` (shared) | `lm_compute.glsl#(direct light)` | ✅ ported (M3; the direction generators added in M4) — area-light branch omitted (post-M6) |
| `lm_indirect_light_inc.wgsl` (shared) | `lm_compute.glsl#(indirect light)` | ✅ ported (M4) — `trace_indirect_light` / `trace_environment_color`, included by the secondary and probes kernels |

All files are validated by `tools/wgsl-check` (naga) in CI
(`npm run check:shaders` locally if you have Rust installed) — including the
demo's result viewer shader (`demos/cornell/src/viewer/viewer.wgsl`, the one
non-port kernel in the repo: it consumes a bake, ADR-0024).

Several `GODOT-QUIRK` markers in the kernels describe upstream *quirks*
that the port reproduces on purpose. From M3 (defects): no direct shadows
on down-facing normals, soft shadows tracing only half their rays, a NaN
for ray counts below 32, light leaks at occluder silhouettes. From M4: a
transparent hit does not consume a bounce and says so through unsigned
wrap-around (`depth -= 1u`), of two coplanar faces the front one wins, and a
path skips every surface within the bias of its already-biased origin. From
M5: the dilate replaces a lit texel with its first lit neighbor, so the
finished lightmap is shifted one texel (`lm_dilate_inc.wgsl`); the seam
blend's fixed blend factor and inherited half-pixel offset live in the
driver (`stages/blendseams.ts`). They are listed with evidence in
[`docs/PORTING_PLAYBOOK.md` §9](https://github.com/mode777/lightmapper-web/blob/main/docs/PORTING_PLAYBOOK.md); changing one needs an ADR.

Before asking for visual verification of a raster stage, run
`python3 tools/verify-demo-remote.py` (see [`docs/PORTING_PLAYBOOK.md` §7](https://github.com/mode777/lightmapper-web/blob/main/docs/PORTING_PLAYBOOK.md)):
naga only proves a kernel *parses*, and WebGPU validation errors never throw.


## License

MIT — see `LICENSE` and `NOTICE.md` (Godot Engine, JNLM/YoctoImageDenoiser).
