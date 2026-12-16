# lightmapper-web showcase (`demos/cornell`)

The deployed GitHub Pages site (`npm run build:demo` → `demos/cornell/dist`):
a mobile-friendly showcase that bakes the **Cornell Box**, a procedural
**Sponza-inspired Atrium** (sun + procedural sky environment), **Suzanne**
under a real studio HDRI (Khronos glTF sample + Poly Haven `Studio Small 08`),
or your own `.glb`/`.gltf`; it renders the result in the WebGPU viewer and
keeps the raw M2–M5 stage diagnostics behind a collapsed developer panel.

The frozen Cornell fixture (`src/fixture.ts`) is the verification fixture for
`tools/verify-demo-remote.py`; the showcase presets live in
`src/showcase/scenes.ts`. Assets under `public/`:

- `public/hdri/studio_small_08_1k.hdr` — Poly Haven "Studio Small 08" by
  Sergej Majboroda, CC0 1.0 (see `public/hdri/README.md`).
- `public/models/suzanne/` — Khronos glTF Sample Assets Suzanne, CC0 1.0
  (see `public/models/suzanne/README.md` and `LICENSE.md`).

See ADR-0026 in `docs/DECISIONS.md` and `docs/USAGE.md`.
