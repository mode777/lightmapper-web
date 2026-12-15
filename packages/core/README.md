# @lightmapper/core

TypeScript orchestration for the WebGPU port of Godot 4's GPU lightmapper:
the scene model, atlas packing, acceleration structure, the bake driver and
the `Lightmapper` class. WGSL kernels live in
[`@lightmapper/shaders`](../shaders) and are bundled with this package.

```ts
import { Lightmapper, BakeScene } from '@lightmapper/core';

const scene = new BakeScene();
scene.addMesh({ positions, normals, uv2, material: { baseColor: [0.8, 0.75, 0.7] } });
scene.addOmniLight({ position: [0, 2.6, 0], range: 9, energy: 3, size: 0.35 });
scene.generateProbes('subdiv_8');

const baker = new Lightmapper();           // or { device } / { maxStorageBufferBindingSize }
const result = await baker.bake(scene, { quality: 'medium', bounces: 3 });
if (result.ok) {
  result.lightmaps;                        // per-slice rgba16f atlases
  result.meshRects;                        // atlas uv = uv2 × scale + offset, per mesh
  result.probes;                           // { positions, sh9 }
  result.destroy();
}
baker.destroy();
```

The entry points `bakeGBuffer`, `bakeDirectLight`, `bakeIndirectLight` and
`bakeLightmap` run the graph up to a milestone's stage and return that
stage's outputs (useful as diagnostics); the public contract — options,
outputs, byte layouts — is [`docs/DESIGN.md`](../../docs/DESIGN.md). Failures
are typed (`BakeError`); the capability gates (`deviceLimitsTooLow`,
`sceneExceedsDeviceLimits`) carry a `message` naming the limit.
