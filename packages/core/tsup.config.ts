import { packageConfig } from '../../tsup.shared.js';

// One ESM bundle (plus the package's worker entry where it has one) — see tsup.shared.ts.
export default packageConfig({
  entry: { index: "src/index.ts", worker: "src/accel/worker.ts" },
  bundle: ["@lightmapper/shaders"],
  external: ["@lightmapper/gbuffer"],
  // Public declarations use GPUDevice & co.; make consumers pick up the
  // package's @webgpu/types dependency without a manual `types` entry.
  dtsBanner: '/// <reference types="@webgpu/types" />\n',
});
