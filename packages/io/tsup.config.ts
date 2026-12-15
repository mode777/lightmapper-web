import { packageConfig } from '../../tsup.shared.js';

// One ESM bundle (plus the package's worker entry where it has one) — see tsup.shared.ts.
export default packageConfig({
  entry: ["src/index.ts"],
  bundle: [],
  external: ["@lightmapper/core", "@lightmapper/unwrap"],
});
