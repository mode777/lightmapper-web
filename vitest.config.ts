import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

// The monorepo resolves the workspace packages to their TypeScript sources (ADR-0023):
// `npm test` and `npm run typecheck` never need the tsup builds, which exist for
// published consumers only.
const source = (name: string): string => fileURLToPath(new URL(`./packages/${name}/src/index.ts`, import.meta.url));

export default defineConfig({
  resolve: {
    alias: {
      '@lightmapper/core': source('core'),
      '@lightmapper/shaders': source('shaders'),
      '@lightmapper/unwrap': source('unwrap'),
      '@lightmapper/gbuffer': source('gbuffer'),
      '@lightmapper/io': source('io'),
    },
  },
  test: {
    include: ['packages/*/test/**/*.test.ts', 'demos/*/test/**/*.test.ts'],
    environment: 'node',
  },
});
