import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

// The workspace packages resolve to their TypeScript sources (ADR-0023), so the
// demo builds without the published `dist` bundles; relative base so the build
// works under the GitHub Pages subpath (https://mode777.github.io/lightmapper-web/).
const source = (name: string): string => fileURLToPath(new URL(`../../packages/${name}/src/index.ts`, import.meta.url));

export default defineConfig({
  base: './',
  resolve: {
    alias: {
      '@lightmapper/core': source('core'),
      '@lightmapper/shaders': source('shaders'),
      '@lightmapper/unwrap': source('unwrap'),
      '@lightmapper/gbuffer': source('gbuffer'),
      '@lightmapper/io': source('io'),
    },
  },
  build: {
    target: 'es2022',
  },
});
