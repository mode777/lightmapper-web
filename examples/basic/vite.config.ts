import { defineConfig } from 'vite';

// A real consumer build: the packages resolve through their `exports` maps
// to the tsup `dist` bundles (run `npm run build:packages` first). Relative
// base so `vite preview` and static hosting both work.
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
  },
});
