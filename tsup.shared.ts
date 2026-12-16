/**
 * Shared tsup settings for the published packages (M6, ADR-0012's
 * follow-through): one ESM bundle per entry, with `.d.ts` files, the WGSL
 * `?raw` imports inlined as strings, and the packages' npm dependencies left
 * external (a consumer installs them; the workspace siblings are bundled
 * where a package needs their code at runtime).
 *
 * Workers: a package whose source constructs `new Worker(new URL('./worker.js',
 * import.meta.url))` lists its worker file as a second entry, so the bundle's
 * URL resolves beside `dist/index.js`.
 */

import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { defineConfig, type Options } from 'tsup';

/** Load `*.wgsl?raw` imports (and any other `?raw`) as a string default export. */
const rawPlugin = {
  name: 'raw-imports',
  setup(build: {
    onResolve: (options: { filter: RegExp }, callback: (args: { path: string; importer: string }) => { path: string; namespace: string }) => void;
    onLoad: (
      options: { filter: RegExp; namespace: string },
      callback: (args: { path: string }) => Promise<{ contents: string; loader: 'js' }>,
    ) => void;
  }) {
    build.onResolve({ filter: /\?raw$/ }, (args) => ({
      path: resolve(dirname(args.importer), args.path.replace(/\?raw$/, '')),
      namespace: 'raw',
    }));
    build.onLoad({ filter: /.*/, namespace: 'raw' }, async (args) => {
      const text = await readFile(args.path, 'utf8');
      return { contents: `export default ${JSON.stringify(text)};`, loader: 'js' as const };
    });
  },
};

export function packageConfig(options: {
  /** Entry points, relative to the package root (an object renames the outputs, e.g. a worker → dist/worker.js). */
  entry: string[] | Record<string, string>;
  /** Dependencies to bundle rather than leave external. */
  bundle?: string[];
  /** Packages to leave external (in addition to everything in `dependencies`). */
  external?: string[];
  /** Banner prepended to every emitted `.d.ts` (e.g. a triple-slash types reference). */
  dtsBanner?: string;
}): Options {
  return defineConfig({
    entry: options.entry,
    format: ['esm'],
    target: 'es2022',
    platform: 'neutral',
    dts: options.dtsBanner === undefined ? true : { banner: options.dtsBanner },
    sourcemap: true,
    clean: true,
    splitting: false,
    treeshake: true,
    // Workspace siblings are bundled unless listed: a published package must
    // not depend on their TypeScript sources.
    noExternal: options.bundle ?? [],
    external: options.external ?? [],
    esbuildPlugins: [rawPlugin as never],
  });
}
