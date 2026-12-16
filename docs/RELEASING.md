# Releasing

The five library packages are versioned and published together as a fixed
group:

| Order | Package |
|---|---|
| 1 | `@lightmapper/shaders` |
| 2 | `@lightmapper/gbuffer` |
| 3 | `@lightmapper/unwrap` |
| 4 | `@lightmapper/core` |
| 5 | `@lightmapper/io` |

Internal dependencies use caret ranges on the same version (`^0.1.0`), and
the root `package.json` carries the same version.

## Version bump

```sh
npm run release:version -- 0.2.0
# (same as `node tools/version.mjs 0.2.0`; requires a clean git worktree
# unless --allow-dirty is passed) updates root + all packages/* package.json
# versions and internal ranges, then refreshes package-lock.json
```

Update [`CHANGELOG.md`](../CHANGELOG.md) with the new section, run the full
checks, commit, and tag:

```sh
npm run verify
npm run build:packages
npm run check:legal
npm run check:packages
npm run check:packs
npm run check:consumer
npm run docs:api
npm run release:check   # versions consistent (and tag matches when on a tag)
git tag -a v0.2.0 -m "v0.2.0"
git push origin main v0.2.0
```

## Publishing

`.github/workflows/publish.yml` runs on `v*` tags:

1. verifies the tag (`vX.Y.Z`) equals the package versions (`npm run release:check`),
2. runs typecheck, unit tests, legal-file check, package builds, pack checks
   (`publint`, `@arethetypeswrong/cli`, tarball contents), the tarball-install
   consumer smoke test (TypeScript + Vite build), example/demo builds,
3. publishes the five packages in dependency order with
   `npm publish --provenance --access public`.

Required repository setup:

- `NPM_TOKEN` secret: an npm automation/granular token with publish rights for
  the `@lightmapper` scope (the scope must be owned by the publishing npm
  account/org; `publishConfig.access` is `public`).
- GitHub Actions permission `id-token: write` (already set in the workflow)
  for npm provenance attestations.
- The workflow can also be run manually via `workflow_dispatch` with
  `dry_run: true` to exercise the pipeline without publishing.

## Pre-release checklist

- [ ] `npm run sync:legal` then `npm run check:legal` — LICENSE and NOTICE.md
      copies in every package match the repository root.
- [ ] `npm run check:packs` — tarballs contain `dist`, `README.md`, `LICENSE`,
      `NOTICE.md`, the worker entry where applicable, and no sources/tests;
      `publint` and `attw` report no problems.
- [ ] `npm run check:consumer` — packed tarballs install in a clean project,
      typecheck without a manual `@webgpu/types` entry, import through package
      names, and build with Vite (workers + `xatlas-wasm` wasm included).
- [ ] `npm run docs:api` — TypeDoc builds; public API snapshot tests pass
      (`packages/*/test/public-api.test.ts`).
- [ ] Browser check: the demo on Pages still bakes and the packages' browser
      behavior hasn't changed (software-WebGPU analytic check if needed).
