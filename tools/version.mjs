#!/usr/bin/env node
/**
 * Coordinated version bump for the fixed `@lightmapper/*` release group.
 *
 *   node tools/version.mjs 0.2.0
 *
 * Updates the root version, every packages/* package.json version, every
 * internal `@lightmapper/*` dependency range to `^<version>`, and refreshes
 * package-lock.json. Refuses to run on a dirty git worktree unless
 * `--allow-dirty` is passed.
 */

import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const SEMVER = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;

const version = process.argv[2];
if (version === undefined || !SEMVER.test(version)) {
  console.error('usage: node tools/version.mjs <semver>   (e.g. 0.2.0)');
  process.exit(1);
}

if (!process.argv.includes('--allow-dirty') && existsSync(root('.git'))) {
  try {
    const status = execFileSync('git', ['status', '--porcelain'], { cwd: root('.'), encoding: 'utf8' });
    if (status.trim() !== '') {
      console.error('version.mjs: git worktree is dirty — commit or pass --allow-dirty');
      process.exit(1);
    }
  } catch {
    // git unavailable: continue
  }
}

const rootPkg = JSON.parse(readFileSync(root('package.json'), 'utf8'));
rootPkg.version = version;
writeFileSync(root('package.json'), `${JSON.stringify(rootPkg, null, 2)}\n`);

const packageDirs = readdirSync(root('packages'), { withFileTypes: true })
  .filter((entry) => entry.isDirectory())
  .map((entry) => `packages/${entry.name}`);

for (const dir of packageDirs) {
  const path = root(`${dir}/package.json`);
  if (!existsSync(path)) continue;
  const pkg = JSON.parse(readFileSync(path, 'utf8'));
  if (pkg.private) continue;
  pkg.version = version;
  for (const field of ['dependencies', 'peerDependencies', 'optionalDependencies']) {
    const deps = pkg[field];
    if (!deps) continue;
    for (const name of Object.keys(deps)) {
      if (name.startsWith('@lightmapper/')) {
        deps[name] = `^${version}`;
      }
    }
  }
  writeFileSync(path, `${JSON.stringify(pkg, null, 2)}\n`);
  console.log(`${pkg.name} → ${version}`);
}
console.log(`root → ${version}`);

// Keep package-lock.json in sync with the new workspace versions/ranges.
execFileSync('npm', ['install', '--package-lock-only', '--ignore-scripts', '--no-audit', '--no-fund'], {
  cwd: root('.'),
  stdio: 'inherit',
});
console.log('package-lock.json refreshed');
