#!/usr/bin/env node
/**
 * Verify the release invariants of the fixed `@lightmapper/*` group:
 * root and all public packages share one semver, internal dependency ranges
 * point at it, and (when run from a tag) the git tag is `v<version>`.
 */

import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const errors = [];

const rootPkg = JSON.parse(readFileSync(root('package.json'), 'utf8'));
const version = rootPkg.version;
if (typeof version !== 'string' || !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version)) {
  errors.push(`root package.json version is not semver: ${String(version)}`);
}

const packages = [];
for (const entry of readdirSync(root('packages'), { withFileTypes: true })) {
  if (!entry.isDirectory()) continue;
  const path = root(`packages/${entry.name}/package.json`);
  if (!existsSync(path)) continue;
  const pkg = JSON.parse(readFileSync(path, 'utf8'));
  if (!pkg.private) packages.push({ dir: `packages/${entry.name}`, pkg });
}

for (const { dir, pkg } of packages) {
  if (pkg.version !== version) {
    errors.push(`${dir}: version ${pkg.version} != root ${version}`);
  }
  for (const field of ['dependencies', 'peerDependencies', 'optionalDependencies']) {
    for (const [name, range] of Object.entries(pkg[field] ?? {})) {
      if (name.startsWith('@lightmapper/') && range !== `^${version}`) {
        errors.push(`${dir}: ${field}.${name} = ${range}, expected ^${version}`);
      }
    }
  }
  for (const required of ['LICENSE', 'NOTICE.md', 'README.md']) {
    if (!existsSync(root(`${dir}/${required}`))) {
      errors.push(`${dir}: missing ${required}`);
    }
  }
}

const tag = process.env.GITHUB_REF_NAME;
if (process.env.GITHUB_REF_TYPE === 'tag' && tag !== undefined && tag !== `v${version}`) {
  errors.push(`git tag ${tag} does not match package version v${version}`);
}

// Useful in CI logs even when invoked outside git.
try {
  const commit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: root('.'), encoding: 'utf8' }).trim();
  console.log(`release-check: ${packages.length} packages @ ${version} (commit ${commit})`);
} catch {
  console.log(`release-check: ${packages.length} packages @ ${version}`);
}

if (errors.length > 0) {
  for (const error of errors) console.error(`ERROR ${error}`);
  process.exit(1);
}
console.log('release-check: OK');
