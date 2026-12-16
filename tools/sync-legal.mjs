#!/usr/bin/env node
/**
 * Keep each published package's LICENSE and NOTICE.md identical to the
 * repository root (npm only auto-includes files that live in the package
 * directory, and `files` must list NOTICE.md explicitly). `--check` verifies
 * the copies without writing — CI runs it before packing/publishing.
 */

import { copyFileSync, existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const packages = ['core', 'gbuffer', 'io', 'shaders', 'unwrap'];
const check = process.argv.includes('--check');
const files = ['LICENSE', 'NOTICE.md'];

let failed = false;
for (const name of packages) {
  for (const file of files) {
    const source = root(file);
    const target = root(`packages/${name}/${file}`);
    if (check) {
      if (!existsSync(target)) {
        console.error(`MISSING packages/${name}/${file}`);
        failed = true;
        continue;
      }
      const sourceBytes = readFileSync(source);
      const targetBytes = readFileSync(target);
      if (!sourceBytes.equals(targetBytes)) {
        console.error(`STALE   packages/${name}/${file} — run npm run sync:legal`);
        failed = true;
      }
    } else {
      copyFileSync(source, target);
    }
  }
}

if (failed) {
  process.exitCode = 1;
} else if (!check) {
  console.log(`Synced ${files.join(' and ')} into ${packages.length} packages.`);
} else {
  console.log('Legal files are in sync.');
}
