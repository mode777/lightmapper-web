#!/usr/bin/env node
/**
 * Validate the publishable tarballs of the five library packages before
 * releasing:
 *   - `npm pack --dry-run --json`: required files (dist entry + d.ts, worker
 *     where applicable, README/LICENSE/NOTICE, package.json), no sources or
 *     tests, every `exports` target present;
 *   - `publint --strict`: package.json/exports lint;
 *   - `@arethetypeswrong/cli --profile esm-only`: declaration/condition
 *     resolution (the packages are ESM-only by design).
 *
 * Run `npm run build:packages` first.
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const packages = ['shaders', 'gbuffer', 'unwrap', 'core', 'io'];
const workers = new Set(['core', 'unwrap']);
const bin = (name) => root(`node_modules/.bin/${name}`);

let failed = false;
function check(name, run) {
  try {
    run();
    console.log(`OK   ${name}`);
  } catch (error) {
    console.error(`FAIL ${name}: ${error instanceof Error ? error.message : error}`);
    failed = true;
  }
}

if (!existsSync(root('packages/core/dist/index.js'))) {
  console.error('dist builds missing — run `npm run build:packages` first');
  process.exit(1);
}

for (const name of packages) {
  const dir = root(`packages/${name}`);
  const pkg = JSON.parse(readFileSync(`${dir}/package.json`, 'utf8'));

  check(`${pkg.name}: tarball contents and exports`, () => {
    const output = execFileSync('npm', ['pack', '--dry-run', '--json'], {
      cwd: dir,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    const [info] = JSON.parse(output);
    const files = new Set(info.files.map((file) => file.path));
    assert.ok(files.has('package.json'), 'package.json missing');
    assert.ok(files.has('README.md'), 'README.md missing from tarball');
    assert.ok(files.has('LICENSE'), 'LICENSE missing from tarball');
    assert.ok(files.has('NOTICE.md'), 'NOTICE.md missing from tarball');
    assert.ok(files.has('dist/index.js'), 'dist/index.js missing');
    assert.ok(files.has('dist/index.d.ts'), 'dist/index.d.ts missing');
    if (workers.has(name)) {
      assert.ok(files.has('dist/worker.js'), 'dist/worker.js missing');
    }
    for (const file of files) {
      assert.ok(!file.startsWith('src/'), `source file shipped: ${file}`);
      assert.ok(!file.startsWith('test/'), `test file shipped: ${file}`);
      assert.ok(!file.startsWith('node_modules/'), `node_modules shipped: ${file}`);
      assert.ok(!file.endsWith('.wgsl'), `raw WGSL shipped: ${file}`);
    }
    assert.equal(pkg.type, 'module');
    assert.equal(pkg.sideEffects, false);
    assert.equal(pkg.publishConfig?.access, 'public');
    assert.equal(pkg.types, './dist/index.d.ts');
    assert.equal(pkg.exports?.['.']?.types, './dist/index.d.ts');
    assert.equal(pkg.exports?.['.']?.import, './dist/index.js');
    assert.equal(pkg.exports?.['.']?.default, './dist/index.js');
    assert.equal(pkg.exports?.['.']?.development, undefined, 'development condition must not be published');
    for (const target of Object.values(pkg.exports ?? {})) {
      if (typeof target === 'string') {
        assert.ok(files.has(target.replace(/^\.\//, '')), `exports target missing: ${target}`);
      } else if (target && typeof target === 'object') {
        for (const value of Object.values(target)) {
          if (typeof value === 'string') {
            assert.ok(files.has(value.replace(/^\.\//, '')), `exports target missing: ${value}`);
          }
        }
      }
    }
    if (pkg.dependencies !== undefined) {
      for (const [dep, range] of Object.entries(pkg.dependencies)) {
        if (dep.startsWith('@lightmapper/')) {
          assert.match(range, /^\^\d+\.\d+\.\d+/, `internal dependency ${dep} must use a caret range`);
        }
      }
    }
  });

  check(`${pkg.name}: publint --strict`, () => {
    execFileSync(bin('publint'), ['--strict'], { cwd: dir, stdio: 'pipe' });
  });

  check(`${pkg.name}: arethetypeswrong (esm-only)`, () => {
    try {
      execFileSync(bin('attw'), ['--pack', '.', '--profile', 'esm-only', '--quiet'], {
        cwd: dir,
        stdio: 'pipe',
      });
    } catch (error) {
      const stdout = error.stdout?.toString() ?? '';
      const stderr = error.stderr?.toString() ?? '';
      throw new Error(`attw failed:\n${stdout}${stderr}`.trim());
    }
  });
}

if (failed) {
  process.exitCode = 1;
} else {
  console.log('All package packs are ready.');
}
