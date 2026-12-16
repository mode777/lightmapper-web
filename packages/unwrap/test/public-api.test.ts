import { describe, expect, it } from 'vitest';
import * as api from '../src/index.js';

/**
 * Pin the curated public runtime surface (ADR-0025). Additions/removals must
 * be deliberate: update this snapshot and the package README/DESIGN.
 */
describe('@lightmapper/unwrap public API surface', () => {
  it('exports exactly the curated runtime symbols', () => {
    expect(Object.keys(api).sort()).toEqual([
  'GODOT_CHART_OPTIONS',
  'UnwrapWorker',
  'godotPackOptions',
  'unwrapForLightmap',
  'unwrapMesh',
  'unwrapSoup'
    ]);
  });
});
