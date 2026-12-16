import { describe, expect, it } from 'vitest';
import * as api from '../src/index.js';

/**
 * Pin the curated public runtime surface (ADR-0025). Additions/removals must
 * be deliberate: update this snapshot and the package README/DESIGN.
 */
describe('@lightmapper/core public API surface', () => {
  it('exports exactly the curated runtime symbols', () => {
    expect(Object.keys(api).sort()).toEqual([
  'BAKE_DEVICE_REQUIREMENTS',
  'BakeScene',
  'DEFAULT_BOUNCES',
  'DEFAULT_LIGHTMAP_SIZE',
  'DEFAULT_TEXEL_SIZE',
  'GENERATE_PROBES_SUBDIV',
  'Lightmapper',
  'MAX_BOUNCES',
  'MAX_TRANSPARENCY_RAYS',
  'NATIVE_DIFFERENCE_GAIN',
  'QUALITY_PROBE_RAY_COUNT',
  'QUALITY_RAY_COUNT',
  'SH_COEFFICIENT_NAMES',
  'bakeDirectLight',
  'bakeGBuffer',
  'bakeIndirectLight',
  'bakeLightmap',
  'blitMeshesIntoAtlas',
  'checkDeviceRequirements',
  'compareWithNative',
  'createAccelerationStructures',
  'describeLimitProblems',
  'drawRgba8ToCanvas',
  'f16ToF32',
  'f32ToF16',
  'flatFaceNormal',
  'indirectLightToPreview',
  'lightExportToPreview',
  'lightStats',
  'lightToPngBlob',
  'lightToPreview',
  'normalToPreview',
  'positionToPreview',
  'probeIrradiance',
  'probeIrradianceOverPi',
  'rgba8ToPngDataUrl',
  'shadowmaskToPngBlob',
  'shadowmaskToPreview',
  'toneMapRgb',
  'unoccludeToPreview'
    ]);
  });
});
