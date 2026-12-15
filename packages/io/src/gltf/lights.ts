/**
 * `KHR_lights_punctual` → scene lights, following `GLTFLight::to_node`
 * (godot/modules/gltf/extensions/gltf_light.cpp) and the light hand-off in
 * `LightmapGI::_bake` (scene/3d/lightmap_gi.cpp), both @
 * 67421f36e5069e62573c44beb8dd2f8f91e065b0. License: MIT (Godot Engine
 * contributors; see NOTICE.md).
 *
 * The conversions that are not the identity:
 *  - range: glTF's default is infinite; Godot clamps to 0…4096
 *    (`CLAMP(range, 0, 4096)`);
 *  - attenuation: the importer sets Light3D `PARAM_ATTENUATION` to 2.0;
 *  - spot angle: `deg_to_rad(spot_angle)` in the file, `rad_to_deg` on the
 *    node; inner/outer cone → `spot_attenuation` by the importer's
 *    "line of best fit" (1 / (0.2 / (1 − inner/outer) − 0.1), 0 when
 *    inner ≥ outer);
 *  - direction: a light points down its node's −Z axis
 *    (`-xf.basis.get_column(Vector3::AXIS_Z).normalized()`);
 *  - `shadow_blur`: Light3D's constructor default 1.0;
 *  - `size` (soft-shadow radius) and directional angular distance: 0.
 *
 * Godot's glTF importer leaves a light's bake mode at Light3D's default —
 * BAKE_DYNAMIC — so an imported light contributes to light probes and
 * bounces but not to the lightmap texture. `staticLights: true` marks them
 * `BAKE_STATIC` instead, which is what a lightmap bake normally wants.
 */

import type { BakeScene, ColorRgb } from '@lightmapper/core';
import type { GltfLight, GltfNode } from './decode.js';
import { transformPoint, type Mat4 } from './math.js';

const TAU_OVER_8 = (Math.PI * 2) / 8; // GLTFLight's default outer_cone_angle

/** Light3D's constructor defaults (`Light3D::Light3D`), plus GLTFLight's own. */
const DEFAULT_BLUR = 1.0;
const DEFAULT_ATTENUATION = 2.0; // GLTFLight::to_node

export interface ConvertedLight {
  name?: string;
  definition: GltfLight;
  /** World position of the light node. */
  position: [number, number, number];
  /** Unit vector the light travels along (−Z of the node's world basis). */
  direction: [number, number, number];
}

function unit(v: [number, number, number]): [number, number, number] {
  const length = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  return length > 0 ? [v[0] / length, v[1] / length, v[2] / length] : [0, 0, -1];
}

/** Resolve a light node's world placement from its world transform. */
export function placeLight(node: GltfNode, definition: GltfLight, world: Mat4): ConvertedLight {
  const [x, y, z] = transformPoint(world, 0, 0, 0);
  // Local −Z in world space: the negated third basis column.
  const direction = unit([-world[8]!, -world[9]!, -world[10]!]);
  return { name: node.name ?? definition.name, definition, position: [x, y, z], direction };
}

/**
 * Add one converted light to `scene`. `staticBake` is Godot's
 * `bake_mode == BAKE_STATIC`.
 */
export function addLightToScene(scene: BakeScene, light: ConvertedLight, staticBake: boolean): void {
  const d = light.definition;
  const color: ColorRgb = [d.color?.[0] ?? 1, d.color?.[1] ?? 1, d.color?.[2] ?? 1];
  const energy = d.intensity ?? 1;
  const range = Math.min(4096, Math.max(0, d.range ?? Number.POSITIVE_INFINITY));
  switch (d.type) {
    case 'directional':
      scene.addDirectionalLight({
        direction: light.direction,
        color,
        energy,
        static: staticBake,
        shadowBlur: DEFAULT_BLUR,
      });
      return;
    case 'point':
      scene.addOmniLight({
        position: light.position,
        color,
        energy,
        range,
        attenuation: DEFAULT_ATTENUATION,
        size: 0,
        shadowBlur: DEFAULT_BLUR,
        static: staticBake,
      });
      return;
    case 'spot': {
      const outer = d.spot?.outerConeAngle ?? TAU_OVER_8;
      const inner = d.spot?.innerConeAngle ?? 0;
      const angleDeg = (outer * 180) / Math.PI;
      // GLTFLight::to_node's "line of best fit": 0 when the cones coincide.
      const spotAttenuation =
        inner >= outer ? 0 : 1 / (0.2 / (1 - inner / outer) - 0.1);
      scene.addSpotLight({
        position: light.position,
        direction: light.direction,
        color,
        energy,
        range,
        attenuation: DEFAULT_ATTENUATION,
        angleDeg,
        spotAttenuation,
        size: 0,
        shadowBlur: DEFAULT_BLUR,
        static: staticBake,
      });
      return;
    }
  }
}
