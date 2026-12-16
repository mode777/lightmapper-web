# HDRI environment

`studio_small_08_1k.hdr` — "Studio Small 08" by Sergej Majboroda, from
[Poly Haven](https://polyhaven.com/a/studio_small_08), licensed CC0 1.0
(<https://creativecommons.org/publicdomain/zero/1.0/>).

The showcase's **Suzanne — HDRI Studio** scene loads this Radiance HDR
equirectangular panorama with `parseRadianceHdr` from `@lightmapper/io` and
passes the linear float pixels to `scene.setEnvironment({ panorama })`.
