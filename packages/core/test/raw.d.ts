/**
 * Vite's `?raw` import — the text of a file as a string. The packages
 * consume their WGSL sources this way (packages/shaders); the tests use it
 * to load tooling scripts that are not modules.
 */
declare module '*?raw' {
  const source: string;
  export default source;
}
