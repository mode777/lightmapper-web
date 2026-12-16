# minimal example

A Vite + TypeScript app that consumes the packages through their public
entry points (not source aliases): it builds a two-wall room corner with
`BakeScene`, bakes it with `Lightmapper`, and previews the finished lightmap
on a canvas.

```sh
# from the repository root
npm install
npm run build:packages   # the example resolves the built package `exports`
npm run dev -w examples/basic
```

`npm run build:examples` produces a static build in `examples/basic/dist`.
Requires a browser with WebGPU.
