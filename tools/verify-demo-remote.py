#!/usr/bin/env python3
"""Software-WebGPU end-to-end check of the demo on the verification box.

Runs the built demo (`demos/cornell/dist`) in chrome-headless-shell with
SwiftShader WebGPU via CDP, triggers a milestone stage through the demo's
`?autorun` hook and asserts the baked atlases analytically:

  --stage m2  (default)  G-buffer stage: raster coverage, exact wall
                         positions/normals, edge-expansion ring, and the
                         un-occlusion mask — which exercises `trace_ray`.
  --stage m3             Direct-light stage on the fixture (omni attenuation
                         law, box umbra, no NaNs) plus nine micro-scenes baked
                         through the page's debug hook, one per code path of
                         `trace_direct_light`
                         (tools/selfcheck/m3-direct-light.js).
  --stage m4             Indirect light + light probes on the fixture
                         (bounce light ≥ 0, colour bleeding from the red
                         and green walls, the probes outside the closed
                         room exactly black) plus micro-scenes against
                         closed-form expectations for every rule of the
                         path loop, for the panorama mapping and for
                         the SH probes (tools/selfcheck/m4-indirect-light.js).
  --stage m5             The finishing passes on micro-scenes against a
                          model of each kernel — the JNLM denoiser, the
                          dilate, the seam blend (debug paint and blend),
                          the shadowmask — plus the autorun bake of the
                          whole fixture: the lit set after the dilate,
                          predicted exactly for every texel
                          (tools/selfcheck/m5-finishing-passes.js).
  --stage m6             The working demo: the M6 card's own bake (stages
                          and timings), its result viewer's pixels (the red
                          and green walls where they belong, a lit ceiling,
                          the dynamic sphere lit by the probes), and the
                          glTF round trip on the deployed build — the same
                          Cornell box through @lightmapper/io produces
                          byte-identical acceleration buffers, and the
                          unwrapped variant runs xatlas in the page's
                          worker (tools/selfcheck/m6-demo.js).

Why this exists: the project has no GPU in CI (ADR-0011) and WebGPU
validation errors never throw — invalid pipelines silently produce empty
bakes. This script catches that class of bug before a human looks at Pages,
and — for M3/M4 — compares the lighting against closed-form expectations.

Usage (from the repo root, after `npm run build:demo`):

    python3 tools/verify-demo-remote.py [--stage m2|m3|m4] [--screenshot out.png]
    python3 tools/verify-demo-remote.py --url https://mode777.github.io/lightmapper-web/
    python3 tools/verify-demo-remote.py --stage m4 --scenes-only
    python3 tools/verify-demo-remote.py --stage m5 --scenes-only
    python3 tools/verify-demo-remote.py --stage m6 --view out.png

The `--url` form skips the upload and checks the *deployed* site instead of a
local build (run it after the Pages deploy goes green). M3 takes a few minutes
on software WebGPU (the fixture is ~400k covered texels × 32 shadow rays), M4
longer (one path per ray on top of the shadow rays), M5 longer still (the
denoiser over ~400k lit texels). `--scenes-only` (M4, M5) skips the fixture
bake and runs just the micro-scenes — about a minute, the cheap way to probe
a kernel path while iterating (the fixture is the expensive confirmation).

Environment:
    SSH_HOST, SSH_USER, SSH_PASSWORD   verification box credentials
                                       (read from the environment, never written)
    CHROME_SHELL_PATH                  optional; chrome-headless-shell binary
                                       on the box (defaults to the documented path)

Exit status: 0 when every check passes, 1 otherwise.
Remote side needs only Python 3 + the browser (the CDP client is stdlib-only).
"""

import argparse
import base64
import json
import os
import posixpath
import sys
import tarfile
import tempfile
from pathlib import Path

import paramiko

DEFAULT_CHROME = (
    "~/browsers/chrome-headless-shell/linux-131.0.6778.264/"
    "chrome-headless-shell-linux64/chrome-headless-shell"
)

# WebGPU on SwiftShader: the adapter is blocklisted by default and needs the
# Vulkan feature + Dawn blocklist override (headless-shell has no display).
FLAGS = [
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan",
    "--disable-vulkan-surface",
    "--use-angle=vulkan",
    "--ignore-gpu-blocklist",
    "--enable-dawn-features=allow_unsafe_apis,disable_adapter_blocklist",
    "--disable-dawn-features=disallow_unsafe_apis",
]

# Per stage: the `?autorun` query the demo understands and how long the bake
# may take on software WebGPU before the run counts as a hang. M4 asks for one
# bounce (32 paths per texel on top of M3's shadow rays; the micro-scenes
# cover deeper bounce chains far more cheaply than the fixture would).
# M5 is M4's bake plus the finishing passes on top (the denoiser over every
# lit texel of the fixture), with the demo's defaults for the rest: denoiser
# on, the seamed platform in the scene.
# M6 runs the demo card itself: low quality, one bounce, the 1024 atlas (its
# layout is 1024×512 × 2 slices — fewer texels than the 512-limit search's six
# 512² slices); the card's viewer then renders its frames and the check
# compares the glTF round trip on the page's own loader/exporter (about ten
# minutes on the box, the bake included).
STAGE_QUERY = {
    "m2": "autorun",
    "m3": "autorun=m3&quality=low",
    "m4": "autorun=m4&quality=low&bounces=1",
    "m5": "autorun=m5&quality=low&bounces=1",
    "m6": "autorun=m6&quality=low&bounces=1&atlas=1024&denoise=1&scene=procedural",
}
STAGE_DEADLINE = {"m2": 240, "m3": 1800, "m4": 2700, "m5": 4800, "m6": 1800}


def poll_js(stage: str) -> str:
    return r"""
(() => {
  const pick = (id) => {
    const el = document.getElementById(id);
    return el ? el.textContent.trim() : null;
  };
  return JSON.stringify({
    probe: pick('probe'),
    status: pick('%s-status'),
    headings: [...document.querySelectorAll('#%s-output h3')].map((h) => h.textContent),
  });
})()
""" % (stage, stage)


# Analytic check against demos/cornell/src/fixture.ts: four planar wall
# quads whose exact world position and normal are known for every texel.
# A texel's fragment samples uv = (x + 1) / W because of the half-pixel
# uv_offset quirk, and chart UVs map linearly onto the rect.
M2_SELFCHECK_JS = r"""
(() => {
  const r = window.__lightmapperLastGBuffer;
  const dbg = window.__lightmapperDebug;
  if (!r || !r.ok || !dbg) return JSON.stringify({ error: 'no result' });
  const [W, H] = r.atlasSize;
  const CH = 0.02, CW = 0.96; // fixture FULL_CHART = {0.02..0.98}
  const SIDE = CW * 256;      // wall chart length in texels (245.76)
  // mesh index → [p00, p10, p11, p01] (uv-rect corners), expected normal
  const quads = {
    0: [[-2, 0, 2.5], [2, 0, 2.5], [2, 0, -2.5], [-2, 0, -2.5], [0, 1, 0]],   // floor
    1: [[-2, 3, -2.5], [2, 3, -2.5], [2, 3, 2.5], [-2, 3, 2.5], [0, -1, 0]],  // ceiling
    4: [[-2, 3, -2.5], [-2, 3, 2.5], [-2, 0, 2.5], [-2, 0, -2.5], [1, 0, 0]], // left (red)
    5: [[2, 3, 2.5], [2, 3, -2.5], [2, 0, -2.5], [2, 0, 2.5], [-1, 0, 0]],    // right (green)
  };
  const report = {};
  // Where did covered texels actually land? (bbox per slice)
  const bbox = {};
  for (let s = 0; s < r.atlasSlices; s++) {
    const p = r.position[s].data;
    let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, n = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (p[(y * W + x) * 4 + 3] >= 0.5) { n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    }
    bbox[s] = { x0, y0, x1, y1, n };
  }
  report.layout = {
    atlas: r.atlasSize,
    rects: r.meshRects.map((m) => ({ slice: m.slice, ox: m.offset[0] * W, oy: m.offset[1] * H, w: m.scale[0] * W, h: m.scale[1] * H })),
    bbox,
  };
  for (const key of Object.keys(quads)) {
    const [p00, p10, p11, p01, wantN] = quads[key];
    const m = r.meshRects[+key];
    const s = m.slice;
    const pos = r.position[s].data, nrm = r.normal[s].data, uno = r.unocclude[s].data;
    const ox = m.offset[0] * W, oy = m.offset[1] * H;
    const lw = m.scale[0] * W, lh = m.scale[1] * H;
    let maxPosErr = 0, maxNrmErr = 0, count = 0, uncovered = 0, badAlpha = 0, pushed = 0, worst = null;
    for (let y = Math.ceil(oy) + 2; y < Math.floor(oy + lh) - 2; y++) {
      for (let x = Math.ceil(ox) + 2; x < Math.floor(ox + lw) - 2; x++) {
        const u = (x + 1 - ox) / lw, v = (y + 1 - oy) / lh;
        if (u < CH + 0.01 || u > CH + CW - 0.01 || v < CH + 0.01 || v > CH + CW - 0.01) continue;
        const tu = (u - CH) / CW, tv = (v - CH) / CW;
        const i = (y * W + x) * 4;
        if (pos[i + 3] < 0.5) { uncovered++; continue; }
        if (pos[i + 3] !== 1) badAlpha++;
        if (uno[i] > 0.5) { pushed++; continue; } // un-occluded: moved on purpose
        for (let c = 0; c < 3; c++) {
          const e = (1 - tu) * (1 - tv) * p00[c] + tu * (1 - tv) * p10[c] + tu * tv * p11[c] + (1 - tu) * tv * p01[c];
          const err = Math.abs(pos[i + c] - e);
          if (err > maxPosErr) { maxPosErr = err; worst = [x, y, pos[i], pos[i + 1], pos[i + 2], e]; }
          const ne = Math.abs(dbg.f16ToF32(nrm[i + c]) - wantN[c]);
          if (ne > maxNrmErr) maxNrmErr = ne;
        }
        count++;
      }
    }
    report['mesh' + key] = { slice: s, count, uncovered, badAlpha, pushed, maxPosErr, maxNrmErr, worst };
  }
  // Edge expansion (ADR-0007): texels whose sample point falls just
  // OUTSIDE a chart cannot be covered by the fill pass — only the expanded
  // draw reaches them. They must be covered with linearly extrapolated
  // attributes, and the bleed must stop within about a texel. Checked on
  // the floor's chart border. With the fixture's 2 % inset the first ring
  // outside sits 0.12 texels out and the second 1.12, so both are
  // unambiguous: < 0.4 texel out must be covered, > 0.8 must be empty.
  {
    const m = r.meshRects[0], s = m.slice;
    const pos = r.position[s].data, nrm = r.normal[s].data;
    const ox = m.offset[0] * W, oy = m.offset[1] * H, lw = m.scale[0] * W, lh = m.scale[1] * H;
    const X0 = ox + CH * lw, X1 = ox + (CH + CW) * lw, Y0 = oy + CH * lh, Y1 = oy + (CH + CW) * lh;
    let mustCover = 0, mustEmpty = 0, ringCovered = 0, ringEmpty = 0, maxPosErr = 0, maxNrmErr = 0, worst = null;
    for (let y = Math.floor(oy); y <= Math.ceil(oy + lh); y++) {
      for (let x = Math.floor(ox); x <= Math.ceil(ox + lw); x++) {
        const sx = x + 1, sy = y + 1; // sample point in texel units (half-pixel quirk)
        const outX = sx < X0 ? X0 - sx : sx > X1 ? sx - X1 : 0;
        const outY = sy < Y0 ? Y0 - sy : sy > Y1 ? sy - Y1 : 0;
        const out = Math.max(outX, outY);
        if (out <= 0 || (out >= 0.4 && out <= 0.8) || out > 1.3) continue; // inside / ambiguous / far
        const i = (y * W + x) * 4;
        const covered = pos[i + 3] >= 0.5;
        if (out < 0.4) {
          if (!covered) { mustCover++; continue; }
          ringCovered++;
          const tu = ((x + 1 - ox) / lw - CH) / CW, tv = ((y + 1 - oy) / lh - CH) / CW;
          const q = quads[0]; // floor: [p00, p10, p11, p01, normal]
          for (let c = 0; c < 3; c++) {
            const e = (1 - tu) * (1 - tv) * q[0][c] + tu * (1 - tv) * q[1][c]
                    + tu * tv * q[2][c] + (1 - tu) * tv * q[3][c];
            const err = Math.abs(pos[i + c] - e);
            if (err > maxPosErr) { maxPosErr = err; worst = [x, y, out, pos[i], pos[i + 1], pos[i + 2], e]; }
            const ne = Math.abs(dbg.f16ToF32(nrm[i + c]) - q[4][c]);
            if (ne > maxNrmErr) maxNrmErr = ne;
          }
        } else {
          if (covered) mustEmpty++; else ringEmpty++;
        }
      }
    }
    report.edgeExpansion = { ringCovered, ringEmpty, mustCover, mustEmpty, maxPosErr, maxNrmErr, worst };
  }
  // Un-occlusion, analytically: a floor texel under one of the two boxes
  // sits inside the box volume, so its ±x/±z tangent rays hit the box walls
  // from behind (RAY_BACK → mask = 1) iff the wall is within
  // texel_size * denoiser_range and farther than `bias`. Open floor only
  // ever produces front-face hits → mask = 0. This exercises the ported
  // trace_ray DDA against ground truth for every floor texel.
  {
    const m = r.meshRects[0];
    const s = m.slice;
    const pos = r.position[s].data, uno = r.unocclude[s].data;
    const ox = m.offset[0] * W, oy = m.offset[1] * H, lw = m.scale[0] * W, lh = m.scale[1] * H;
    const boxes = [[-1.65, -0.65, -2.05, -1.05], [0.35, 1.75, 0.75, 2.15]]; // x0,x1,z0,z1
    // texel_size = max world units per atlas texel * sqrt(2); ray = * range.
    const texel = Math.max(4 / SIDE, 5 / SIDE) * Math.SQRT2;
    const rayLen = texel * 8, bias = 0.01, band = 2.5 * Math.max(4 / SIDE, 5 / SIDE);
    let checked = 0, skipped = 0, mismatches = 0, flagged = 0, expected = 0, worst = null;
    for (let y = Math.ceil(oy) + 2; y < Math.floor(oy + lh) - 2; y++) {
      for (let x = Math.ceil(ox) + 2; x < Math.floor(ox + lw) - 2; x++) {
        const i = (y * W + x) * 4;
        if (pos[i + 3] < 0.5) continue;
        // Classify by the texel's ORIGINAL world position (from its uv), not
        // the read-back one: flagged texels have been pushed out on purpose.
        const wx = -2 + 4 * (((x + 1 - ox) / lw - CH) / CW);
        const wz = 2.5 - 5 * (((y + 1 - oy) / lh - CH) / CW);
        let want = 0, d = Infinity;
        for (const b of boxes) {
          if (wx > b[0] && wx < b[1] && wz > b[2] && wz < b[3]) {
            d = Math.min(wx - b[0], b[1] - wx, wz - b[2], b[3] - wz);
            // Flagged iff a box wall is reachable (within the ray length)
            // and not inside the ray-bias dead zone.
            want = d > bias && d < rayLen ? 1 : 0;
          }
        }
        // Inside the footprint the decision flips exactly at d = rayLen and
        // d = bias; stay clear of both (my texel_size estimate is analytic,
        // the kernel's comes from screen-space derivatives).
        if (d !== Infinity && (Math.abs(d - rayLen) < band || Math.abs(d - bias) < 0.012)) { skipped++; continue; }
        // Open floor (want = 0) is checked exactly: front-face hits never
        // flag, and the far box wall is beyond the ray length, so the mask
        // must be 0 no matter how close the texel is to a box.
        const got = uno[i] > 0.5 ? 1 : 0;
        checked++;
        if (got) flagged++;
        if (want) expected++;
        if (got !== want) {
          mismatches++;
          if (!worst) worst = [x, y, wx, wz, d, want, got];
        }
      }
    }
    report.unocclude = { slice: s, rayLen, checked, skipped, mismatches, flagged, expected, worst,
      // Coarse map of one box footprint (every 6th texel): got/want.
      // '.' = agree 0, 'O' = agree 1 (flagged), 'x' = want 1 got 0, '!' = want 0 got 1.
      map: (() => {
        // Same classification as the main loop, per sampled TEXEL (its own
        // analytic position), every 6th texel around the short box — so the
        // only non-exact marker is '~'.
        const b = boxes[1], rows = [];
        const texelX = (wx) => Math.round(ox + (((wx + 2) / 4) * CW + CH) * lw - 1);
        const texelY = (wz) => Math.round(oy + (((2.5 - wz) / 5) * CW + CH) * lh - 1);
        for (let ty = texelY(b[3] + 0.25); ty <= texelY(b[2] - 0.25); ty += 6) {
          let row = '';
          for (let tx = texelX(b[0] - 0.25); tx <= texelX(b[1] + 0.25); tx += 6) {
            const i = (ty * W + tx) * 4;
            if (pos[i + 3] < 0.5) { row += ' '; continue; }
            const wx = -2 + 4 * (((tx + 1 - ox) / lw - CH) / CW);
            const wz = 2.5 - 5 * (((ty + 1 - oy) / lh - CH) / CW);
            const inside = wx > b[0] && wx < b[1] && wz > b[2] && wz < b[3];
            const d = inside ? Math.min(wx - b[0], b[1] - wx, wz - b[2], b[3] - wz) : Infinity;
            const want = inside && d > bias && d < rayLen ? 1 : 0;
            const near = inside && (Math.abs(d - rayLen) < band || Math.abs(d - bias) < 0.012);
            const got = uno[i] > 0.5 ? 1 : 0;
            row += near ? '~' : got === want ? (got ? 'O' : '.') : (want ? 'x' : '!');
          }
          rows.push(row);
        }
        return rows;
      })() };
  }
  return JSON.stringify(report);
})()
"""

# The M3 / M4 self-checks live in their own files: each is a sizable program
# (fixture regions, micro-scene builds and their closed-form expectations)
# that is evaluated with awaitPromise, so each gets its own syntax check
# (`node --check`) instead of hiding in a Python string.
SELFCHECK_FILES = {
    "m3": Path(__file__).parent / "selfcheck" / "m3-direct-light.js",
    "m4": Path(__file__).parent / "selfcheck" / "m4-indirect-light.js",
    "m5": Path(__file__).parent / "selfcheck" / "m5-finishing-passes.js",
    "m6": Path(__file__).parent / "selfcheck" / "m6-demo.js",
}
SELFCHECK_TEXT = {stage: path.read_text(encoding="utf-8") for stage, path in SELFCHECK_FILES.items()}
M3_SELFCHECK_JS = SELFCHECK_TEXT["m3"]
M4_SELFCHECK_JS = SELFCHECK_TEXT["m4"]


# Runs on the box. stdlib only (no pip / websocket-client there).
REMOTE_DRIVER = r"""#!/usr/bin/env python3
import base64, functools, http.server, json, os, shutil, socket, struct, subprocess, sys, threading, time, urllib.request

CHROME = os.path.expanduser(sys.argv[1])
FLAGS = json.loads(sys.argv[2])
POLL = base64.b64decode(sys.argv[3]).decode()
SCREENSHOT = sys.argv[4]
SELFCHECK = base64.b64decode(sys.argv[5]).decode()
DOCROOT = sys.argv[6]
TARGET = sys.argv[7] if len(sys.argv) > 7 else ""  # deployed URL → no local server
QUERY = sys.argv[8] if len(sys.argv) > 8 else "autorun"  # the demo's ?autorun… hook
DEADLINE = int(sys.argv[9]) if len(sys.argv) > 9 else 240


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    # Keep the driver's output down to the RESULT line.
    def log_message(self, *args):
        pass


def serve(docroot):
    # In-process server on an OS-assigned loopback port: nothing to orphan,
    # to collide with, or to mistake for a stale build. Loopback is a secure
    # context, which WebGPU requires (about:blank has no navigator.gpu).
    handler = functools.partial(QuietHandler, directory=docroot)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MiniWS:
    # Minimal RFC6455 client for CDP text frames.

    def __init__(self, url):
        rest = url[len("ws://"):]
        hostport, path = rest.split("/", 1)
        host, port = hostport.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((
            "GET /%s HTTP/1.1\r\nHost: %s:%s\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n" % (path, host, port, key)).encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        assert b" 101 " in buf.split(b"\r\n", 1)[0] + b" ", buf[:120]
        self.buf = b""

    def send_text(self, text):
        payload = text.encode()
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        header += mask
        self.sock.sendall(bytes(header) + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def recv_text(self, timeout=120):
        self.sock.settimeout(timeout)
        while True:
            if len(self.buf) >= 2:
                opcode = self.buf[0] & 0xF
                n = self.buf[1] & 0x7F
                offset = 0
                if n < 126:
                    offset = 2
                elif n == 126 and len(self.buf) >= 4:
                    n = struct.unpack(">H", self.buf[2:4])[0]
                    offset = 4
                elif n == 127 and len(self.buf) >= 10:
                    n = struct.unpack(">Q", self.buf[2:10])[0]
                    offset = 10
                if offset and len(self.buf) >= offset + n:
                    payload = self.buf[offset:offset + n]
                    self.buf = self.buf[offset + n:]
                    if opcode == 1:
                        return payload.decode(errors="replace")
                    continue
            self.buf += self.sock.recv(65536)


def main():
    cdp = free_port()
    profile = "/tmp/lightmapper-verify-profile-%d" % cdp
    subprocess.run(["rm", "-rf", profile], check=False)
    if TARGET:
        httpd = None  # check the deployed site as-is
        url = TARGET + ("&" if "?" in TARGET else "?") + QUERY
    else:
        httpd = serve(DOCROOT)
        url = "http://127.0.0.1:%d/index.html%s" % (httpd.server_address[1], ("?" + QUERY) if QUERY else "")
    chrome = subprocess.Popen(
        [CHROME, "--headless", "--no-sandbox", "--disable-gpu-sandbox",
         "--user-data-dir=" + profile, "--remote-debugging-port=%d" % cdp,
         "--window-size=1280,3600"] + FLAGS + ["about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        target = None
        for _ in range(60):
            time.sleep(0.3)
            try:
                data = json.load(urllib.request.urlopen(
                    "http://127.0.0.1:%d/json/list" % cdp, timeout=2))
                pages = [t for t in data if t.get("type") == "page"]
                if pages:
                    target = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                continue
        assert target, "no CDP target"
        ws = MiniWS(target)
        counter = [0]

        def call(method, params=None, timeout=120):
            counter[0] += 1
            rid = counter[0]
            ws.send_text(json.dumps({"id": rid, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(ws.recv_text(timeout))
                if msg.get("id") == rid:
                    if "error" in msg:
                        raise RuntimeError("%s: %s" % (method, msg["error"]))
                    return msg.get("result", {})

        call("Page.enable")
        call("Page.navigate", {"url": url})
        state = None
        if QUERY:
            deadline = time.time() + DEADLINE
            while time.time() < deadline:
                res = call("Runtime.evaluate", {"expression": POLL, "returnByValue": True})
                state = json.loads(res["result"]["value"])
                text = (state.get("status") or "").lower()
                if "baked" in text or "failed" in text or "threw" in text:
                    break
                time.sleep(2)
        else:
            # --scenes-only: no autorun bake. Wait for the page's capability
            # probe (the self-check bakes its micro-scenes on its device).
            ready = r"(() => /WebGPU is working|not available|no adapter|creation failed/.test(document.getElementById('probe')?.textContent ?? '') )()"
            deadline = time.time() + 90
            while time.time() < deadline:
                res = call("Runtime.evaluate", {"expression": ready, "returnByValue": True})
                if res.get("result", {}).get("value") is True:
                    break
                time.sleep(1)
            state = {"status": None, "headings": []}
        selfcheck = None
        if (QUERY and state and "baked" in (state.get("status") or "").lower()) or (not QUERY and state is not None):
            # awaitPromise: the self-check bakes its micro-scenes inside the page.
            res = call("Runtime.evaluate", {"expression": SELFCHECK, "returnByValue": True, "awaitPromise": True},
                       timeout=DEADLINE)
            try:
                selfcheck = json.loads(res["result"]["value"])
            except Exception:
                selfcheck = {"error": str(res.get("result"))[:400]}
        if SCREENSHOT:
            shot = call("Page.captureScreenshot", {"format": "png"})
            with open(SCREENSHOT, "wb") as f:
                f.write(base64.b64decode(shot["data"]))
        if state is not None:
            state["selfcheck"] = selfcheck
        print("RESULT " + json.dumps(state))
    finally:
        chrome.terminate()
        try:
            chrome.wait(10)
        except subprocess.TimeoutExpired:
            chrome.kill()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        shutil.rmtree(profile, ignore_errors=True)


main()
"""


def rrun(ssh, cmd, timeout=120):
    _, out, err = ssh.exec_command(cmd, timeout=timeout)
    o, e = out.read().decode(errors="replace"), err.read().decode(errors="replace")
    return o, e


def free_mib(ssh, path: str) -> int:
    """Free space (MiB) on the filesystem holding `path` on the box."""
    out, _ = rrun(ssh, f"df -Pk {path} | tail -n +2")
    try:
        return int(out.split()[3]) // 1024
    except (IndexError, ValueError):
        return -1


def require_disk_space(ssh, path: str, stage: str) -> None:
    """
    A full disk makes SFTP land zero-byte uploads ("size mismatch in put"),
    which is a baffling failure for a bake check. This script needs very
    little — the demo tarball, a ~2 MB browser profile, a screenshot — so it
    only refuses below a few times that; but on a shared box "almost full"
    is worth hearing about before it bites.
    """
    free = free_mib(ssh, path)
    if 0 <= free < 8:
        sys.exit(f"FAIL: the verification box has only {free} MiB free on {path} — "
                 "a bake check cannot run like this (uploads arrive empty). Free space on the box.")
    if free < 512:
        print(f"warning: the verification box has only {free} MiB free on {path} — the {stage} check "
              "needs a few MiB of temporary space, but the box is nearly full.", file=sys.stderr)


def check_m2(selfcheck: dict) -> bool:
    """M2 criteria; prints one line per check. Returns False on any failure."""
    ok = True
    if "error" in selfcheck or not selfcheck:
        print("self-check:", selfcheck or "missing")
        return False
    for rect in (selfcheck.get("layout") or {}).get("rects") or []:
        print(f"  rect: slice {rect['slice']} at ({rect['ox']}, {rect['oy']}) size {rect['w']}x{rect['h']}")
    for name, c in selfcheck.items():
        if name == "layout":
            continue
        if name == "unocclude":
            print(f"  unocclude: slice {c['slice']} ray {c['rayLen']:.4f} — checked {c['checked']} "
                  f"(skipped {c['skipped']} near thresholds) flagged {c['flagged']} "
                  f"expected {c['expected']} mismatches {c['mismatches']}")
            w = c.get("worst")
            if w:
                d = "inf" if w[4] is None else f"{w[4]:.4f}"
                print(f"    first mismatch at texel {w[0]},{w[1]} world ({w[2]:.4f}, {w[3]:.4f}) "
                      f"d={d} want {w[5]} got {w[6]}")
            if c["mismatches"]:
                print("    short-box footprint map ('O' flagged, 'x' missed, '~' near threshold):")
                for row in c.get("map") or []:
                    print("      " + row)
            # trace_ray + unocclude must agree with the analytic expectation;
            # the two box footprints guarantee a few thousand flagged texels.
            if c["mismatches"] or c["flagged"] < 1000 or c["checked"] < 50000:
                ok = False
            continue
        if name == "edgeExpansion":
            # Ring positions are NOT exact plane extrapolations: the expanded
            # vertices keep their original attributes, so a ring sample reads
            # the plane at (sample − barycentric-weighted vertex push), i.e.
            # up to ~1 texel along the surface (ADR-0007 note, 2026-11-26).
            # Upstream's 1-px wire lines interpolate exactly; this is the
            # measured, accepted delta. Normals are flat here → exact.
            texel_world = 5 / 245.76
            print(f"  edge expansion: floor chart border — {c['ringCovered']} ring texels covered, "
                  f"{c['ringEmpty']} beyond empty; missed {c['mustCover']}, bled {c['mustEmpty']}; "
                  f"ring maxPosErr {c['maxPosErr']:.6f} ({c['maxPosErr'] / texel_world:.2f} texels, "
                  f"≤ 1.1 by design) maxNrmErr {c['maxNrmErr']:.6f}")
            if c["worst"]:
                print(f"    worst ring texel {c['worst'][0]},{c['worst'][1]} ({c['worst'][2]:.2f} texel out): got "
                      f"({c['worst'][3]:.5f}, {c['worst'][4]:.5f}, {c['worst'][5]:.5f})")
            if c["mustCover"] or c["mustEmpty"] or c["ringCovered"] < 500 \
                    or c["maxPosErr"] > 1.1 * texel_world or c["maxNrmErr"] > 0.01:
                ok = False
            continue
        print(f"  {name}: slice {c['slice']} texels {c['count']} (un-occluded {c['pushed']} skipped) "
              f"uncovered {c['uncovered']} badAlpha {c['badAlpha']} "
              f"maxPosErr {c['maxPosErr']:.6f} maxNrmErr {c['maxNrmErr']:.6f}")
        if c.get("worst"):
            print(f"    worst texel {c['worst'][0]},{c['worst'][1]}: got "
                  f"({c['worst'][2]:.5f}, {c['worst'][3]:.5f}, {c['worst'][4]:.5f})")
        if c["count"] < 1000 or c["uncovered"] or c["badAlpha"]:
            ok = False
        # Wall charts are 256 texels over 4–5 world units → ≥ 0.0156 per
        # texel; an exact interpolation must be far below a quarter texel.
        if c["maxPosErr"] > 0.004 or c["maxNrmErr"] > 0.01:
            ok = False
    return ok


def check_m3(selfcheck: dict) -> bool:
    """M3 criteria; prints one line per check. Returns False on any failure."""
    ok = True
    if "error" in selfcheck or not selfcheck:
        print("self-check:", selfcheck or "missing")
        return False

    def show_report(c: dict) -> None:
        w = c.get("worst")
        if w:
            print(f"    first mismatch {json.dumps(w)[:260]}")

    def fail(reason: str) -> None:
        nonlocal ok
        ok = False
        print(f"    ✗ {reason}")

    for message in selfcheck.get("gpuErrors") or []:
        fail(f"uncaptured GPU error during the micro-scene bakes: {message}")
    if "gpuErrors" not in selfcheck:
        fail("the page exposed no GPU error listener (demo build without __lightmapperDebug.getDevice)")

    fixture = selfcheck.get("fixture") or {}
    if "rayCount" not in fixture:
        print(f"  fixture: {fixture or 'missing'}")
        ok = False
    else:
        print(f"  fixture: atlas {fixture['atlas']} × {fixture['slices']} slice(s), {fixture['rayCount']} rays/texel")
        slices = fixture["slices"]
        for s in range(slices):
            c = fixture.get(f"sweep{s}") or {}
            print(f"    slice {s}: {c.get('lit')} lit texels, {c.get('bad')} NaN/Inf/negative")
            if c.get("bad") or (c.get("lit") or 0) < 100000:
                fail(f"slice {s}: {c.get('bad')} bad texels, {c.get('lit')} lit (needs 0 bad, ≥ 100000 lit)")
                show_report(c)
        minimum = {"ceilingLit": 50000, "frontWallUmbra": 1000, "frontWallLit": 20000}
        titles = {
            "ceilingLit": "whole ceiling = omni attenuation law, lamp footprint included (no ceiling shadows upstream)",
            "frontWallUmbra": "front wall behind the short box = 0 (umbra)",
            "frontWallLit": "front wall above the box = omni attenuation law",
        }
        for name, least in minimum.items():
            c = fixture.get(name) or {}
            print(f"    {name} ({titles[name]}): checked {c.get('checked')} (skipped {c.get('skipped')}) "
                  f"maxRel {c.get('maxRel', 0):.2e} mismatches {c.get('mismatches')}")
            if c.get("mismatches"):
                fail(f"{name}: {c['mismatches']} mismatches")
                show_report(c)
            if (c.get("checked") or 0) < least:
                fail(f"{name}: only {c.get('checked')} texels checked (needs ≥ {least})")

    scenes = selfcheck.get("scenes") or {}
    print(f"  micro-scenes ({len(scenes)}):")
    for name, sc in scenes.items():
        if sc.get("error"):
            print(f"    {name}: FAILED — {sc['error']}")
            ok = False
            continue
        lm = sc.get("lightmap") or {}
        line = (f"    {name}: {sc.get('note')}\n"
                f"      atlas {sc.get('atlas')}, {sc.get('rayCount')} rays — lightmap: checked {lm.get('checked')} "
                f"maxRel {lm.get('maxRel', 0):.2e} mismatches {lm.get('mismatches')}")
        if "lightSource" in sc:
            src = sc["lightSource"]
            line += f"; light_source: checked {src.get('checked')} mismatches {src.get('mismatches')}"
        if "penumbra" in sc:
            pe = sc["penumbra"]
            line += (f"; penumbra: {pe.get('exact')} exact texels, {len(pe.get('profile') or [])} in the transition, "
                     f"max |got − MC| {pe.get('maxDev')} (tolerance {pe.get('tolerance')}), "
                     f"mean(got − MC) {pe.get('meanDev') or 0:+.4f}")
        print(line)
        if not sc.get("ok"):
            fail(f"{name}: kernel disagrees with the expectation")
            show_report(lm)
            if "lightSource" in sc:
                show_report(sc["lightSource"])
        if (lm.get("checked") or 0) < 40:
            fail(f"{name}: only {lm.get('checked')} texels checked")
        if "lightSource" in sc and (sc["lightSource"].get("checked") or 0) < 40:
            fail(f"{name}: only {sc['lightSource'].get('checked')} light_source texels checked")
        if "penumbra" in sc:
            pe = sc["penumbra"]
            # Per-texel estimates are noisy (64 binary samples each); their
            # column means must track the reference without bias.
            columns = {}
            for _y, _x, wx, exp, got in pe.get("profile") or []:
                columns.setdefault(wx, []).append((exp, got))
            if abs(pe.get("meanDev") or 0) > 0.03:
                fail(f"softShadow: penumbra is biased by {pe.get('meanDev'):+.4f} against the reference")
            if len(columns) < 10:
                fail(f"softShadow: penumbra profile has only {len(columns)} columns")
            print(f"      penumbra through the slab edge, {len(columns)} columns of world x — "
                  "column mean of expected → got:")
            cells = [f"{wx:+.3f}: {sum(e for e, _ in v) / len(v):.2f}→{sum(g for _, g in v) / len(v):.2f}"
                     for wx, v in sorted(columns.items())]
            for i in range(0, len(cells), 5):
                print("        " + "   ".join(cells[i:i + 5]))
    return ok


M4_SCENES = (
    "litWall:singleChunk", "litWall:defaults", "litWall:energyExposure", "litWall:tracedLights",
    "emissivePanel", "backPane", "frontPane", "envBands:identity", "envBands:halfTurned",
    "envChunked:low", "envChunked:high", "envChunked:odd", "envSplit",
    "shLightmaps:up", "shLightmaps:halfTurned", "zeroBounces",
    "probeUniformEnv", "probeEmissiveCube", "probeSingleFace", "probePlatesChain", "probeTransparentCube",
    "probeBiasThroughWall", "probeCoplanarFloor",
)
# A 16-texel start surface with the harness' chart inset has 13 × 13 interior texels
# (the SH-lightmap scenes score four packed layers per texel).
M4_MIN_TEXELS = 150
# Colour bleeding: a strip of floor (or half the room's probes) must be at
# least this much redder / greener than its control (the middle of the floor,
# the other half) — a relative tint, because the room's own light is warm.
M4_TINT = 1.15


def check_m4(selfcheck: dict, scenes_only: bool = False) -> bool:
    """M4 criteria; prints one line per check. Returns False on any failure."""
    ok = True
    TINT = M4_TINT
    if "error" in selfcheck or not selfcheck:
        print("self-check:", selfcheck or "missing")
        return False

    def fail(reason: str) -> None:
        nonlocal ok
        ok = False
        print(f"    ✗ {reason}")

    def show_report(c: dict) -> None:
        w = c.get("worst")
        if w:
            print(f"    first mismatch {json.dumps(w)[:260]}")

    for message in selfcheck.get("gpuErrors") or []:
        fail(f"uncaptured GPU error during the micro-scene bakes: {message}")
    if "gpuErrors" not in selfcheck:
        fail("the page exposed no GPU error listener (demo build without __lightmapperDebug.getDevice)")

    fixture = selfcheck.get("fixture") or {}
    if "rayCount" not in fixture:
        if scenes_only:
            print(f"  fixture: skipped — {fixture.get('skipped', 'missing')} (--scenes-only)")
        else:
            print(f"  fixture: {fixture or 'missing'}")
            ok = False
    else:
        slices = fixture["slices"]
        probes = fixture.get("probes") if isinstance(fixture.get("probes"), dict) else {}
        print(f"  fixture: atlas {fixture['atlas']} × {slices} slice(s), {fixture['rayCount']} rays/texel, "
              f"{probes.get('rayCount', '?')} rays/probe, 1 bounce")
        for s in range(slices):
            for kind in ("sweepTotal", "sweepDirect"):
                c = fixture.get(f"{kind}{s}") or {}
                print(f"    {kind} {s}: {c.get('lit')} lit texels, {c.get('bad')} NaN/Inf/negative")
                if c.get("bad") or (c.get("lit") or 0) < 100000:
                    fail(f"{kind} {s}: {c.get('bad')} bad texels, {c.get('lit')} lit (needs 0 bad, ≥ 100000 lit)")
        ind = fixture.get("indirect") or {}
        print(f"    indirect light (total − direct): {ind.get('lit')} lit texels, {ind.get('negative')} negative, "
              f"mean {ind.get('mean')}")
        if ind.get("negative") or (ind.get("lit") or 0) < 100000:
            fail(f"indirect light: {ind.get('negative')} negative texels, {ind.get('lit')} lit")
        titles = {
            "nearRed": "floor next to the red wall",
            "centre": "floor in the middle of the room",
            "nearGreen": "floor next to the green wall",
            "ceiling": "ceiling, facing the lit floor",
        }
        for name, what in titles.items():
            c = fixture.get(name) or {}
            print(f"    {name} ({what}): {c.get('texels')} texels, {c.get('dark')} without indirect light, "
                  f"mean indirect {c.get('meanIndirect')}")
            if (c.get("texels") or 0) < 1000:
                fail(f"{name}: only {c.get('texels')} texels (needs ≥ 1000)")
            if c.get("dark"):
                fail(f"{name}: {c.get('dark')} lit texels received no bounce light")
        # Colour bleeding is measured against controls, never as an absolute
        # tint: this room's own light is warm (a warm lamp, warm-white walls
        # — the middle of the floor reads r/g 1.12), so "green-tinted" on its
        # own would be a statement about the lamp. The strip by the red wall
        # must be redder than the middle of the floor and than the strip by
        # the green wall; that one greener than both.
        tints = {}
        for name, key in (("nearRed", "red"), ("nearGreen", "green"), ("centre", "centre")):
            mean = (fixture.get(name) or {}).get("meanIndirect") or [0.0, 0.0, 0.0]
            if mean[0] <= 0 or mean[1] <= 0:
                fail(f"{name}: no indirect light to compare ({mean})")
            else:
                tints[key] = mean[0] / mean[1]  # r/g: > 1 reddish, < 1 greenish
        if len(tints) == 3:
            print(f"    colour bleeding on the floor — r/g {tints['red']:.2f} by the red wall, "
                  f"{tints['centre']:.2f} in the middle, {tints['green']:.2f} by the green wall")
            if not min(tints["red"] / tints["centre"], tints["red"] / tints["green"]) >= TINT:
                fail(f"nearRed: no colour bleeding from the red wall — r/g {tints['red']:.2f} against "
                     f"{tints['centre']:.2f} in the middle and {tints['green']:.2f} by the green wall "
                     f"(needs {TINT}× redder than both)")
            # … and "greener than both" is a conjunction of two ≤ tests: the larger ratio must pass.
            if not max(tints["green"] / tints["centre"], tints["green"] / tints["red"]) <= 1 / TINT:
                fail(f"nearGreen: no colour bleeding from the green wall — r/g {tints['green']:.2f} against "
                     f"{tints['centre']:.2f} in the middle and {tints['red']:.2f} by the red wall "
                     f"(needs {TINT}× greener than both)")

        if "count" not in probes:
            print(f"    probes: {probes or 'missing'}")
            ok = False
        else:
            median = probes.get("roomMedian") or 0.0
            print(f"    probes: {probes.get('count')} — {probes.get('inside')} in the room's air (median L0 {median}), "
                  f"{probes.get('solid')} inside the solid boxes (largest {probes.get('solidLargest')}), "
                  f"{probes.get('outsideNear')} within twice the ray bias ({probes.get('bias')}) of the room "
                  f"(largest {probes.get('nearLargest')}), {probes.get('outsideClear')} clear of it "
                  f"(largest {probes.get('clearLargest')}); {probes.get('insideDark')} of the room's dark, "
                  f"{probes.get('nonFinite')} non-finite; red side ΣL0 (r, g) = "
                  f"({probes.get('redSideR')}, {probes.get('redSideG')}), green side (g, r) = "
                  f"({probes.get('greenSideG')}, {probes.get('greenSideR')})")
            if (probes.get("count") or 0) < 100:
                fail(f"probes: only {probes.get('count')} (expected the subdiv-8 lattice, several hundred)")
            # Nothing outside the room is exactly black (playbook §9.9, §9.6):
            # a probe within twice the ray bias looks in, and a hit within
            # half a lightmap texel of a wall's rim reads the empty gutter
            # beside its chart. A probe clear of the room must still see no
            # more than that faint rim leak: a fifth of the room's median.
            if probes.get("clearLargest", 0) > 0.2 * median:
                fail(f"probes: a probe clear of the room reaches {probes.get('clearLargest')} — more than a rim "
                     f"leak (a fifth of the room's median L0, {median}): light is getting through the walls")
            # The boxes show the floor under them, which is in their shadow: dim.
            if probes.get("solidLargest", 0) > median:
                fail(f"probes: a probe inside a solid box is as bright as the room's median "
                     f"({probes.get('solidLargest')} vs {median})")
            if (probes.get("outsideClear") or 0) < 50:
                fail(f"probes: only {probes.get('outsideClear')} clear of the room (the subdiv-8 lattice has 117)")
            if (probes.get("inside") or 0) < 100:
                fail(f"probes: only {probes.get('inside')} in the room's air (the subdiv-8 lattice has 126)")
            if probes.get("insideDark"):
                fail(f"probes: {probes.get('insideDark')} probes inside the room see no light (L0 ≤ 0)")
            if probes.get("nonFinite"):
                fail(f"probes: {probes.get('nonFinite')} probes with non-finite coefficients")
            # The probes control each other: two halves of one room that differ
            # only in the colour of the wall beside them.
            red_r, red_g = probes.get("redSideR", 0), probes.get("redSideG", 0)
            green_g, green_r = probes.get("greenSideG", 0), probes.get("greenSideR", 0)
            if min(red_r, red_g, green_g, green_r) <= 0:
                fail("probes: a side of the room sums to no L0 — nothing to compare")
            else:
                print(f"    colour bleeding in the probes — r/g {red_r / red_g:.2f} on the red side, "
                      f"{green_r / green_g:.2f} on the green side")
                if not red_r / red_g >= TINT * green_r / green_g:
                    fail(f"probes: the red side of the room is not {TINT}× redder than the green side "
                         f"(r/g {red_r / red_g:.2f} vs {green_r / green_g:.2f})")
                if not green_g / green_r >= TINT * red_g / red_r:
                    fail(f"probes: the green side of the room is not {TINT}× greener than the red side "
                         f"(g/r {green_g / green_r:.2f} vs {red_g / red_r:.2f})")

    scenes = selfcheck.get("scenes") or {}
    print(f"  micro-scenes ({len(scenes)}):")
    for name in M4_SCENES:
        if name not in scenes:
            fail(f"{name}: the self-check did not report this scene")
    for name, sc in scenes.items():
        if sc.get("error"):
            print(f"    {name}: FAILED — {sc['error']}")
            ok = False
            continue
        if "bakes" in sc:
            print(f"    {name}: {sc.get('note')}")
            for bake, c in (sc.get("bakes") or {}).items():
                if "checked" not in c:
                    print(f"      {bake}: FAILED — {c.get('error', c)}")
                    ok = False
                    continue
                extra = f", face solid angle {c['solidAngle']}" if "solidAngle" in c else ""
                print(f"      {bake}: 9 SH coefficients, mismatches {c.get('mismatches')}, mean z {c.get('zMean')}, "
                      f"max |z| {c.get('maxAbsZ')}{extra}")
                if not c.get("ok"):
                    fail(f"{name}/{bake}: the probe coefficients disagree with the expectation")
                    show_report(c)
        elif "lightmap" in sc:
            c = sc["lightmap"]
            print(f"    {name}: {sc.get('note')}")
            print(f"      atlas {sc.get('atlas')}, {sc.get('rayCount')} rays — checked {c.get('checked')} texels, "
                  f"mismatches {c.get('mismatches')}, mean z {c.get('zMean')}, max |z| {c.get('maxAbsZ')}; "
                  f"mean got {c.get('meanGot')} vs expected {c.get('meanWant')} (max rel {c.get('maxRelMean')})")
            if not sc.get("ok"):
                fail(f"{name}: the kernel disagrees with the closed-form expectation")
                show_report(c)
            if (c.get("checked") or 0) < M4_MIN_TEXELS:
                fail(f"{name}: only {c.get('checked')} texels checked (needs ≥ {M4_MIN_TEXELS})")
        else:
            print(f"    {name}: lightmap == direct light on {sc.get('lit')} lit texels ({sc.get('unequalLit')} differ)")
            if not sc.get("ok"):
                fail(f"{name}: with 0 bounces the lightmap must equal the direct light ({sc.get('unequalLit')} "
                     f"of {sc.get('lit')} lit texels differ)")
    print(f"  reference constants: ḡ = {selfcheck.get('gbar')} (keep-going escape), "
          f"p(right) = {selfcheck.get('pRight')} (tilted panorama split)")
    return ok


M5_SCENES = (
    "dilateExact", "denoise:range3", "denoise:weak", "denoise:range1", "denoise:sh",
    "seams:debug", "seams:blend", "seams:full",
    "shadowmask:raw", "shadowmask:denoised", "shadowmask:none", "shadowmask:two",
)
# A micro-scene's atlas is 64×64; its charts light a few thousand texels.
M5_MIN_TEXELS = 1000
# The denoiser must move the light measurably — a kernel that copied its
# input would still agree with a model of itself — and must not wash it out.
M5_MOVED = (0.002, 0.5)
# The seam lines of the block reach a few dozen texels; fewer would mean the
# blend is not being tested.
M5_MIN_SEAM_TEXELS = 20


def check_m5(selfcheck: dict, scenes_only: bool = False) -> bool:
    """M5 criteria; prints one line per check. Returns False on any failure."""
    ok = True
    if "error" in selfcheck or not selfcheck:
        print("self-check:", selfcheck or "missing")
        return False

    def fail(reason: str) -> None:
        nonlocal ok
        ok = False
        print(f"    ✗ {reason}")

    def show_report(c: dict) -> None:
        w = c.get("worst")
        if w:
            print(f"    first mismatch {json.dumps(w)[:260]}")

    for message in selfcheck.get("gpuErrors") or []:
        fail(f"uncaptured GPU error during the micro-scene bakes: {message}")
    if "gpuErrors" not in selfcheck:
        fail("the page exposed no GPU error listener (demo build without __lightmapperDebug.getDevice)")

    fixture = selfcheck.get("fixture") or {}
    if "slices" not in fixture:
        if scenes_only:
            print(f"  fixture: skipped — {fixture.get('skipped', 'missing')} (--scenes-only)")
        else:
            print(f"  fixture: {fixture or 'missing'}")
            fail("no autorun result to check")
    else:
        slices = fixture["slices"]
        print(f"  fixture: atlas {fixture.get('atlas')} × {slices} slice(s), {fixture.get('rayCount')} rays/texel, "
              f"1 bounce, denoiser on; warnings {fixture.get('warnings')}; shadowmasks {fixture.get('shadowmasks')}")
        for s in range(slices):
            for kind, what in (("sweepRaw", "un-finished"), ("sweepFinished", "finished")):
                c = fixture.get(f"{kind}{s}") or {}
                print(f"    {what} slice {s}: {c.get('lit')} lit texels, {c.get('bad')} NaN/Inf/negative")
                if c.get("bad") or (c.get("lit") or 0) < 100000:
                    fail(f"{what} slice {s}: {c.get('bad')} bad texels, {c.get('lit')} lit (needs 0 bad, ≥ 100000 lit)")
        lit = fixture.get("litSet") or {}
        print(f"    lit set after the dilate: {lit.get('paddingExpected')} padding texels lit by the search, "
              f"{lit.get('checked')} texels compared, mismatches {lit.get('mismatches')}")
        if lit.get("mismatches"):
            fail(f"lit set: {lit['mismatches']} texels are lit / unlit against the dilate's prediction")
            show_report(lit)
        if not lit.get("paddingExpected"):
            fail("lit set: the dilate filled no padding texels")
        rough = fixture.get("roughness") or {}
        print(f"    mean step between lit neighbours: {rough.get('raw')} un-finished → {rough.get('finished')} "
              f"finished (ratio {rough.get('ratio')})")
        if not 0 < (rough.get("ratio") or 0) < 0.5:
            fail(f"the denoiser did not smooth the lightmap: neighbour step ratio {rough.get('ratio')} (needs 0 … 0.5)")
        mean = fixture.get("meanLight") or {}
        raw, fin = mean.get("raw") or 0, mean.get("finished") or 0
        print(f"    mean light (max channel): {raw} un-finished → {fin} finished")
        if raw > 0 and abs(fin - raw) > 0.15 * raw:
            fail(f"the finishing passes moved the mean light by {(fin - raw) / raw:+.1%} (needs within 15 %)")

    scenes = selfcheck.get("scenes") or {}
    if "threw" in scenes:
        fail(f"the micro-scene checks threw: {scenes['threw'][:600]}")
    for name in M5_SCENES:
        if name not in scenes:
            fail(f"{name}: the self-check did not report this scene")
    checksums = {}
    for name, sc in scenes.items():
        if name == "threw":
            continue
        if not sc.get("ok"):
            fail(f"{name}: the pass disagrees with the model of its kernel")
            show_report(sc)
        if name == "dilateExact":
            print(f"    {name}: {sc.get('texels')} texels bit for bit, mismatches {sc.get('mismatches')}; "
                  f"{sc.get('shifted')} lit texels took their left neighbour (§9.11), {sc.get('filled')} padding texels filled")
            if (sc.get("texels") or 0) < M5_MIN_TEXELS or (sc.get("shifted") or 0) < 50 or (sc.get("filled") or 0) < 50:
                fail("dilateExact: too little to prove the search (needs ≥ 1000 texels, ≥ 50 shifted, ≥ 50 filled)")
        elif name.startswith("denoise:"):
            print(f"    {name}: {sc.get('checked')} texels × rgb against the JNLM model, mismatches {sc.get('mismatches')}, "
                  f"max {sc.get('maxUlp')} f16 units / {sc.get('maxRel')} relative; light moved {sc.get('moved')}, sum {sc.get('checksum')}")
            if (sc.get("checked") or 0) < M5_MIN_TEXELS:
                fail(f"{name}: only {sc.get('checked')} texels checked (needs ≥ {M5_MIN_TEXELS})")
            if not M5_MOVED[0] < (sc.get("moved") or 0) < M5_MOVED[1]:
                fail(f"{name}: the denoiser moved the light by {sc.get('moved')} (needs {M5_MOVED[0]} … {M5_MOVED[1]})")
            checksums[name] = sc.get("checksum")
        elif name.startswith("seams:"):
            touched = sc.get("yellow") if name == "seams:debug" else sc.get("blended")
            detail = (f", wrong paint {sc.get('wrongPaint')}, wrong keep {sc.get('wrongKeep')}" if name == "seams:debug"
                      else f", max {sc.get('maxUlp')} f16 units")
            print(f"    {name}: {sc.get('seams')} seams, {touched} texels reached by seam lines, "
                  f"mismatches {sc.get('mismatches')}{detail}")
            if (touched or 0) < M5_MIN_SEAM_TEXELS:
                fail(f"{name}: only {touched} texels are seam fragments (needs ≥ {M5_MIN_SEAM_TEXELS})")
            if sc.get("seams") != 4:
                fail(f"{name}: {sc.get('seams')} seams (the block has four)")
        elif name in ("shadowmask:raw", "shadowmask:denoised"):
            unknown = f"; {sc.get('unknown')} texels within a quarter texel of the umbra edge left out" if "unknown" in sc else ""
            print(f"    {name}: {sc.get('checked')} bytes against the model, mismatches {sc.get('mismatches')}, "
                  f"max {sc.get('maxByte')} byte(s){unknown}")
            if (sc.get("checked") or 0) < 300:
                fail(f"{name}: only {sc.get('checked')} texels checked (needs ≥ 300)")
        else:
            print(f"    {name}: shadowmasks {sc.get('shadowmasks', sc.get('slices'))}, warnings {sc.get('warnings')}")
    # denoise:sh counts too: its four layers differ from the single-layer sums.
    if len(checksums) >= 2 and len(set(checksums.values())) != len(checksums):
        fail(f"the denoiser parameter sets give the same lightmap: {checksums}")
    return ok


def check_m6(selfcheck: dict) -> bool:
    """M6 criteria; prints one line per check. Returns False on any failure."""
    ok = True
    if "error" in selfcheck or not selfcheck:
        print("self-check:", str(selfcheck)[:800] or "missing")
        return False

    def fail(reason: str) -> None:
        nonlocal ok
        ok = False
        print(f"    ✗ {reason}")

    for message in selfcheck.get("gpuErrors") or []:
        fail(f"uncaptured GPU error during the viewer frames or the round trip: {message}")
    if "gpuErrors" not in selfcheck:
        fail("the page exposed no GPU error listener (demo build without __lightmapperDebug.getDevice)")

    page = selfcheck.get("page") or {}
    if "atlas" not in page:
        print(f"  page: {page or 'missing'}")
        fail("the M6 card did not bake")
    else:
        print(f"  page: {page.get('label')} — atlas {page['atlas'][0]}×{page['atlas'][1]} × {page['slices']} slice(s), "
              f"{page['rayCount']} rays/texel, {page['probeCount']} probes × {page['probeRayCount']} rays, "
              f"{page.get('totalSeconds')} s; warnings {page.get('warnings')}")
        if min(page["atlas"]) < 128 or page["slices"] < 1:
            fail(f"atlas {page['atlas']} × {page['slices']} slice(s)")
        if page["rayCount"] < 32:
            fail(f"ray count {page['rayCount']} is below the low preset")
        if page["probeCount"] < 100:
            fail(f"only {page['probeCount']} light probes")
        if not (page.get("totalSeconds") or 0) > 0:
            fail("no total bake time recorded")

    timings = selfcheck.get("timings") or {}
    if "rows" in timings:
        print("  stages:")
        for row in timings["rows"]:
            print(f"    {row['stage']}: {row['seconds']} s")
    if not timings.get("ok"):
        fail("the stage timings do not cover the pipeline: " + "; ".join(timings.get("fail") or ["missing"]))

    viewer = selfcheck.get("viewer") or {}
    if "meanLuminance" not in viewer:
        print(f"  viewer: {viewer or 'missing'}")
        fail("no viewer frames")
    else:
        print(f"  viewer: mean luminance {viewer['meanLuminance']}/255, left r/g {viewer.get('leftRatio')} "
              f"against right {viewer.get('rightRatio')}, ceiling / floor / frame corner luminance "
              f"{viewer.get('topLuminance')} / {viewer.get('bottomLuminance')} / {viewer.get('cornerLuminance')}, "
              f"sphere at {viewer.get('spherePixels')} changed "
              f"{viewer.get('changed')} px ({viewer.get('changedNearSphere')} near it, mean "
              f"{viewer.get('changedLuminance')}/255), lit vs albedo {viewer.get('albedoDiff')} px")
        if not viewer.get("ok"):
            fail("the viewer's image: " + "; ".join(viewer.get("fail") or []))
        if "albedoDiff" not in viewer:
            fail("the albedo view was not compared")

    trip = selfcheck.get("roundTrip") or {}
    if "fixture" not in trip:
        print(f"  round trip: {trip or 'missing'}")
        fail("no glTF round trip")
    else:
        print(f"  glTF round trip: fixture {trip['fixture']['layout']} {trip['fixture']['triangles']} tris "
              f"[{trip['fixture']['hashes']}]")
        print(f"                  glTF TEXCOORD_1 {trip['gltfUv2']['layout']} {trip['gltfUv2']['triangles']} tris "
              f"[{trip['gltfUv2']['hashes']}], identical {trip.get('uv2Identical')}")
        print(f"                  unwrapped on load: {trip['unwrapped']['layout']} {trip['unwrapped']['triangles']} tris, "
              f"uv2 in 0–1 {trip['unwrapped']['uv2']}, {trip['unwrapped']['unwrapMs']} ms")
        if not trip.get("uv2Identical"):
            fail("the GLB round trip does not reproduce the fixture's acceleration structure")
        if not trip.get("unwrapPlots"):
            fail("the unwrapped scene plots no triangle")
        if not (trip.get("unwrapped") or {}).get("uv2"):
            fail("the unwrapped scene has no valid UV2")
        if not trip.get("unwrapped", {}).get("meshes"):
            fail("the unwrapped scene has no meshes")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=sorted(STAGE_QUERY), default="m2",
                        help="which milestone stage to run (default: m2, the G-buffer)")
    parser.add_argument("--screenshot", default=None, help="download the page screenshot to this path")
    parser.add_argument("--view", default=None,
                        help="with --stage m6: save the viewer's own frame (PNG, offscreen readback) to this path")
    parser.add_argument("--url", default=None,
                        help="check the deployed site at this URL instead of a local build")
    parser.add_argument("--scenes-only", action="store_true",
                        help="with --stage m4 or m5: skip the fixture bake, run only the micro-scenes (about a minute)")
    args = parser.parse_args()
    stage = args.stage
    if args.scenes_only and stage not in ("m4", "m5"):
        sys.exit("--scenes-only applies to --stage m4 and --stage m5 only")

    for var in ("SSH_HOST", "SSH_USER", "SSH_PASSWORD"):
        if var not in os.environ:
            sys.exit(f"{var} is not set — this check needs the verification box (AGENTS.md).")
    dist = os.path.join("demos", "cornell", "dist", "index.html")
    if args.url is None and not os.path.isfile(dist):
        sys.exit("demos/cornell/dist is missing — run `npm run build:demo` first.")

    ssh = paramiko.SSHClient()
    # Hosts already in known_hosts are verified; unknown ones are trusted on
    # first use (the box is reached by name/IP from the environment).
    ssh.load_system_host_keys()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(os.environ["SSH_HOST"], username=os.environ["SSH_USER"],
                password=os.environ["SSH_PASSWORD"], timeout=20)
    try:
        home, _ = rrun(ssh, "echo $HOME")
        remote_dir = posixpath.join(home.strip(), "lightmapper-verify")
        rrun(ssh, f"mkdir -p {remote_dir}")
        require_disk_space(ssh, remote_dir, stage)
        if args.url is None:
            rrun(ssh, f"rm -rf {remote_dir}/docroot && mkdir -p {remote_dir}/docroot")
            with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as tmp:
                tar_path = tmp.name
            with tarfile.open(tar_path, "w:gz") as tar:
                tar.add(os.path.dirname(dist), arcname=".")
            sftp = ssh.open_sftp()
            sftp.put(tar_path, posixpath.join(remote_dir, "demo.tgz"))
            os.unlink(tar_path)
            sftp.close()
            rrun(ssh, f"cd {remote_dir}/docroot && tar xzf ../demo.tgz")
        sftp = ssh.open_sftp()
        with sftp.open(posixpath.join(remote_dir, "drive.py"), "w") as f:
            f.write(REMOTE_DRIVER)
        sftp.close()

        chrome = os.environ.get("CHROME_SHELL_PATH", DEFAULT_CHROME)
        shot_remote = "/tmp/lightmapper-verify.png" if args.screenshot else ""
        scenes_only = stage in ("m4", "m5") and args.scenes_only
        deadline = 1200 if scenes_only else STAGE_DEADLINE[stage]
        selfcheck_js = SELFCHECK_TEXT.get(stage, M2_SELFCHECK_JS)
        out, err = rrun(
            ssh,
            # The driver serves the build itself (in-process, ephemeral port)
            # and drives the browser; one bounded process, nothing left behind.
            "python3 {d}/drive.py '{c}' '{f}' '{b}' '{s}' '{k}' '{root}' '{u}' '{q}' {t}".format(
                d=remote_dir, c=chrome,
                f=json.dumps(FLAGS).replace("'", "'\\''"),
                b=base64.b64encode(poll_js(stage).encode()).decode(),
                s=shot_remote,
                k=base64.b64encode(selfcheck_js.encode()).decode(),
                root=f"{remote_dir}/docroot",
                u=args.url.rstrip("/") + "/" if args.url else "",
                q="" if scenes_only else STAGE_QUERY[stage],  # empty: no autorun bake
                t=deadline,
            ),
            timeout=2 * deadline + 220,
        )
        print(out.strip())
        if err.strip():
            print("remote stderr:", err.strip()[-1500:], file=sys.stderr)

        if args.screenshot and shot_remote:
            sftp = ssh.open_sftp()
            try:
                sftp.get(shot_remote, args.screenshot)
                print(f"screenshot: {args.screenshot}")
            finally:
                sftp.close()
    finally:
        ssh.close()

    if args.url:
        print(f"deployed site: {args.url}")
    result_line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
    if result_line is None:
        sys.exit("FAIL: the page never reported a result")
    state = json.loads(result_line[len("RESULT "):])
    view = ((state.get("selfcheck") or {}).get("view") or {})
    if args.view and view.get("png"):
        import binascii
        b64 = view["png"].split(",", 1)[1]
        with open(args.view, "wb") as f:
            f.write(binascii.a2b_base64(b64))
        print(f"viewer frame: {args.view} ({view.get('width')}×{view.get('height')})")
    status = state.get("status") or ""
    print("status:", status)
    for h in state.get("headings") or []:
        print(" ", h)

    if scenes_only:
        status = "(skipped: --scenes-only)"
    elif stage == "m6":
        # The M6 card's status is its own ("Baked in X s."), and its outputs
        # are captions under the viewer rather than the older cards' headings.
        ok = "aked" in status
    else:
        ok = "baked" in status and bool(state.get("headings"))
        slice_headings = [h for h in state.get("headings") or [] if h.startswith("Atlas slice")]
        for heading in slice_headings:
            try:
                coverage = float(heading.split("coverage ")[1].split("%")[0])
            except (IndexError, ValueError):
                try:
                    coverage = float(heading.split("lit ")[1].split("%")[0])
                except (IndexError, ValueError):
                    coverage = 0.0
            if coverage <= 0.0:
                ok = False
        if not slice_headings and stage != "m6":
            ok = False
        if not ok:
            sys.exit("FAIL: no geometry in the baked atlases (see status above)")

    # Analytic content check.
    selfcheck = state.get("selfcheck") or {}
    if stage == "m2":
        if not check_m2(selfcheck):
            sys.exit("FAIL: baked G-buffer content deviates from the fixture geometry")
        print("PASS: raster coverage + exact wall positions/normals, edge-expansion ring, "
              "and un-occlusion (trace_ray) all match the fixture analytically")
    elif stage == "m3":
        if not check_m3(selfcheck):
            sys.exit("FAIL: direct light deviates from the closed-form expectations")
        print("PASS: direct light matches closed-form expectations on the fixture (omni attenuation law "
              "on the ceiling and front wall, box umbra, no NaNs) and on 9 micro-scenes (directional, hard "
              "shadow, spot cone, range cut-off, transparency, light masks, soft-shadow penumbra, and the "
              "up/down-facing shadow asymmetry pinned as an upstream quirk)")
    elif stage == "m4":
        if not check_m4(selfcheck, scenes_only):
            sys.exit("FAIL: indirect light or light probes deviate from the closed-form expectations")
        print("PASS: indirect light and light probes match closed-form expectations"
              + ("" if scenes_only else " on the fixture (bounce light on every lit texel, colour bleeding "
                 "from the red and green walls, no more than a rim leak outside the closed room)")
              + " and on 23 micro-scenes (27 bake checks): first bounce from a lit wall (one ray chunk, Godot's 128, "
              "bounce energy × exposure, lights traced instead of read), emission gathering, the back-face "
              "and front-face transparency paths, panorama mapping with and without rotation, the f16 "
              "ray-chunk accumulation bit for bit (8, 128 and a short 11th chunk), all four packed layers "
              "of the SH lightmaps, zero bounces, and the SH probes: constant panorama, emissive cube, a "
              "single face, the bounce chain for 0–3 bounces, a transparent shell, a probe behind a wall "
              "(the ray-bias cone, and exactly black beyond it) and a probe over a coplanar face)")
    elif stage == "m5":
        if not check_m5(selfcheck, scenes_only):
            sys.exit("FAIL: a finishing pass deviates from the model of its kernel")
        print("PASS: the finishing passes equal the model of their kernels on 12 micro-scene checks: the "
              "dilate bit for bit (a lit texel takes its left neighbor, §9.11), the JNLM denoiser at three "
              "parameter sets and on SH lightmaps, the seam blend (exactly the predicted fragments under the "
              "depth mask, then the blend), and the shadowmask raw (the slab's footprint), denoised, absent "
              "with its warning, and of the first of two lights"
              + ("" if scenes_only else "; and on the fixture (low quality, one bounce, denoiser on) every "
                   "texel's coverage after the dilate is the predicted one, no NaN/Inf/negative, and the "
                   "denoiser smooths the lightmap"))
    elif stage == "m6":
        if not check_m6(selfcheck):
            sys.exit("FAIL: the M6 demo's bake, viewer or glTF round trip deviates")
        print("PASS: the M6 card baked the Cornell box and its viewer shows it lit by its own lightmap and probes: "
              "the red wall left of the green, a lit ceiling, and a moving dynamic sphere lit by the baked probes "
              "where it was projected. The same scene through glTF — TEXCOORD_1 or unwrapped by the page's xatlas "
              "worker — reproduces the fixture's atlas layout and byte-identical acceleration-structure buffers.")


if __name__ == "__main__":
    main()
