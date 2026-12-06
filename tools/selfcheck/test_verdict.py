#!/usr/bin/env python3
"""Unit tests for the verdict logic of tools/verify-demo-remote.py.

The bake checks themselves need the software-WebGPU verification box; what
CAN run anywhere is the part that turns a self-check report into PASS/FAIL.
That logic once rejected a passing run without saying why (a texel-count
threshold above what the region contains), so it is pinned here, together
with the rule that every failed criterion prints its reason. For M4 the
same goes for the probe bookkeeping: the first fixture classification
counted the lattice probes inside the solid boxes as "inside the room" and
would have failed a correct bake for their being black.

Run: python3 -m unittest tools.selfcheck.test_verdict   (or directly)
"""

import contextlib
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path

# The script imports paramiko for the SSH transport at module level; the
# verdict functions never touch it, and CI's Python has no paramiko.
sys.modules.setdefault("paramiko", types.ModuleType("paramiko"))

_SCRIPT = Path(__file__).resolve().parents[1] / "verify-demo-remote.py"
_spec = importlib.util.spec_from_file_location("verify_demo_remote", _SCRIPT)
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)


def verdict(function, report, **options):
    """Run a verdict function on `report`; return (ok, printed output)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok = function(report, **options)
    return ok, out.getvalue()


def region(checked, mismatches=0, **extra):
    return {"checked": checked, "skipped": 1, "mismatches": mismatches, "maxRel": 0.0, "worst": None, **extra}


def scene(**extra):
    base = {"note": "n", "atlas": [256, 256], "rayCount": 128, "ok": True,
            "lightmap": {"checked": 100, "skipped": 1, "mismatches": 0, "maxRel": 0.0, "worst": None}}
    base.update(extra)
    return base


def m3_report():
    """A report in the exact shape tools/selfcheck/m3-direct-light.js produces, all green."""
    return {
        "gpuErrors": [],
        "fixture": {
            "rayCount": 32, "atlas": [1024, 512], "slices": 2,
            "sweep0": {"label": "lightmap slice 0", "lit": 214753, "bad": 0, "worst": None},
            "sweep1": {"label": "lightmap slice 1", "lit": 183027, "bad": 0, "worst": None},
            "ceilingLit": region(58081), "frontWallUmbra": region(1548), "frontWallLit": region(44929),
            "minChecked": {"ceilingLit": 50000, "frontWallUmbra": 1000, "frontWallLit": 20000},
        },
        "scenes": {name: scene() for name in (
            "directionalFloor", "directionalShadow", "spot", "omniRange", "transparent",
            "lightMasks", "upFacingShadow", "downFacingNoShadow", "softShadow")},
    }


def lightmap_scene(**extra):
    """A light-map micro-scene as m4-indirect-light.js reports it (169 = 13 × 13 texels)."""
    base = {"note": "n", "variant": "singleChunk", "atlas": [64, 64], "rayCount": 512, "ok": True,
            "lightmap": {"checked": 169, "mismatches": 0, "zMean": [2.9, 2.9, -2.5], "maxAbsZ": 2.5,
                         "meanGot": [0.459, 0.215, 0.527], "meanWant": [0.458, 0.215, 0.528],
                         "maxRelMean": 0.0024, "worst": None, "ok": True}}
    base.update(extra)
    return base


def probe_bake(**extra):
    """One probe bake (nine SH coefficients) as m4-indirect-light.js reports it."""
    base = {"checked": 9, "mismatches": 0, "zMean": [0.5, 0.5, 0.5], "maxAbsZ": 2.8, "worst": None, "ok": True}
    base.update(extra)
    return base


def m4_report():
    """A report in the exact shape tools/selfcheck/m4-indirect-light.js produces, all green.

    The fixture numbers are the verification box's run (low quality, one
    bounce; atlas 1024×512 × 2 slices; the subdiv-8 lattice of 406 probes:
    126 in the room's air, 16 inside the solid boxes, 147 within twice the
    ray bias of the room and 117 clear of it). Nothing outside the room is
    exactly black — leaks through the ray bias and the walls' rim bands — so
    the report carries each group's largest coefficient and the room's
    median L0 to compare them against.
    """
    scenes = {}
    for name in ("litWall:singleChunk", "litWall:defaults", "litWall:energyExposure", "litWall:tracedLights",
                 "emissivePanel", "backPane", "frontPane", "envBands:identity", "envBands:halfTurned",
                 "envChunked:low", "envChunked:high", "envChunked:odd", "envSplit",
                 "shLightmaps:up", "shLightmaps:halfTurned"):
        scenes[name] = lightmap_scene()
    scenes["zeroBounces"] = {"ok": True, "unequalLit": 0, "lit": 1186}
    for name, bakes in (("probeUniformEnv", ("uniform",)), ("probeEmissiveCube", ("cube",)),
                        ("probeSingleFace", ("topFace",)), ("probeTransparentCube", ("transparentCube",)),
                        ("probeBiasThroughWall", ("near", "clear")),
                        ("probeCoplanarFloor", ("throughTheBottom",))):
        scenes[name] = {"note": "n", "bakes": {bake: probe_bake() for bake in bakes}, "ok": True}
    scenes["probeSingleFace"]["bakes"]["topFace"]["solidAngle"] = 2.09441
    scenes["probeBiasThroughWall"]["bakes"]["near"]["sphereFraction"] = 0.07052
    scenes["probeBiasThroughWall"]["bakes"]["clear"]["largest"] = 0
    scenes["probeCoplanarFloor"]["bakes"]["throughTheBottom"]["sphereFraction"] = 0.0979
    scenes["probePlatesChain"] = {"note": "n", "bakes": {f"bounces{b}": probe_bake() for b in range(4)}, "ok": True}
    return {
        "gpuErrors": [],
        "fixture": {
            "rayCount": 32, "atlas": [1024, 512], "slices": 2,
            "sweepTotal0": {"lit": 214753, "bad": 0, "worst": None},
            "sweepDirect0": {"lit": 214753, "bad": 0, "worst": None},
            "sweepTotal1": {"lit": 183027, "bad": 0, "worst": None},
            "sweepDirect1": {"lit": 183027, "bad": 0, "worst": None},
            "indirect": {"lit": 397780, "negative": 0, "mean": [0.429, 0.387, 0.316]},
            # The room's own light is warm: the middle of the floor reads
            # r/g 1.12; the strips by the walls 1.50 and 0.89.
            "nearRed": {"texels": 3072, "dark": 0, "meanIndirect": [0.468, 0.313, 0.254]},
            "centre": {"texels": 2183, "dark": 0, "meanIndirect": [0.549, 0.49, 0.389]},
            "nearGreen": {"texels": 2952, "dark": 0, "meanIndirect": [0.348, 0.392, 0.268]},
            "ceiling": {"texels": 61009, "dark": 0, "meanIndirect": [0.654, 0.588, 0.478]},
            "probes": {"count": 406, "inside": 126, "insideDark": 0, "solid": 16, "solidLargest": 0.019,
                       "outsideClear": 117, "clearLargest": 0.0228, "outsideNear": 147, "nearLargest": 0.494,
                       "nonFinite": 0, "roomMedian": 0.543,
                       "redSideR": 23.23, "redSideG": 17.759, "greenSideG": 21.11, "greenSideR": 18.308,
                       "rayCount": 64, "bias": 0.01, "reach": 0.02002},
        },
        "gbar": 0.83334,
        "pRight": 0.25001,
        "scenes": scenes,
    }


LIGHTMAP_SCENES = ("litWall:singleChunk", "litWall:defaults", "litWall:energyExposure", "litWall:tracedLights",
                   "emissivePanel", "backPane", "frontPane", "envBands:identity", "envBands:halfTurned",
                   "envChunked:low", "envChunked:high", "envChunked:odd", "envSplit",
                   "shLightmaps:up", "shLightmaps:halfTurned")


class CheckM4(unittest.TestCase):
    def test_green_report_passes_and_scene_list_matches_the_harness(self):
        report = m4_report()
        self.assertEqual(set(report["scenes"]), set(verify.M4_SCENES))
        # 23 scenes; one of them (probeBiasThroughWall) bakes twice.
        self.assertEqual(len(verify.M4_SCENES), 23)
        ok, out = verdict(verify.check_m4, report)
        self.assertTrue(ok, out)
        self.assertNotIn("✗", out)
        self.assertIn("micro-scenes (23):", out)
        self.assertIn("147 within twice the ray bias (0.01) of the room", out)
        self.assertIn("117 clear of it", out)
        self.assertIn("median L0 0.543", out)
        self.assertIn("r/g 1.50 by the red wall, 1.12 in the middle, 0.89 by the green wall", out)
        self.assertIn("r/g 1.31 on the red side, 0.87 on the green side", out)

    def test_scenes_only_passes_without_a_fixture_and_names_the_skip(self):
        report = m4_report()
        report["fixture"] = {"skipped": "no autorun result (window.__lightmapperLastIndirectLight)"}
        ok, out = verdict(verify.check_m4, report, scenes_only=True)
        self.assertTrue(ok, out)
        self.assertIn("fixture: skipped — no autorun result", out)
        # … but a missing fixture is a failure of the full run.
        ok, out = verdict(verify.check_m4, m4_report() | {"fixture": {"skipped": "x"}})
        self.assertFalse(ok)
        self.assertIn("fixture: {'skipped': 'x'}", out)

    def test_every_failed_criterion_prints_its_reason(self):
        def report_with(mutate):
            if isinstance(mutate, dict):
                return mutate
            report = m4_report()
            mutate(report)
            return report

        fixture = lambda r: r["fixture"]  # noqa: E731
        probes = lambda r: r["fixture"]["probes"]  # noqa: E731
        cases = [
            ("no report", {}, "self-check:"),
            ("harness error", {"error": "no debug hook (window.__lightmapperDebug)"}, "self-check:"),
            ("NaN in the lightmap", lambda r: fixture(r)["sweepTotal0"].update(bad=2), "sweepTotal 0: 2 bad texels"),
            ("NaN in the direct light", lambda r: fixture(r)["sweepDirect0"].update(bad=1), "sweepDirect 0: 1 bad texels"),
            ("too few lit", lambda r: fixture(r)["sweepTotal0"].update(lit=90000), "90000 lit (needs"),
            ("negative indirect", lambda r: fixture(r)["indirect"].update(negative=4), "4 negative texels"),
            ("region too small", lambda r: fixture(r)["nearRed"].update(texels=900), "nearRed: only 900 texels"),
            ("region dark", lambda r: fixture(r)["ceiling"].update(dark=7), "ceiling: 7 lit texels received no bounce light"),
            # The room's light is warm: an absolute tint is no evidence of
            # bleeding. The strip by the red wall only counts if it is redder
            # than BOTH controls (the middle, the other strip).
            ("no red bleeding", lambda r: fixture(r)["nearRed"].update(meanIndirect=[0.6, 0.535, 0.4]),
             "nearRed: no colour bleeding from the red wall — r/g 1.12 against 1.12"),
            ("red strip only matches the other strip",
             lambda r: fixture(r)["nearRed"].update(meanIndirect=[0.62, 0.5, 0.4]),
             "nearRed: no colour bleeding"),
            ("no green bleeding", lambda r: fixture(r)["nearGreen"].update(meanIndirect=[0.55, 0.49, 0.39]),
             "nearGreen: no colour bleeding from the green wall — r/g 1.12 against 1.12"),
            ("unlit strip", lambda r: fixture(r)["centre"].update(meanIndirect=[0.0, 0.0, 0.0]),
             "centre: no indirect light to compare"),
            ("no probes", lambda r: fixture(r).update(probes={"error": "the bake returned no probes"}), "probes:"),
            ("too few probes", lambda r: probes(r).update(count=12), "only 12 (expected the subdiv-8 lattice"),
            ("light through the walls",
             lambda r: probes(r).update(clearLargest=0.3),
             "a probe clear of the room reaches 0.3 — more than a rim leak"),
            ("box probe as bright as the room",
             lambda r: probes(r).update(solidLargest=0.6),
             "a probe inside a solid box is as bright as the room's median (0.6 vs 0.543)"),
            ("too few probes clear of the room", lambda r: probes(r).update(outsideClear=40),
             "only 40 clear of the room"),
            ("too few probes in the room", lambda r: probes(r).update(inside=40), "only 40 in the room's air"),
            ("probe in the room dark", lambda r: probes(r).update(insideDark=1),
             "1 probes inside the room see no light"),
            ("probe NaN", lambda r: probes(r).update(nonFinite=1), "1 probes with non-finite coefficients"),
            # 1.15× the other side: with the green side at r/g 0.87, the red
            # side needs r/g ≥ 1.0.
            ("probe red side not red", lambda r: probes(r).update(redSideR=18.0, redSideG=18.3),
             "red side of the room is not 1.15× redder than the green side (r/g 0.98 vs 0.87)"),
            ("probe green side not green", lambda r: probes(r).update(greenSideG=16.0, greenSideR=18.3),
             "green side of the room is not 1.15× greener than the red side"),
            ("probe side unlit", lambda r: probes(r).update(redSideR=0.0, redSideG=0.0),
             "a side of the room sums to no L0"),
            ("scene missing", lambda r: r["scenes"].pop("envSplit"),
             "envSplit: the self-check did not report this scene"),
            ("quirk scene missing", lambda r: r["scenes"].pop("probeCoplanarFloor"),
             "probeCoplanarFloor: the self-check did not report this scene"),
            ("scene bake failed", lambda r: r["scenes"]["backPane"].update({"ok": False, "error": "device lost"}),
             "backPane: FAILED — device lost"),
            ("g-buffer layout mismatch",
             lambda r: r["scenes"]["frontPane"].update(
                 {"ok": False, "error": "the G-buffer bake laid the atlas out differently from the lightmap bake"}),
             "frontPane: FAILED — the G-buffer bake laid the atlas out differently"),
            ("scene disagrees", lambda r: r["scenes"]["litWall:defaults"].update(ok=False),
             "litWall:defaults: the kernel disagrees with the closed-form expectation"),
            ("scene checked nothing", lambda r: r["scenes"]["emissivePanel"]["lightmap"].update(checked=12),
             "emissivePanel: only 12 texels checked"),
            ("zero bounces differ", lambda r: r["scenes"]["zeroBounces"].update(ok=False, unequalLit=3),
             "zeroBounces: with 0 bounces the lightmap must equal the direct light (3 of"),
            ("probe bake failed", lambda r: r["scenes"]["probeSingleFace"]["bakes"].__setitem__(
                "topFace", {"ok": False, "error": "the bake returned no probes"}),
             "topFace: FAILED — the bake returned no probes"),
            ("probe bake disagrees", lambda r: r["scenes"]["probePlatesChain"]["bakes"]["bounces2"].update(ok=False),
             "probePlatesChain/bounces2: the probe coefficients disagree"),
            ("uncaptured GPU error", lambda r: r.update(gpuErrors=["out of memory"]),
             "uncaptured GPU error during the micro-scene bakes: out of memory"),
            ("no error listener", lambda r: r.pop("gpuErrors"), "no GPU error listener"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label):
                ok, out = verdict(verify.check_m4, report_with(mutate))
                self.assertFalse(ok)
                self.assertIn(needle, out)


class CheckM3(unittest.TestCase):
    def test_green_report_passes_without_a_failed_line(self):
        report = m3_report()
        report["scenes"]["softShadow"]["penumbra"] = {
            "tolerance": 0.22, "exact": 448, "maxDev": 0.0986, "meanDev": -0.0035,
            "profile": [[y, 57 + x, -0.2 + 0.04 * x, 0.5, 0.5] for y in range(61, 68) for x in range(12)],
        }
        ok, out = verdict(verify.check_m3, report)
        self.assertTrue(ok, out)
        self.assertNotIn("✗", out)
        self.assertIn("micro-scenes (9):", out)

    def test_every_failed_criterion_prints_its_reason(self):
        def report_with(mutate):
            if isinstance(mutate, dict):  # a whole report, not a mutation
                return mutate
            report = m3_report()
            mutate(report)
            return report

        cases = [
            ("no report", {}, "self-check:"),
            ("missing fixture", lambda r: r.update(fixture={"skipped": "x"}), "fixture: {'skipped': 'x'}"),
            ("NaN sweep", lambda r: r["fixture"]["sweep1"].update(bad=2), "2 bad texels"),
            ("too few lit", lambda r: r["fixture"]["sweep0"].update(lit=10), "10 lit (needs"),
            ("mismatch", lambda r: r["fixture"]["ceilingLit"].update(mismatches=3), "ceilingLit: 3 mismatches"),
            ("too few texels", lambda r: r["fixture"]["frontWallUmbra"].update(checked=900),
             "only 900 texels checked (needs ≥ 1000)"),
            ("scene disagrees", lambda r: r["scenes"]["spot"].update(ok=False), "spot: kernel disagrees"),
            ("scene threw", lambda r: r["scenes"]["spot"].update({"error": "device lost"}),
             "spot: FAILED — device lost"),
            ("scene checked nothing", lambda r: r["scenes"]["spot"]["lightmap"].update(checked=0),
             "spot: only 0 texels checked"),
            ("uncaptured GPU error", lambda r: r.update(gpuErrors=["out of memory"]),
             "uncaptured GPU error during the micro-scene bakes: out of memory"),
            ("no error listener", lambda r: r.pop("gpuErrors"), "no GPU error listener"),
        ]
        for label, mutate, needle in cases:
            with self.subTest(label):
                ok, out = verdict(verify.check_m3, report_with(mutate))
                self.assertFalse(ok)
                self.assertIn(needle, out)

    def test_penumbra_bias_and_short_profile_fail(self):
        report = m3_report()
        report["scenes"]["softShadow"]["penumbra"] = {
            "tolerance": 0.22, "exact": 10, "maxDev": 0.1, "meanDev": 0.12,
            "profile": [[1, 1, 0.0, 0.5, 0.62]] * 3,
        }
        ok, out = verdict(verify.check_m3, report)
        self.assertFalse(ok)
        self.assertIn("biased by +0.1200", out)
        self.assertIn("only 1 columns", out)


class CheckM2(unittest.TestCase):
    def test_missing_self_check_fails(self):
        for report in ({}, {"error": "no result"}):
            ok, _ = verdict(verify.check_m2, report)
            self.assertFalse(ok)


class QueryAndPoll(unittest.TestCase):
    def test_stage_selects_the_demo_hook_and_polls_that_stages_status(self):
        self.assertEqual(verify.STAGE_QUERY["m2"], "autorun")
        self.assertIn("autorun=m3", verify.STAGE_QUERY["m3"])
        poll = verify.poll_js("m3")
        self.assertIn("pick('m3-status')", poll)
        self.assertIn("#m3-output h3", poll)
        self.assertEqual(verify.poll_js("m2").count("m2"), 2)

    def test_the_m3_self_check_is_loaded_and_awaitable(self):
        self.assertTrue(verify.M3_SELFCHECK_JS.lstrip().startswith("//"))
        self.assertIn("(async () => {", verify.M3_SELFCHECK_JS)
        self.assertIn("report.gpuErrors", verify.M3_SELFCHECK_JS)

    def test_m4_stage_polls_the_m4_card_and_loads_its_self_check(self):
        self.assertEqual(verify.STAGE_QUERY["m4"], "autorun=m4&quality=low&bounces=1")
        poll = verify.poll_js("m4")
        self.assertIn("pick('m4-status')", poll)
        self.assertIn("#m4-output h3", poll)
        self.assertTrue(verify.M4_SELFCHECK_JS.lstrip().startswith("// Analytic self-check of the M4"))
        self.assertIn("(async () => {", verify.M4_SELFCHECK_JS)
        self.assertIn("report.gpuErrors", verify.M4_SELFCHECK_JS)
        # The fixture part reads the autorun's result; the micro-scenes bake
        # through the debug hook, G-buffer included (ray origins, §9.8).
        self.assertIn("__lightmapperLastIndirectLight", verify.M4_SELFCHECK_JS)
        self.assertIn("bakeGBuffer", verify.M4_SELFCHECK_JS)
        # A full run needs longer than the micro-scenes alone.
        self.assertGreater(verify.STAGE_DEADLINE["m4"], verify.STAGE_DEADLINE["m3"])


if __name__ == "__main__":
    unittest.main()
