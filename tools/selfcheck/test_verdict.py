#!/usr/bin/env python3
"""Unit tests for the verdict logic of tools/verify-demo-remote.py.

The bake checks themselves need the software-WebGPU verification box; what
CAN run anywhere is the part that turns a self-check report into PASS/FAIL.
That logic once rejected a passing run without saying why (a texel-count
threshold above what the region contains), so it is pinned here, together
with the rule that every failed criterion prints its reason.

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


def verdict(function, report):
    """Run a verdict function on `report`; return (ok, printed output)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok = function(report)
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


if __name__ == "__main__":
    unittest.main()
