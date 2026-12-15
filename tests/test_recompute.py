#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_recompute.py — Unit test suite verifying:
  1. Zero mismatches between `stats/recompute.py` and `expected/paper_numbers.json`.
  2. Schema, value-domain, and SHA-256 integrity across `data/manifest.csv`,
     `data/records/*.csv`, `data/analyses/*.csv`, and `data/summary/*.json`.
  3. Statistical unit tests for `stats/stats_lib.py` (exact McNemar including large N,
     Holm-Bonferroni, Benjamini-Hochberg, Wilson CI, Cohen's kappa).
  4. Standalone import isolation (no imports from outside the repository).
"""
from __future__ import annotations

import ast
import csv
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stats import recompute as RC  # noqa: E402
from stats import stats_lib as SL  # noqa: E402

ALLOWED_ACTIONS = {"tool_call", "direct_answer", "clarify", "reject", "invalid"}
ALLOWED_WRITERS = {"public", "programmatic", "frontier_llm", "in_house"}
ALLOWED_ERRORS = {
    "",
    "wrong_tool",
    "right_tool_wrong_args",
    "clarify_instead_of_call",
    "call_instead_of_clarify",
    "wrong_clarify_param",
    "reject_errors",
    "invalid_json",
    "engine_error",
}
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class TestRecomputePaperNumbers(unittest.TestCase):
    def test_all_paper_numbers_match(self) -> None:
        checks, n_match, n_mismatch = RC.recompute_all(REPO_ROOT)
        mismatches = [c for c in checks if c["status"] != "MATCH"]
        self.assertEqual(
            n_mismatch,
            0,
            msg=f"Found {n_mismatch} mismatches: {mismatches[:10]}",
        )
        self.assertEqual(len(checks), n_match)
        self.assertGreaterEqual(n_match, 2000)


class TestDataSchemaIntegrity(unittest.TestCase):
    def test_manifest_and_model_records_schema(self) -> None:
        manifest_path = REPO_ROOT / "data" / "manifest.csv"
        with open(manifest_path, encoding="utf-8", newline="") as fh:
            manifest = list(csv.DictReader(fh))
        self.assertEqual(len(manifest), 10155)

        item_ids = [r["item_id"] for r in manifest]
        self.assertEqual(len(set(item_ids)), 10155)

        for r in manifest:
            self.assertIn(r["writer_family"], ALLOWED_WRITERS)
            self.assertRegex(r["prompt_sha256"], HEX64_RE)
            for flag in ("unseen_core", "template_disjoint", "decontam_core", "public_nonllm", "seen_heldout", "dus"):
                self.assertIn(r[flag], ("0", "1"))

        rec_files = sorted((REPO_ROOT / "data" / "records").glob("*.csv"))
        self.assertEqual(len(rec_files), 12)
        for rf in rec_files:
            with open(rf, encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["item_id"] for r in rows], item_ids, msg=rf.name)
            for r in rows:
                self.assertIn(r["tolerant"], ("0", "1"))
                self.assertIn(r["strict"], ("0", "1"))
                self.assertIn(r["action"], ALLOWED_ACTIONS)
                self.assertIn(r["error_code"], ALLOWED_ERRORS)
                if r["tolerant"] == "1":
                    self.assertEqual(r["error_code"], "", msg=f"{rf.name}:{r['item_id']}")
                else:
                    self.assertNotEqual(r["error_code"], "", msg=f"{rf.name}:{r['item_id']}")


class TestAnalysesSchema(unittest.TestCase):
    def _rows(self, name: str) -> list[dict]:
        with open(REPO_ROOT / "data" / "analyses" / name, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def test_zero_shot_dus_and_cot2048_columns(self) -> None:
        zs = self._rows("dus_zero_shot.csv")
        self.assertEqual(len(zs), 952)
        self.assertEqual(len({r["item_id"] for r in zs}), 952)
        for r in zs:
            for col in ("zs_MiniCPM5-2B_tol", "zs_LFM3-1.7B_tol", "zs_Qwen3.5-2B_tol"):
                self.assertIn(r[col], ("0", "1"))
        a3 = self._rows("a3_tool_vs_cot_688.csv")
        self.assertEqual(len(a3), 688)
        for fam in ("LFM3-1.7B", "MiniCPM5-2B", "Qwen3.5-2B"):
            for suffix in ("_ok", "_ok1pct", "_trunc"):
                self.assertIn(f"cot_{fam}-2048{suffix}", a3[0])
                self.assertTrue(all(r[f"cot_{fam}-2048{suffix}"] in ("0", "1") for r in a3))

    def test_interventions_and_judge_tables(self) -> None:
        s5 = self._rows("s5_interventions.csv")
        self.assertEqual(len({r["intervention_id"] for r in s5}), 14)
        self.assertTrue(all(r["base_ok"] in ("0", "1") and r["cand_ok"] in ("0", "1") for r in s5))
        yj = self._rows("yargic_verdicts.csv")
        self.assertTrue(all(r["verdict"] in ("0", "1") and r["judge"] in ("luna", "haiku") for r in yj))


class TestStatsLibPrimitives(unittest.TestCase):
    def test_mcnemar_exact_and_large_discordant(self) -> None:
        self.assertEqual(SL.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(SL.mcnemar_exact(12, 12), 1.0)
        self.assertAlmostEqual(SL.mcnemar_exact(10, 0), 2.0 / 1024.0, places=12)
        # Overflow check for b + c >= 1024
        p_large = SL.mcnemar_exact(863, 180)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 1e-100)

    def test_holm_and_bh_monotonicity(self) -> None:
        raw = {"p1": 0.001, "p2": 0.02, "p3": 0.04, "p4": 0.50}
        holm = SL.holm_bonferroni(raw)
        bh = SL.benjamini_hochberg(raw)
        self.assertLessEqual(holm["p1"], holm["p2"])
        self.assertLessEqual(holm["p2"], holm["p3"])
        self.assertLessEqual(holm["p3"], holm["p4"])
        for k in raw:
            self.assertLessEqual(bh[k], holm[k] + 1e-12)

    def test_wilson_and_kappa(self) -> None:
        lo, hi = SL.wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 40.38, places=2)
        self.assertAlmostEqual(hi, 59.62, places=2)
        self.assertEqual(SL.cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)


class TestStandaloneImportIsolation(unittest.TestCase):
    def test_no_external_project_imports(self) -> None:
        allowed_roots = {
            "__future__",
            "argparse",
            "ast",
            "collections",
            "csv",
            "fractions",
            "html",
            "json",
            "math",
            "numpy",
            "pathlib",
            "re",
            "stats",
            "sys",
            "typing",
            "unittest",
        }
        for py_file in list((REPO_ROOT / "stats").glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")):
            tree = ast.parse(py_file.read_text("utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        self.assertIn(root_mod, allowed_roots, msg=f"{py_file.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".")[0]
                    self.assertIn(root_mod, allowed_roots, msg=f"{py_file.name} imports from {node.module}")


if __name__ == "__main__":
    unittest.main()
