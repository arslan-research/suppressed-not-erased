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
import json
import re
import shutil
import sys
import tempfile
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
        self.assertEqual(n_match, 2811)

    def test_deliberately_altered_expected_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            (tmp_root / "data").symlink_to(REPO_ROOT / "data", target_is_directory=True)
            exp_dir = tmp_root / "expected"
            exp_dir.mkdir(parents=True, exist_ok=True)
            exp_obj = json.loads((REPO_ROOT / "expected" / "paper_numbers.json").read_text("utf-8"))
            exp_obj["table2_main_results"]["LFM3-1.7B+Recovery"]["all_10155_tol"] = 99.99
            (exp_dir / "paper_numbers.json").write_text(json.dumps(exp_obj), encoding="utf-8")

            checks, _n_match, n_mismatch = RC.recompute_all(tmp_root)
            self.assertGreaterEqual(n_mismatch, 1)
            mismatched = [c for c in checks if c["status"] == "MISMATCH"]
            self.assertTrue(
                any(c["metric"] == "table2.LFM3-1.7B+Recovery.all_10155_tol" for c in mismatched),
                msg=f"Expected perturbed metric to fail, got {[c['metric'] for c in mismatched]}",
            )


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
        self.assertEqual(len(rec_files), 13)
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
        self.assertEqual(len({r["intervention_id"] for r in s5}), 15)
        self.assertTrue(all(r["base_ok"] in ("0", "1") and r["cand_ok"] in ("0", "1") for r in s5))
        yj = self._rows("yargic_verdicts.csv")
        self.assertTrue(all(r["verdict"] in ("0", "1") and r["judge"] in ("luna", "haiku") for r in yj))

    def test_v4_analyses_and_summary_schemas(self) -> None:
        a4 = self._rows("a4_natural1000.csv")
        self.assertEqual(len(a4), 1000)
        for pfx in ("zs_FunctionGemma-270M", "c2_LFM3-1.7B-v3"):
            for sfx in ("_strict", "_tol", "_fc", "_json_ok", "_schema_ok"):
                self.assertIn(f"{pfx}{sfx}", a4[0])
                self.assertTrue(all(r[f"{pfx}{sfx}"] in ("0", "1") for r in a4))

        a3 = self._rows("a3_tool_vs_cot_688.csv")
        self.assertEqual(len(a3), 688)
        for col in (
            "zs_FunctionGemma-270M_tol",
            "zs_FunctionGemma-270M_strict",
            "cot_FunctionGemma-270M_ok",
            "cot_FunctionGemma-270M_ok1pct",
            "cot_FunctionGemma-270M_trunc",
            "cot_LFM3-1.7B-2048-t4_ok",
            "cot_LFM3-1.7B-2048-t4_ok1pct",
            "cot_LFM3-1.7B-2048-t4_trunc",
        ):
            self.assertIn(col, a3[0])
            self.assertTrue(all(r[col] in ("0", "1") for r in a3))

        wm197 = self._rows("a3_wm197_cot_modes.csv")
        self.assertEqual(len(wm197), 197)
        for m in ("Qwen3.5-2B", "Qwen3.5-0.8B", "MiniCPM5-1B-Q4"):
            for sfx in (
                "_base_cot_ok",
                "_base_above_med",
                "_sft_closed_ok",
                "_sft_think_ok",
                "_sft_think_unclosed",
                "_sft_tool_ok",
            ):
                self.assertIn(f"{m}{sfx}", wm197[0])
                self.assertTrue(all(r[f"{m}{sfx}"] in ("0", "1") for r in wm197))
        for sfx in ("_sft_closed_ok", "_sft_think_ok", "_sft_think_unclosed", "_sft_tool_ok"):
            self.assertIn(f"MiniCPM5-1B-Q5{sfx}", wm197[0])
            self.assertTrue(all(r[f"MiniCPM5-1B-Q5{sfx}"] in ("0", "1") for r in wm197))

        wm461 = self._rows("a3_wm461_cot_modes.csv")
        self.assertEqual(len(wm461), 461)
        self.assertEqual([r["item_id"] for r in wm461], [r["item_id"] for r in a3 if r["regime"] == "word_math"])
        for m in ("MiniCPM5-2B", "LFM3-1.7B"):
            for sfx in ("_base_cot_ok", "_base_above_med", "_sft_closed_ok", "_sft_think_ok", "_sft_think_unclosed", "_sft_tool_ok"):
                self.assertIn(f"{m}{sfx}", wm461[0])
                self.assertTrue(all(r[f"{m}{sfx}"] in ("0", "1") for r in wm461))

        ret = self._rows("s5_lfm3_recovery_retries.csv")
        self.assertEqual(len(ret), 101)
        self.assertTrue(all(r["gold_action"] in ("clarify", "tool_call") for r in ret))
        for col in ("base_ok", "cand_ok", "verbatim_repeat", "false_clarify_flip"):
            self.assertTrue(all(r[col] in ("0", "1") for r in ret))

        b2 = json.loads((REPO_ROOT / "data" / "summary" / "b2_latency_memory.json").read_text("utf-8"))
        mac = b2["apple_silicon_metal_single_slot"]
        for lm in (
            "MiniCPM5-2B",
            "LFM3-1.7B",
            "Qwen3.5-2B",
            "LFM3-1.7B-v3",
            "Qwen3.5-0.8B",
            "MiniCPM5-1B-Q5",
            "MiniCPM5-1B-Q4",
            "FunctionGemma-270M",
            "Qwen3.5-9B",
        ):
            self.assertIsNotNone(mac[lm]["peak_physical_footprint_n20_gb"])
            self.assertEqual(mac[lm]["swaps_n20"], 0)
        self.assertIn("LFM3-1.7B+Recovery", mac)
        self.assertTrue(b2["t4_gpu_matched_688"]["LFM3-1.7B_vs_CoT-2048"]["t4_latency_measured"])
        self.assertIn("q5_export_parity", b2)
        self.assertIn("wm461_cot_latency_tokens", b2)

        gates = json.loads((REPO_ROOT / "data" / "summary" / "dus_gates.json").read_text("utf-8"))
        self.assertIn("LFM3-1.7B+Recovery", gates["vs_v3_reference"])
        self.assertIn("paren_repair_retry_lfm3_vs_lfm3", gates["intervention_comparisons"])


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

    def test_fisher_exact_2x2(self) -> None:
        self.assertEqual(SL.fisher_exact_2x2(0, 0, 0, 0), 1.0)
        self.assertAlmostEqual(SL.fisher_exact_2x2(27, 46, 13, 78), 0.0009558353870537232, places=12)


class TestStandaloneImportIsolation(unittest.TestCase):
    def test_v5_files_and_spearman(self) -> None:
        data = REPO_ROOT / "data"
        with (data / "analyses" / "a3_wm197_qwen_4096.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 197)
        for m in ("Qwen3.5-2B", "Qwen3.5-0.8B"):
            for arm in ("base_cot", "sft_closed", "sft_think", "base_think"):
                self.assertLessEqual({r[f"{m}_{arm}_ok"] for r in rows}, {"0", "1"})
        for name, n in (("a3_wm197_cot_modes.csv", 197), ("a3_wm461_cot_modes.csv", 461)):
            with (data / "analyses" / name).open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), n)
            self.assertIn("LFM3-1.7B_base_think_unclosed", rows[0])
        mem = json.loads((data / "summary" / "b3_memory_settings.json").read_text("utf-8"))
        self.assertEqual(len(mem["models"]), 7)
        self.assertLess(SL.spearman_p(list(range(20)), list(range(20))), 1e-6)
        self.assertGreater(SL.spearman_p([1, 2, 3, 4, 5, 6], [3, 1, 6, 2, 5, 4]), 0.3)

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
            "shutil",
            "stats",
            "sys",
            "tempfile",
            "typing",
            "unittest",
        }
        for py_file in list((REPO_ROOT / "stats").glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")):
            tree = ast.parse(py_file.read_text("utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        if root_mod == "matplotlib" and py_file.name == "figures.py":  # drawing only; every check needs numpy alone
                            continue
                        self.assertIn(root_mod, allowed_roots, msg=f"{py_file.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod == "matplotlib" and py_file.name == "figures.py":
                        continue
                    self.assertIn(root_mod, allowed_roots, msg=f"{py_file.name} imports from {node.module}")


class TestV22(unittest.TestCase):
    def test_new_values_match_paper(self) -> None:
        from stats import recompute_v22

        checks = recompute_v22.run()
        self.assertEqual(len(checks), 127)
        self.assertEqual([c for c in checks if not c[3]], [])


if __name__ == "__main__":
    unittest.main()
