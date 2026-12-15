#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
recompute.py — Recompute all reported paper accuracies, confidence intervals,
paired McNemar tests, cluster bootstraps, DUS scores, and judge agreement metrics
from `data/` alone, comparing every number against `expected/paper_numbers.json`.

Usage:
    python stats/recompute.py [--quiet]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stats import stats_lib as SL  # noqa: E402

PRIMARY_11_MODELS: list[str] = [
    "DeepSeek-V4.1-Flash",
    "Gemma-4-31B",
    "Qwen3.5-9B",
    "MiniCPM5-2B",
    "LFM3-1.7B",
    "Qwen3.5-2B",
    "LFM3-1.7B-v3",
    "Qwen3.5-0.8B",
    "MiniCPM5-1B-Q5",
    "MiniCPM5-1B-Q4",
    "FunctionGemma-270M",
]

DEVICE_7_MODELS: list[str] = [
    "MiniCPM5-2B",
    "LFM3-1.7B",
    "Qwen3.5-2B",
    "LFM3-1.7B-v3",
    "Qwen3.5-0.8B",
    "MiniCPM5-1B-Q4",
    "FunctionGemma-270M",
]

ERROR_CODES_8: tuple[str, ...] = (
    "wrong_tool",
    "right_tool_wrong_args",
    "clarify_instead_of_call",
    "call_instead_of_clarify",
    "wrong_clarify_param",
    "reject_errors",
    "invalid_json",
    "engine_error",
)

CORE_LANGS_6: tuple[str, ...] = ("en", "es", "de", "fr", "it", "ar")

# component keys of the builder/analysis files (Turkish internal names) -> keys of stats_lib.compute_dus_and_bootstrap
_ZS_COMP_MAP = {"karar": "decision", "taze": "fresh", "birim_cevirme": "units_conv", "kisa": "short", "cok_tur": "multiturn", "kapsama": "coverage"}
CUSTOM_F4_SUITES: frozenset[str] = frozenset({"karsit", "f4b", "f4c", "f4d", "gunluk"})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _acc(vals: list[int]) -> float:
    return round(100.0 * sum(vals) / len(vals), 2) if vals else 0.0


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) is bool(b)
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _fmt_val(v: Any) -> str:
    if isinstance(v, float):
        if 0.0 < abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:.4f}" if round(v, 2) != round(v, 4) else f"{v:.2f}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_val(x) for x in v) + "]"
    return str(v)


def recompute_all(repo_root: Path = REPO_ROOT) -> tuple[list[dict[str, Any]], int, int]:
    """Recompute all metrics from `data/` and compare with `expected/paper_numbers.json`."""
    data_dir = repo_root / "data"
    expected = json.loads((repo_root / "expected" / "paper_numbers.json").read_text("utf-8"))
    cfg = expected["bootstrap_config"]
    seed = int(cfg["seed"])
    b_uc = int(cfg["unseen_core_cluster_boot_B"])
    b_dus = int(cfg["dus_cluster_boot_B"])
    b_item = int(cfg["paired_item_boot_B"])
    b_c4 = int(cfg["decontam_core_1b_q5_cluster_boot_B"])

    manifest = _read_csv(data_dir / "manifest.csv")
    manifest_by_id = {r["item_id"]: r for r in manifest}

    all_models_12 = PRIMARY_11_MODELS + ["MiniCPM5-2B+Recovery"]
    records: dict[str, dict[str, dict[str, str]]] = {}
    tol_by_model: dict[str, dict[str, int]] = {}
    str_by_model: dict[str, dict[str, int]] = {}
    for m in all_models_12:
        m_rows = _read_csv(data_dir / "records" / f"{m}.csv")
        records[m] = {r["item_id"]: r for r in m_rows}
        tol_by_model[m] = {r["item_id"]: int(r["tolerant"]) for r in m_rows}
        str_by_model[m] = {r["item_id"]: int(r["strict"]) for r in m_rows}

    checks: list[dict[str, Any]] = []

    def check(metric_key: str, got: Any, exp: Any) -> None:
        ok = _values_equal(got, exp)
        checks.append(
            {
                "metric": metric_key,
                "recomputed": got,
                "expected": exp,
                "status": "MATCH" if ok else "MISMATCH",
            }
        )

    # ------------------------------------------------------------------
    # 1. Split and cluster counts (Table 1)
    # ------------------------------------------------------------------
    uc_rows = [r for r in manifest if int(r["unseen_core"]) == 1]
    ua_rows = [r for r in manifest if int(r["unseen_all"]) == 1]
    td_rows = [r for r in manifest if int(r["template_disjoint"]) == 1]
    c4_rows = [r for r in manifest if int(r["decontam_core"]) == 1]
    pub_rows = [r for r in manifest if int(r["public_nonllm"]) == 1]
    sh_rows = [r for r in manifest if int(r["seen_heldout"]) == 1]
    cd_rows = [r for r in manifest if int(r["custom_dev"]) == 1]
    tr_rows = [r for r in manifest if int(r["tr_ood"]) == 1]
    p9_rows = [r for r in manifest if int(r["para9"]) == 1]
    eo_rows = [r for r in manifest if int(r["en_only"]) == 1]
    dus_rows = [r for r in manifest if int(r["dus"]) == 1]

    sc_exp = expected["split_counts"]
    check("splits.all_18_exams", len(manifest), sc_exp["all_18_exams"])
    check("splits.unseen_core", len(uc_rows), sc_exp["unseen_core"])
    check(
        "splits.unseen_core_clusters",
        len({r["cluster_id"] for r in uc_rows}),
        sc_exp["unseen_core_clusters"],
    )
    check("splits.template_disjoint", len(td_rows), sc_exp["template_disjoint"])
    check("splits.decontam_core", len(c4_rows), sc_exp["decontam_core"])
    check(
        "splits.decontam_core_clusters",
        len({r["cluster_id"] for r in c4_rows}),
        sc_exp["decontam_core_clusters"],
    )
    check("splits.public_nonllm", len(pub_rows), sc_exp["public_nonllm"])
    check("splits.seen_heldout", len(sh_rows), sc_exp["seen_heldout"])
    check("splits.custom_dev", len(cd_rows), sc_exp["custom_dev"])
    check("splits.tr_ood", len(tr_rows), sc_exp["tr_ood"])
    check("splits.para9", len(p9_rows), sc_exp["para9"])
    check("splits.en_only", len(eo_rows), sc_exp["en_only"])
    check("splits.dus_items", len(dus_rows), sc_exp["dus_items"])
    check(
        "splits.dus_clusters",
        len({r["dus_cluster_id"] for r in dus_rows}),
        sc_exp["dus_clusters"],
    )

    # ------------------------------------------------------------------
    # 2. Table 2: Main results, 3,109-cluster CIs, DUS & 105-cluster CIs
    # ------------------------------------------------------------------
    uc_cids = [r["cluster_id"] for r in uc_rows]
    uc_scores_11 = {
        m: [tol_by_model[m][r["item_id"]] for r in uc_rows] for m in PRIMARY_11_MODELS
    }
    n_cl_uc, uc_draws, uc_ci95 = SL.natural_cluster_draws(
        uc_cids, uc_scores_11, n_boot=b_uc, seed=seed
    )
    assert n_cl_uc == 3109

    dus_summary_12, dus_draws_12 = SL.compute_dus_and_bootstrap(
        manifest, tol_by_model, n_boot=b_dus, seed=seed
    )

    t2_exp = expected["table2_main_results"]
    for m in PRIMARY_11_MODELS:
        me = t2_exp[m]
        check(f"table2.{m}.unseen_core_tol", _acc(uc_scores_11[m]), me["unseen_core_tol"])
        check(f"table2.{m}.unseen_core_ci95", uc_ci95[m], me["unseen_core_ci95"])
        check(
            f"table2.{m}.unseen_core_strict",
            _acc([str_by_model[m][r["item_id"]] for r in uc_rows]),
            me["unseen_core_strict"],
        )
        check(
            f"table2.{m}.template_disjoint_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in td_rows]),
            me["template_disjoint_tol"],
        )
        check(
            f"table2.{m}.decontam_core_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in c4_rows]),
            me["decontam_core_tol"],
        )
        check(
            f"table2.{m}.public_nonllm_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in pub_rows]),
            me["public_nonllm_tol"],
        )
        check(
            f"table2.{m}.seen_heldout_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in sh_rows]),
            me["seen_heldout_tol"],
        )
        check(
            f"table2.{m}.all_10155_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in manifest]),
            me["all_10155_tol"],
        )
        check(
            f"table2.{m}.all_10155_strict",
            _acc([str_by_model[m][r["item_id"]] for r in manifest]),
            me["all_10155_strict"],
        )
        check(f"table2.{m}.dus", dus_summary_12[m]["dus"], me["dus"])
        check(f"table2.{m}.dus_ci95", dus_summary_12[m]["dus_ci95"], me["dus_ci95"])
        for ck, cv in me["dus_components"].items():
            check(f"table2.{m}.dus_comp.{ck}", dus_summary_12[m]["components"][ck], cv)

    # MiniCPM5-2B+Recovery row in Table 2
    m_rec = "MiniCPM5-2B+Recovery"
    me_rec = t2_exp[m_rec]
    uc_rec_acc = _acc([tol_by_model[m_rec][r["item_id"]] for r in uc_rows])
    uc_base_acc = _acc(uc_scores_11["MiniCPM5-2B"])
    check(f"table2.{m_rec}.unseen_core_tol", uc_rec_acc, me_rec["unseen_core_tol"])
    check(
        f"table2.{m_rec}.unseen_core_delta_pp",
        round(uc_rec_acc - uc_base_acc, 2),
        me_rec["unseen_core_delta_pp"],
    )
    check(
        f"table2.{m_rec}.unseen_core_strict",
        _acc([str_by_model[m_rec][r["item_id"]] for r in uc_rows]),
        me_rec["unseen_core_strict"],
    )
    check(
        f"table2.{m_rec}.decontam_core_tol",
        _acc([tol_by_model[m_rec][r["item_id"]] for r in c4_rows]),
        me_rec["decontam_core_tol"],
    )
    check(
        f"table2.{m_rec}.seen_heldout_tol",
        _acc([tol_by_model[m_rec][r["item_id"]] for r in sh_rows]),
        me_rec["seen_heldout_tol"],
    )
    check(
        f"table2.{m_rec}.all_10155_tol",
        _acc([tol_by_model[m_rec][r["item_id"]] for r in manifest]),
        me_rec["all_10155_tol"],
    )
    check(f"table2.{m_rec}.dus", dus_summary_12[m_rec]["dus"], me_rec["dus"])

    # ------------------------------------------------------------------
    # 3. A1 Pairwise McNemar & 3,109-cluster bootstrap + A2 Pairwise DUS
    # ------------------------------------------------------------------
    dev7_pairs = SL.pairwise_binary_matrix(
        uc_scores_11,
        DEVICE_7_MODELS,
        cluster_draws=uc_draws,
        n_boot_item=b_item,
        n_boot_cluster=b_uc,
        seed=seed,
    )
    dev7_by_pair = {(r["a"], r["b"]): r for r in dev7_pairs}
    for exp_p in expected["a1_pairwise_mcnemar"]["unseen_core_tolerant_device7"]:
        got_p = dev7_by_pair[(exp_p["a"], exp_p["b"])]
        tag = f"a1_mcnemar.dev7.{exp_p['a']}_vs_{exp_p['b']}"
        for fld in (
            "diff_pp",
            "ci95_pp",
            "a_only",
            "b_only",
            "p_mcnemar",
            "p_holm",
            "q_bh",
            "cluster_ci95_pp",
            "p_cluster_boot",
            "p_cluster_holm",
        ):
            check(f"{tag}.{fld}", got_p[fld], exp_p[fld])

    all11_order = sorted(
        PRIMARY_11_MODELS, key=lambda m: _acc(uc_scores_11[m]), reverse=True
    )
    all11_pairs = SL.pairwise_binary_matrix(
        uc_scores_11,
        all11_order,
        cluster_draws=uc_draws,
        n_boot_item=b_item,
        n_boot_cluster=b_uc,
        seed=seed,
    )
    all11_by_pair = {(r["a"], r["b"]): r for r in all11_pairs}
    for exp_p in expected["a1_pairwise_mcnemar"]["unseen_core_tolerant_all11"]:
        got_p = all11_by_pair[(exp_p["a"], exp_p["b"])]
        tag = f"a1_mcnemar.all11.{exp_p['a']}_vs_{exp_p['b']}"
        for fld in ("diff_pp", "p_mcnemar", "p_holm", "cluster_ci95_pp", "p_cluster_boot"):
            check(f"{tag}.{fld}", got_p[fld], exp_p[fld])

    dus_dev7_order = sorted(
        DEVICE_7_MODELS, key=lambda m: dus_summary_12[m]["dus"], reverse=True
    )
    dus_pairs = SL.pairwise_dus_matrix(dus_dev7_order, dus_summary_12, dus_draws_12)
    dus_by_pair = {(r["a"], r["b"]): r for r in dus_pairs}
    for exp_p in expected["a2_pairwise_dus_device7"]:
        got_p = dus_by_pair[(exp_p["a"], exp_p["b"])]
        tag = f"a2_dus_pair.{exp_p['a']}_vs_{exp_p['b']}"
        for fld in ("diff_pp", "ci95_pp", "p_boot", "p_holm", "q_bh"):
            check(f"{tag}.{fld}", got_p[fld], exp_p[fld])

    # ------------------------------------------------------------------
    # 3b. Zero-shot DUS (untrained base models on the 952 DUS items) and the SFT gain
    # ------------------------------------------------------------------
    zs_rows = _read_csv(data_dir / "analyses" / "dus_zero_shot.csv")
    zs_exp = expected["dus_zero_shot"]
    zs_tol: dict[str, dict[str, int]] = {}
    for m_name in zs_exp:
        zs_tol[f"zero-shot {m_name}"] = {r["item_id"]: int(r[f"zs_{m_name}_tol"]) for r in zs_rows}
    zs_pool = {m_name: tol_by_model[m_name] for m_name in zs_exp}
    zs_pool.update(zs_tol)
    zs_summary, zs_draws = SL.compute_dus_and_bootstrap(manifest, zs_pool, n_boot=b_dus, seed=seed)
    for m_name, ze in zs_exp.items():
        zk = f"zero-shot {m_name}"
        check(f"dus_zero_shot.{m_name}.dus", zs_summary[zk]["dus"], ze["zero_shot_dus"])
        check(f"dus_zero_shot.{m_name}.dus_ci95", zs_summary[zk]["dus_ci95"], ze["zero_shot_dus_ci95"])
        for ck, cv in ze["zero_shot_components"].items():
            check(f"dus_zero_shot.{m_name}.comp.{ck}", zs_summary[zk]["components"][_ZS_COMP_MAP[ck]], cv)
        check(f"dus_zero_shot.{m_name}.sft_dus", zs_summary[m_name]["dus"], ze["sft_dus"])
        gain = SL.pairwise_dus_matrix([m_name, zk], zs_summary, zs_draws)[0]
        check(f"dus_zero_shot.{m_name}.gain_pp", gain["diff_pp"], ze["gain_pp"])
        check(f"dus_zero_shot.{m_name}.gain_ci95_pp", gain["ci95_pp"], ze["gain_ci95_pp"])
        check(f"dus_zero_shot.{m_name}.gain_p_boot", gain["p_boot"], ze["gain_p_boot"])

    # ------------------------------------------------------------------
    # 4. Appendix Table A1 (18x11 per-suite) & Table A2 (Language)
    # ------------------------------------------------------------------
    ua_by_suite: dict[str, list[dict]] = defaultdict(list)
    all_by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in manifest:
        all_by_suite[r["suite"]].append(r)
        if int(r["unseen_all"]) == 1:
            ua_by_suite[r["suite"]].append(r)

    pe_exp = expected["table_a1_per_exam_18x11"]
    for m in PRIMARY_11_MODELS:
        for ex, exp_acc in pe_exp["unseen_all_tol"][m].items():
            got_acc = _acc([tol_by_model[m][r["item_id"]] for r in ua_by_suite[ex]])
            check(f"table_a1.unseen_all.{m}.{ex}", got_acc, exp_acc)
        for ex, exp_acc in pe_exp["all_10155_tol"][m].items():
            got_acc = _acc([tol_by_model[m][r["item_id"]] for r in all_by_suite[ex]])
            check(f"table_a1.all_10155.{m}.{ex}", got_acc, exp_acc)

    p9_by_lang: dict[str, list[dict]] = {lg: [] for lg in CORE_LANGS_6}
    for r in p9_rows:
        p9_by_lang[r["language"]].append(r)

    lang_exp = expected["table_a2_language_simpson_free"]
    for m in PRIMARY_11_MODELS:
        le = lang_exp[m]
        check(
            f"table_a2.{m}.para9_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in p9_rows]),
            le["para9_tol"],
        )
        by_lg_acc = {
            lg: _acc([tol_by_model[m][r["item_id"]] for r in p9_by_lang[lg]])
            for lg in CORE_LANGS_6
        }
        macro6 = round(sum(by_lg_acc.values()) / len(CORE_LANGS_6), 2)
        check(f"table_a2.{m}.macro6_tol", macro6, le["macro6_tol"])
        for lg in CORE_LANGS_6:
            check(f"table_a2.{m}.lang_{lg}", by_lg_acc[lg], le["by_lang_tol"][lg])
        check(
            f"table_a2.{m}.en_only_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in eo_rows]),
            le["en_only_tol"],
        )
        check(
            f"table_a2.{m}.tr_ood_tol",
            _acc([tol_by_model[m][r["item_id"]] for r in tr_rows]),
            le["tr_ood_tol"],
        )
        check(
            f"table_a2.{m}.tr_ood_strict",
            _acc([str_by_model[m][r["item_id"]] for r in tr_rows]),
            le["tr_ood_strict"],
        )

    # ------------------------------------------------------------------
    # 5. Table 3 Panel A (Matched 688-item Tool vs CoT + CoT-2048)
    # ------------------------------------------------------------------
    a3_rows = _read_csv(data_dir / "analyses" / "a3_tool_vs_cot_688.csv")
    a3_dom = [r for r in a3_rows if r["regime"] == "domain"]
    a3_word = [r for r in a3_rows if r["regime"] == "word_math"]

    cot_col_map = {
        "MiniCPM5-2B": ("MiniCPM5-2B", "MiniCPM5-2B"),
        "LFM3-1.7B": ("LFM3-1.7B", "LFM3-1.7B"),
        "Qwen3.5-2B": ("Qwen3.5-2B", "Qwen3.5-2B"),
        "LFM3-1.7B-v3": ("LFM3-1.7B", "LFM3-1.7B"),
        "Qwen3.5-0.8B": ("Qwen3.5-0.8B", "Qwen3.5-0.8B"),
        "MiniCPM5-1B-Q5": ("MiniCPM5-1B", "MiniCPM5-1B"),
        "MiniCPM5-1B-Q4": ("MiniCPM5-1B", "MiniCPM5-1B"),
        "Qwen3.5-9B": ("Qwen3.5-9B", None),
        "Gemma-4-31B": ("Gemma-4-31B", None),
    }

    t3a_exp = expected["table3_panel_a_tool_vs_cot_688"]
    for m_name, (cot_fam, zs_fam) in cot_col_map.items():
        me = t3a_exp[m_name]
        check(
            f"table3a.{m_name}.all_sft_tool_tol",
            _acc([tol_by_model[m_name][r["item_id"]] for r in a3_rows]),
            me["all_sft_tool_tol"],
        )
        check(
            f"table3a.{m_name}.all_sft_tool_strict",
            _acc([str_by_model[m_name][r["item_id"]] for r in a3_rows]),
            me["all_sft_tool_strict"],
        )
        check(
            f"table3a.{m_name}.all_cot",
            _acc([int(r[f"cot_{cot_fam}_ok"]) for r in a3_rows]),
            me["all_cot"],
        )

        dom_t = [tol_by_model[m_name][r["item_id"]] for r in a3_dom]
        dom_ts = [str_by_model[m_name][r["item_id"]] for r in a3_dom]
        dom_c = [int(r[f"cot_{cot_fam}_ok"]) for r in a3_dom]
        dom_c1 = [int(r[f"cot_{cot_fam}_ok1pct"]) for r in a3_dom]
        dom_b = sum(t == 1 and c == 0 for t, c in zip(dom_t, dom_c))
        dom_c_only = sum(t == 0 and c == 1 for t, c in zip(dom_t, dom_c))
        dom_boot = SL.paired_item_bootstrap(dom_c, dom_t, n_boot=b_item, seed=seed)
        check(f"table3a.{m_name}.domain_sft_tool_tol", _acc(dom_t), me["domain_sft_tool_tol"])
        check(f"table3a.{m_name}.domain_sft_tool_strict", _acc(dom_ts), me["domain_sft_tool_strict"])
        check(f"table3a.{m_name}.domain_cot", _acc(dom_c), me["domain_cot"])
        check(f"table3a.{m_name}.domain_cot_1pct", _acc(dom_c1), me["domain_cot_1pct"])
        check(f"table3a.{m_name}.domain_delta_pp", dom_boot["diff_pp"], me["domain_delta_pp"])
        check(
            f"table3a.{m_name}.domain_p_mcnemar",
            SL.mcnemar_exact(dom_b, dom_c_only),
            me["domain_p_mcnemar"],
        )

        w_t = [tol_by_model[m_name][r["item_id"]] for r in a3_word]
        w_c = [int(r[f"cot_{cot_fam}_ok"]) for r in a3_word]
        w_b = sum(t == 1 and c == 0 for t, c in zip(w_t, w_c))
        w_c_only = sum(t == 0 and c == 1 for t, c in zip(w_t, w_c))
        w_boot = SL.paired_item_bootstrap(w_c, w_t, n_boot=b_item, seed=seed)
        check(f"table3a.{m_name}.word_sft_tool_tol", _acc(w_t), me["word_sft_tool_tol"])
        check(f"table3a.{m_name}.word_cot", _acc(w_c), me["word_cot"])
        check(f"table3a.{m_name}.word_delta_pp", w_boot["diff_pp"], me["word_delta_pp"])
        check(
            f"table3a.{m_name}.word_p_mcnemar",
            SL.mcnemar_exact(w_b, w_c_only),
            me["word_p_mcnemar"],
        )

        if zs_fam is not None and "all_zeroshot_tool_tol" in me:
            check(
                f"table3a.{m_name}.all_zeroshot_tool_tol",
                _acc([int(r[f"zs_{zs_fam}_tol"]) for r in a3_rows]),
                me["all_zeroshot_tool_tol"],
            )
            check(
                f"table3a.{m_name}.domain_zeroshot_tool_tol",
                _acc([int(r[f"zs_{zs_fam}_tol"]) for r in a3_dom]),
                me["domain_zeroshot_tool_tol"],
            )
            check(
                f"table3a.{m_name}.word_zeroshot_tool_tol",
                _acc([int(r[f"zs_{zs_fam}_tol"]) for r in a3_word]),
                me["word_zeroshot_tool_tol"],
            )

    # Extended 2048-token CoT arms (LFM3-1.7B, MiniCPM5-2B, Qwen3.5-2B)
    for arm_key, tool_m, cot_fam, tag in (
        ("LFM3-1.7B_vs_CoT-2048", "LFM3-1.7B", "LFM3-1.7B", "LFM3_CoT2048"),
        ("MiniCPM5-2B_vs_CoT-2048", "MiniCPM5-2B", "MiniCPM5-2B", "MiniCPM5_2B_CoT2048"),
        ("Qwen3.5-2B_vs_CoT-2048", "Qwen3.5-2B", "Qwen3.5-2B", "Qwen3_5_2B_CoT2048"),
    ):
        me_2048 = t3a_exp[arm_key]
        arm_dom_t = [tol_by_model[tool_m][r["item_id"]] for r in a3_dom]
        arm_dom_c2 = [int(r[f"cot_{cot_fam}-2048_ok"]) for r in a3_dom]
        arm_w_t = [tol_by_model[tool_m][r["item_id"]] for r in a3_word]
        arm_w_c2 = [int(r[f"cot_{cot_fam}-2048_ok"]) for r in a3_word]
        check(f"table3a.{tag}.all_sft_tool_tol", _acc([tol_by_model[tool_m][r["item_id"]] for r in a3_rows]), me_2048["all_sft_tool_tol"])
        check(f"table3a.{tag}.all_cot_2048", _acc([int(r[f"cot_{cot_fam}-2048_ok"]) for r in a3_rows]), me_2048["all_cot_2048"])
        check(f"table3a.{tag}.domain_sft_tool_tol", _acc(arm_dom_t), me_2048["domain_sft_tool_tol"])
        check(f"table3a.{tag}.domain_cot_2048", _acc(arm_dom_c2), me_2048["domain_cot_2048"])
        check(
            f"table3a.{tag}.domain_cot_2048_1pct",
            _acc([int(r[f"cot_{cot_fam}-2048_ok1pct"]) for r in a3_dom]),
            me_2048["domain_cot_2048_1pct"],
        )
        check(
            f"table3a.{tag}.domain_delta_pp",
            SL.paired_item_bootstrap(arm_dom_c2, arm_dom_t, n_boot=b_item, seed=seed)["diff_pp"],
            me_2048["domain_delta_pp"],
        )
        check(
            f"table3a.{tag}.domain_p_mcnemar",
            SL.mcnemar_exact(
                sum(t == 1 and c == 0 for t, c in zip(arm_dom_t, arm_dom_c2)),
                sum(t == 0 and c == 1 for t, c in zip(arm_dom_t, arm_dom_c2)),
            ),
            me_2048["domain_p_mcnemar"],
        )
        check(f"table3a.{tag}.word_sft_tool_tol", _acc(arm_w_t), me_2048["word_sft_tool_tol"])
        check(f"table3a.{tag}.word_cot_2048", _acc(arm_w_c2), me_2048["word_cot_2048"])
        check(
            f"table3a.{tag}.word_delta_pp",
            SL.paired_item_bootstrap(arm_w_c2, arm_w_t, n_boot=b_item, seed=seed)["diff_pp"],
            me_2048["word_delta_pp"],
        )
        check(
            f"table3a.{tag}.trunc_pct_1024",
            _acc([int(r[f"cot_{cot_fam}_trunc"]) for r in a3_rows]),
            me_2048["trunc_pct_1024"],
        )
        check(
            f"table3a.{tag}.trunc_pct_2048",
            _acc([int(r[f"cot_{cot_fam}-2048_trunc"]) for r in a3_rows]),
            me_2048["trunc_pct_2048"],
        )
        check(
            f"table3a.{tag}.domain_trunc_pct_1024",
            _acc([int(r[f"cot_{cot_fam}_trunc"]) for r in a3_dom]),
            me_2048["domain_trunc_pct_1024"],
        )
        check(
            f"table3a.{tag}.domain_trunc_pct_2048",
            _acc([int(r[f"cot_{cot_fam}-2048_trunc"]) for r in a3_dom]),
            me_2048["domain_trunc_pct_2048"],
        )

    for ref_m, ref_exp in expected["table3_tool_only_refs_688"].items():
        check(
            f"table3a_ref.{ref_m}.all_tol",
            _acc([tol_by_model[ref_m][r["item_id"]] for r in a3_rows]),
            ref_exp["all_tol"],
        )
        check(
            f"table3a_ref.{ref_m}.domain_tol",
            _acc([tol_by_model[ref_m][r["item_id"]] for r in a3_dom]),
            ref_exp["domain_tol"],
        )
        check(
            f"table3a_ref.{ref_m}.word_tol",
            _acc([tol_by_model[ref_m][r["item_id"]] for r in a3_word]),
            ref_exp["word_tol"],
        )

    # ------------------------------------------------------------------
    # 6. Table 3 Panel B (WM-197 CoT suppression, Think-On, Plan ceiling + Mac-60)
    # ------------------------------------------------------------------
    wm_rows = _read_csv(data_dir / "analyses" / "a3_wm197_cot_modes.csv")
    n_wm = len(wm_rows)
    t3b_exp = expected["table3_panel_b_wm197"]

    def _check_wm_arm(
        arm_key: str,
        ok_col: str,
        base_col: str | None = None,
        nofb_col: str | None = None,
        trunc_col: str | None = None,
    ) -> None:
        ae = t3b_exp[arm_key]
        vec = [int(r[ok_col]) for r in wm_rows]
        k = sum(vec)
        check(f"table3b.{arm_key}.acc", _acc(vec), ae["acc"])
        if "wilson_ci95" in ae:
            check(f"table3b.{arm_key}.wilson_ci95", SL.wilson_ci(k, n_wm), ae["wilson_ci95"])
        if nofb_col and "no_fallback_acc" in ae:
            check(
                f"table3b.{arm_key}.no_fallback_acc",
                _acc([int(r[nofb_col]) for r in wm_rows]),
                ae["no_fallback_acc"],
            )
        if trunc_col and "trunc_pct" in ae:
            check(
                f"table3b.{arm_key}.trunc_pct",
                _acc([int(r[trunc_col]) for r in wm_rows]),
                ae["trunc_pct"],
            )
        if base_col:
            bvec = [int(r[base_col]) for r in wm_rows]
            diff = round(100.0 * (sum(vec) - sum(bvec)) / n_wm, 2)
            check(f"table3b.{arm_key}.delta_vs_base_pp", diff, ae["delta_vs_base_pp"])
            if "p_mcnemar_vs_base" in ae:
                b_only = sum(a == 1 and b == 0 for a, b in zip(vec, bvec))
                c_only = sum(a == 0 and b == 1 for a, b in zip(vec, bvec))
                check(
                    f"table3b.{arm_key}.p_mcnemar_vs_base",
                    SL.mcnemar_exact(b_only, c_only),
                    ae["p_mcnemar_vs_base"],
                )

    _check_wm_arm(
        "MiniCPM5-2B_base_cot",
        "MiniCPM5-2B_base_cot_ok",
        nofb_col="MiniCPM5-2B_base_cot_nofb",
        trunc_col="MiniCPM5-2B_base_cot_trunc",
    )
    _check_wm_arm(
        "MiniCPM5-2B_sft_closed_cot",
        "MiniCPM5-2B_sft_closed_ok",
        base_col="MiniCPM5-2B_base_cot_ok",
        nofb_col="MiniCPM5-2B_sft_closed_nofb",
        trunc_col="MiniCPM5-2B_sft_closed_trunc",
    )
    _check_wm_arm(
        "MiniCPM5-2B_sft_think_cot",
        "MiniCPM5-2B_sft_think_ok",
        base_col="MiniCPM5-2B_base_cot_ok",
        nofb_col="MiniCPM5-2B_sft_think_nofb",
        trunc_col="MiniCPM5-2B_sft_think_trunc",
    )
    _check_wm_arm(
        "MiniCPM5-2B_sft_tool",
        "MiniCPM5-2B_sft_tool_ok",
        base_col="MiniCPM5-2B_base_cot_ok",
    )
    _check_wm_arm(
        "MiniCPM5-2B_base_plan",
        "MiniCPM5-2B_base_plan_ok",
        base_col="MiniCPM5-2B_base_cot_ok",
        trunc_col="MiniCPM5-2B_base_plan_trunc",
    )
    check(
        "table3b.MiniCPM5-2B_base_plan.engine_evaluated_count",
        sum(int(r["MiniCPM5-2B_base_plan_engine_ok"]) for r in wm_rows),
        t3b_exp["MiniCPM5-2B_base_plan"]["engine_evaluated_count"],
    )
    _check_wm_arm(
        "LFM3-1.7B_base_cot",
        "LFM3-1.7B_base_cot_ok",
        nofb_col="LFM3-1.7B_base_cot_nofb",
        trunc_col="LFM3-1.7B_base_cot_trunc",
    )
    _check_wm_arm(
        "LFM3-1.7B_sft_closed_cot",
        "LFM3-1.7B_sft_closed_ok",
        base_col="LFM3-1.7B_base_cot_ok",
        nofb_col="LFM3-1.7B_sft_closed_nofb",
        trunc_col="LFM3-1.7B_sft_closed_trunc",
    )
    _check_wm_arm(
        "LFM3-1.7B_sft_think_cot",
        "LFM3-1.7B_sft_think_ok",
        base_col="LFM3-1.7B_base_cot_ok",
        nofb_col="LFM3-1.7B_sft_think_nofb",
        trunc_col="LFM3-1.7B_sft_think_trunc",
    )
    _check_wm_arm(
        "LFM3-1.7B_sft_tool",
        "LFM3-1.7B_sft_tool_ok",
        base_col="LFM3-1.7B_base_cot_ok",
    )

    m60_rows = [r for r in a3_rows if int(r["mac60_in_slice"]) == 1]
    m60_base = [int(r["mac60_MiniCPM5-2B_base_cot_ok"]) for r in m60_rows]
    m60_sft = [int(r["mac60_MiniCPM5-2B_sft_closed_ok"]) for r in m60_rows]
    m60_exp = t3b_exp["mac_cot60_MiniCPM5-2B"]
    check("table3b.mac_cot60.base_acc", _acc(m60_base), m60_exp["base_acc"])
    check("table3b.mac_cot60.sft_closed_acc", _acc(m60_sft), m60_exp["sft_closed_acc"])
    check(
        "table3b.mac_cot60.diff_pp",
        round(_acc(m60_sft) - _acc(m60_base), 2),
        m60_exp["diff_pp"],
    )
    check(
        "table3b.mac_cot60.p_mcnemar",
        SL.mcnemar_exact(
            sum(s == 1 and b == 0 for s, b in zip(m60_sft, m60_base)),
            sum(s == 0 and b == 1 for s, b in zip(m60_sft, m60_base)),
        ),
        m60_exp["p_mcnemar"],
    )

    # ------------------------------------------------------------------
    # 7. Table 4 Panel A (Natural-1000 SFT & GBNF ablations + Dev-678 Quantization)
    # ------------------------------------------------------------------
    a4_rows = _read_csv(data_dir / "analyses" / "a4_natural1000.csv")
    a4_tc_rows = [r for r in a4_rows if r["gold_action"] == "tool_call"]
    a5_rows = _read_csv(data_dir / "analyses" / "a5_quantization_dev678.csv")

    zs_map_a4 = {
        "MiniCPM5-2B": "MiniCPM5-2B",
        "LFM3-1.7B": "LFM3-1.7B",
        "Qwen3.5-2B": "Qwen3.5-2B",
        "LFM3-1.7B-v3": "LFM3-1.7B",
        "Qwen3.5-0.8B": "Qwen3.5-0.8B",
        "MiniCPM5-1B-Q5": "MiniCPM5-1B",
        "MiniCPM5-1B-Q4": "MiniCPM5-1B",
    }
    quant_col_map = {
        "MiniCPM5-2B": ("MiniCPM5-2B_f16_ok", "MiniCPM5-2B_q4_ok"),
        "LFM3-1.7B": ("LFM3-1.7B_f16_ok", "LFM3-1.7B_q4_ok"),
        "Qwen3.5-2B": ("Qwen3.5-2B_f16_ok", "Qwen3.5-2B_q4_ok"),
        "Qwen3.5-0.8B": ("Qwen3.5-0.8B_f16_ok", "Qwen3.5-0.8B_q4_ok"),
        "MiniCPM5-1B-Q5": ("MiniCPM5-1B_f16_ok", "MiniCPM5-1B_q5_ok"),
        "MiniCPM5-1B-Q4": ("MiniCPM5-1B_f16_ok", "MiniCPM5-1B_q4_ok"),
        "FunctionGemma-270M": ("FunctionGemma-270M_f16_ok", "FunctionGemma-270M_q4_ok"),
    }

    t4a_exp = expected["table4_panel_a_ablations"]
    for m_name, me in t4a_exp.items():
        if m_name == "Qwen3.5-9B":
            check(
                "table4a.Qwen3.5-9B.zeroshot_strict_acc",
                _acc([int(r["zs_Qwen3.5-9B_strict"]) for r in a4_rows]),
                me["zeroshot_strict_acc"],
            )
            check(
                "table4a.Qwen3.5-9B.zeroshot_tol_acc",
                _acc([int(r["zs_Qwen3.5-9B_tol"]) for r in a4_rows]),
                me["zeroshot_tol_acc"],
            )
            check(
                "table4a.Qwen3.5-9B.zeroshot_fc_pct",
                _acc([int(r["zs_Qwen3.5-9B_fc"]) for r in a4_tc_rows]),
                me["zeroshot_fc_pct"],
            )
            continue

        c1_str = [int(r[f"c1_{m_name}_strict"]) for r in a4_rows]
        c1_tol = [int(r[f"c1_{m_name}_tol"]) for r in a4_rows]
        c1_fc = [int(r[f"c1_{m_name}_fc"]) for r in a4_tc_rows]
        check(f"table4a.{m_name}.sft_strict_acc", _acc(c1_str), me["sft_strict_acc"])
        check(f"table4a.{m_name}.sft_tol_acc", _acc(c1_tol), me["sft_tol_acc"])
        check(f"table4a.{m_name}.sft_fc_pct", _acc(c1_fc), me["sft_fc_pct"])

        if m_name in zs_map_a4:
            zf = zs_map_a4[m_name]
            z_str = [int(r[f"zs_{zf}_strict"]) for r in a4_rows]
            z_tol = [int(r[f"zs_{zf}_tol"]) for r in a4_rows]
            z_fc = [int(r[f"zs_{zf}_fc"]) for r in a4_tc_rows]
            check(f"table4a.{m_name}.base_strict_acc", _acc(z_str), me["base_strict_acc"])
            check(
                f"table4a.{m_name}.delta_sft_strict_pp",
                SL.paired_item_bootstrap(z_str, c1_str, n_boot=b_item, seed=seed)["diff_pp"],
                me["delta_sft_strict_pp"],
            )
            check(
                f"table4a.{m_name}.p_sft_strict",
                SL.mcnemar_exact(
                    sum(s == 1 and z == 0 for s, z in zip(c1_str, z_str)),
                    sum(s == 0 and z == 1 for s, z in zip(c1_str, z_str)),
                ),
                me["p_sft_strict"],
            )
            check(
                f"table4a.{m_name}.delta_sft_tol_pp",
                SL.paired_item_bootstrap(z_tol, c1_tol, n_boot=b_item, seed=seed)["diff_pp"],
                me["delta_sft_tol_pp"],
            )
            check(f"table4a.{m_name}.base_fc_pct", _acc(z_fc), me["base_fc_pct"])

        if "gbnf_off_tol_delta_pp" in me:
            c2_tol = [int(r[f"c2_{m_name}_tol"]) for r in a4_rows]
            c2_json = [int(r[f"c2_{m_name}_json_ok"]) for r in a4_rows]
            c2_sch = [int(r[f"c2_{m_name}_schema_ok"]) for r in a4_rows]
            check(
                f"table4a.{m_name}.gbnf_off_tol_delta_pp",
                round(_acc(c2_tol) - _acc(c1_tol), 2),
                me["gbnf_off_tol_delta_pp"],
            )
            check(
                f"table4a.{m_name}.gbnf_off_tol_p_mcnemar",
                SL.mcnemar_exact(
                    sum(on == 1 and off == 0 for on, off in zip(c1_tol, c2_tol)),
                    sum(on == 0 and off == 1 for on, off in zip(c1_tol, c2_tol)),
                ),
                me["gbnf_off_tol_p_mcnemar"],
            )
            check(f"table4a.{m_name}.gbnf_off_raw_json_pct", _acc(c2_json), me["gbnf_off_raw_json_pct"])
            check(f"table4a.{m_name}.gbnf_off_schema_pct", _acc(c2_sch), me["gbnf_off_schema_pct"])

        if m_name in quant_col_map and "dev678_f16_acc" in me:
            f_col, q_col = quant_col_map[m_name]
            f_vec = [int(r[f_col]) for r in a5_rows]
            q_vec = [int(r[q_col]) for r in a5_rows]
            q_boot = SL.paired_item_bootstrap(f_vec, q_vec, n_boot=b_item, seed=seed)
            check(f"table4a.{m_name}.dev678_f16_acc", _acc(f_vec), me["dev678_f16_acc"])
            check(f"table4a.{m_name}.dev678_q_acc", _acc(q_vec), me["dev678_q_acc"])
            check(f"table4a.{m_name}.dev678_delta_pp", q_boot["diff_pp"], me["dev678_delta_pp"])
            check(
                f"table4a.{m_name}.dev678_p_mcnemar",
                SL.mcnemar_exact(
                    sum(q == 1 and f == 0 for f, q in zip(f_vec, q_vec)),
                    sum(q == 0 and f == 1 for f, q in zip(f_vec, q_vec)),
                ),
                me["dev678_p_mcnemar"],
            )

    # ------------------------------------------------------------------
    # 8. Table 4 Panel B (13 staged interventions + 1 exploratory arm)
    # ------------------------------------------------------------------
    s5_rows = _read_csv(data_dir / "analyses" / "s5_interventions.csv")
    s5_by_iv: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in s5_rows:
        s5_by_iv[r["intervention_id"]].append(r)

    t4b_exp = expected["table4_panel_b_interventions"]
    for iv_id, ie in t4b_exp.items():
        iv_rows = s5_by_iv[iv_id]
        b_vec = [int(r["base_ok"]) for r in iv_rows]
        c_vec = [int(r["cand_ok"]) for r in iv_rows]
        fx = sum(c == 1 and b == 0 for b, c in zip(b_vec, c_vec))
        br = sum(c == 0 and b == 1 for b, c in zip(b_vec, c_vec))
        boot = SL.paired_item_bootstrap(b_vec, c_vec, n_boot=b_item, seed=seed)
        check(f"table4b.{iv_id}.n", len(iv_rows), ie["n"])
        check(f"table4b.{iv_id}.base_acc", boot["base_acc"], ie["base_acc"])
        check(f"table4b.{iv_id}.cand_acc", boot["cand_acc"], ie["cand_acc"])
        check(f"table4b.{iv_id}.delta_pp", boot["diff_pp"], ie["delta_pp"])
        check(f"table4b.{iv_id}.ci95_pp", boot["ci95_pp"], ie["ci95_pp"])
        check(f"table4b.{iv_id}.fixed", fx, ie["fixed"])
        check(f"table4b.{iv_id}.broke", br, ie["broke"])
        check(f"table4b.{iv_id}.p_mcnemar", SL.mcnemar_exact(fx, br), ie["p_mcnemar"])

        if iv_id == "1b_q5km_mixed":
            c4_cids = [manifest_by_id[r["item_id"]]["cluster_id"] for r in iv_rows]
            n_cl_c4, c4_draws, _ = SL.natural_cluster_draws(
                c4_cids, {"q4": b_vec, "q5": c_vec}, n_boot=b_c4, seed=seed
            )
            assert n_cl_c4 == 2792
            diffs_c4 = c4_draws["q5"] - c4_draws["q4"]
            s_c4 = np.sort(diffs_c4)
            ci_c4 = [
                round(float(s_c4[int(0.025 * b_c4)]), 2),
                round(float(s_c4[int(0.975 * b_c4)]), 2),
            ]
            p_c4 = round(
                min(1.0, 2.0 * min(float((diffs_c4 <= 0).mean()), float((diffs_c4 >= 0).mean()))),
                4,
            )
            check("table4b.1b_q5km_mixed.cluster_2792_ci95_pp", ci_c4, ie["cluster_2792_ci95_pp"])
            check("table4b.1b_q5km_mixed.cluster_2792_p", p_c4, ie["cluster_2792_p"])

    # ------------------------------------------------------------------
    # 9. A6 8-class Error Taxonomy & Units-conv vs Units-WP (Figure 5)
    # ------------------------------------------------------------------
    a6_exp = expected["a6_error_taxonomy_unseen_core"]
    n_uc = len(uc_rows)
    for m in PRIMARY_11_MODELS:
        me = a6_exp[m]
        cat_counts = Counter()
        sel_miss_wrong = 0
        for r in uc_rows:
            iid = r["item_id"]
            rec_m = records[m][iid]
            if int(rec_m["tolerant"]) == 0:
                cat_counts[rec_m["error_code"]] += 1
                if int(r["selector_k8_miss"]) == 1:
                    sel_miss_wrong += 1
        n_wrong = sum(cat_counts.values())
        check(f"a6.{m}.n_wrong", n_wrong, me["n_wrong"])
        for cat in ERROR_CODES_8:
            cnt = cat_counts[cat]
            check(f"a6.{m}.{cat}.count", cnt, me["categories_count"][cat])
            check(
                f"a6.{m}.{cat}.pct_of_total",
                round(100.0 * cnt / n_uc, 2),
                me["categories_pct_of_total"][cat],
            )
        check(
            f"a6.{m}.selector_net_ceiling_pp",
            round(100.0 * sel_miss_wrong / n_uc, 2),
            me["selector_net_ceiling_pp"],
        )
        check(
            f"a6.{m}.slm_error_share_pct",
            round(100.0 * (n_wrong - sel_miss_wrong) / max(n_wrong, 1), 2),
            me["slm_error_share_pct"],
        )

    uc_uconv = [r for r in uc_rows if int(r["units_conv"]) == 1]
    uc_uwp = [r for r in uc_rows if int(r["units_wp"]) == 1]
    s4_exp = expected["s4_units_conv_vs_wp_unseen_core"]
    for m in PRIMARY_11_MODELS:
        me = s4_exp[m]
        conv_pct = _acc([tol_by_model[m][r["item_id"]] for r in uc_uconv])
        wp_pct = _acc([tol_by_model[m][r["item_id"]] for r in uc_uwp])
        check(f"s4_units.{m}.convert_tol_pct", conv_pct, me["convert_tol_pct"])
        check(f"s4_units.{m}.word_problem_tol_pct", wp_pct, me["word_problem_tol_pct"])
        check(f"s4_units.{m}.gap_pp", round(conv_pct - wp_pct, 2), me["gap_pp"])

    # ------------------------------------------------------------------
    # 10. Table A4: Cross-family LLM-judge audit
    # ------------------------------------------------------------------
    yj_rows = _read_csv(data_dir / "analyses" / "yargic_verdicts.csv")
    yj_map: dict[tuple[str, str, str], dict[str, int]] = defaultdict(dict)
    for r in yj_rows:
        yj_map[(r["slice"], r["model"], r["item_id"])][r["judge"]] = int(r["verdict"])

    def _infer_gold_action(item_id: str) -> str:
        # Derive reference action from the 12 models' scored action/error_code partition
        for m_cand in all_models_12:
            rr = records[m_cand][item_id]
            if int(rr["tolerant"]) == 1:
                return rr["action"]
            ec = rr["error_code"]
            if ec in ("wrong_tool", "right_tool_wrong_args", "clarify_instead_of_call", "engine_error"):
                return "tool_call"
            if ec in ("call_instead_of_clarify", "wrong_clarify_param"):
                return "clarify"
        return "reject"

    def _audit_metrics(pairs: list[tuple[int, str, str]]) -> dict[str, Any]:
        n = len(pairs)
        j_vec = [p[0] for p in pairs]
        s_vec = [str_by_model[p[1]][p[2]] for p in pairs]
        t_vec = [tol_by_model[p[1]][p[2]] for p in pairs]
        return {
            "n": n,
            "strict_agr_pct": round(100.0 * sum(a == b for a, b in zip(j_vec, s_vec)) / n, 1),
            "strict_kappa": SL.cohens_kappa(j_vec, s_vec),
            "tolerant_agr_pct": round(100.0 * sum(a == b for a, b in zip(j_vec, t_vec)) / n, 1),
            "tolerant_kappa": SL.cohens_kappa(j_vec, t_vec),
        }

    gen_keys = [(m, iid) for (sl, m, iid) in yj_map if sl == "general_300"]
    cla_keys = [(m, iid) for (sl, m, iid) in yj_map if sl == "clarify_150"]

    gen_luna = [(yj_map[("general_300", m, i)]["luna"], m, i) for m, i in gen_keys if "luna" in yj_map[("general_300", m, i)]]
    gen_haiku = [(yj_map[("general_300", m, i)]["haiku"], m, i) for m, i in gen_keys if "haiku" in yj_map[("general_300", m, i)]]
    gen_cons = [
        (yj_map[("general_300", m, i)]["luna"], m, i)
        for m, i in gen_keys
        if "luna" in yj_map[("general_300", m, i)]
        and "haiku" in yj_map[("general_300", m, i)]
        and yj_map[("general_300", m, i)]["luna"] == yj_map[("general_300", m, i)]["haiku"]
    ]
    gen_tc_cons = [(v, m, i) for v, m, i in gen_cons if _infer_gold_action(i) == "tool_call"]

    cla_luna = [(yj_map[("clarify_150", m, i)]["luna"], m, i) for m, i in cla_keys if "luna" in yj_map[("clarify_150", m, i)]]
    cla_haiku = [(yj_map[("clarify_150", m, i)]["haiku"], m, i) for m, i in cla_keys if "haiku" in yj_map[("clarify_150", m, i)]]
    cla_cons = [
        (yj_map[("clarify_150", m, i)]["luna"], m, i)
        for m, i in cla_keys
        if "luna" in yj_map[("clarify_150", m, i)]
        and "haiku" in yj_map[("clarify_150", m, i)]
        and yj_map[("clarify_150", m, i)]["luna"] == yj_map[("clarify_150", m, i)]["haiku"]
    ]
    cla_custom_luna = [
        (v, m, i) for v, m, i in cla_luna if manifest_by_id[i]["suite"] in CUSTOM_F4_SUITES
    ]

    ja_exp = expected["table_a4_llm_judge_audit"]
    for slice_tag, got_m in [
        ("general_luna", _audit_metrics(gen_luna)),
        ("general_haiku", _audit_metrics(gen_haiku)),
        ("general_consensus", _audit_metrics(gen_cons)),
        ("general_tool_call_consensus", _audit_metrics(gen_tc_cons)),
        ("clarify150_luna", _audit_metrics(cla_luna)),
        ("clarify150_haiku", _audit_metrics(cla_haiku)),
        ("clarify150_consensus", _audit_metrics(cla_cons)),
        ("clarify150_custom_luna", _audit_metrics(cla_custom_luna)),
    ]:
        for fld in ("n", "strict_agr_pct", "strict_kappa", "tolerant_agr_pct", "tolerant_kappa"):
            check(f"judge.{slice_tag}.{fld}", got_m[fld], ja_exp[slice_tag][fld])

    cla_both = [
        (yj_map[("clarify_150", m, i)]["luna"], yj_map[("clarify_150", m, i)]["haiku"])
        for m, i in cla_keys
        if "luna" in yj_map[("clarify_150", m, i)] and "haiku" in yj_map[("clarify_150", m, i)]
    ]
    ij_x = [p[0] for p in cla_both]
    ij_y = [p[1] for p in cla_both]
    check("judge.clarify150_interjudge.n", len(cla_both), ja_exp["clarify150_interjudge"]["n"])
    check(
        "judge.clarify150_interjudge.agr_pct",
        round(100.0 * sum(a == b for a, b in cla_both) / len(cla_both), 1),
        ja_exp["clarify150_interjudge"]["agr_pct"],
    )
    check(
        "judge.clarify150_interjudge.kappa",
        SL.cohens_kappa(ij_x, ij_y),
        ja_exp["clarify150_interjudge"]["kappa"],
    )

    n_match = sum(1 for c in checks if c["status"] == "MATCH")
    n_mismatch = sum(1 for c in checks if c["status"] != "MATCH")
    return checks, n_match, n_mismatch


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute all reported paper numbers from data/ only.")
    ap.add_argument("--quiet", action="store_true", help="Only print summary and any mismatches.")
    args = ap.parse_args()

    checks, n_match, n_mismatch = recompute_all(REPO_ROOT)

    if not args.quiet:
        print(f"{'METRIC':58s} | {'RECOMPUTED':18s} | {'EXPECTED':18s} | STATUS")
        print("-" * 108)
        for c in checks:
            print(
                f"{c['metric']:58s} | {_fmt_val(c['recomputed']):18s} | {_fmt_val(c['expected']):18s} | {c['status']}"
            )
        print("-" * 108)
    else:
        for c in checks:
            if c["status"] != "MATCH":
                print(
                    f"{c['metric']:58s} | {_fmt_val(c['recomputed']):18s} | {_fmt_val(c['expected']):18s} | {c['status']}"
                )

    print(f"TOTAL CHECKS: {len(checks)} | MATCH: {n_match} | MISMATCH: {n_mismatch}")
    return 0 if n_mismatch == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
