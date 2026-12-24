#!/usr/bin/env python3
"""Checks the values that are new in paper v2.2 (temporal items, tolerance and unit splits, truncation and answer-parser checks, all-items thinking check).
Expected values are the ones printed in the paper. Run: python stats/recompute_v22.py"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stats.stats_lib import mcnemar_exact  # noqa: E402


def read(name: str) -> list[dict[str, str]]:
    with open(ROOT / "data" / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def paired(x: list[int], y: list[int]) -> tuple[float, float]:
    b = sum(p > q for p, q in zip(x, y)); c = sum(p < q for p, q in zip(x, y))
    return 100 * (b - c) / len(x), mcnemar_exact(b, c)


CHECKS: list[tuple[str, float, float, bool]] = []


def pct(name: str, got: float, want: float) -> None:
    CHECKS.append((name, got, want, abs(got - want) <= 0.00501))


def pval(name: str, got: float, want: float) -> None:
    # equal to the precision printed in the paper (two significant digits)
    CHECKS.append((name, got, want, abs(got - want) <= 0.051 * want))


def run() -> list[tuple[str, float, float, bool]]:
    CHECKS.clear()
    man = {r["item_id"]: r for r in read("manifest.csv")}
    core = [i for i, r in man.items() if r["unseen_core"] == "1"]
    grp: dict[str, list[str]] = {}
    for r in read("analyses/tot_time_groups.csv"):
        grp.setdefault(r["group"], []).append(r["item_id"])
    tol = {m: {r["item_id"]: int(r["tolerant"]) for r in read(f"records/{m}.csv")} for m in (
        "DeepSeek-V4.1-Flash", "Gemma-4-31B", "Qwen3.5-9B", "MiniCPM5-2B", "LFM3-1.7B", "Qwen3.5-2B", "LFM3-1.7B-v3", "Qwen3.5-0.8B", "MiniCPM5-1B-Q5", "FunctionGemma-270M")}
    plus = core + grp["riddle"] + grp["two_step"]
    pct("n with 150 items", len(plus), 6777)
    for m, want in {"DeepSeek-V4.1-Flash": 88.55, "Gemma-4-31B": 81.92, "Qwen3.5-9B": 77.88, "MiniCPM5-2B": 65.78, "LFM3-1.7B": 64.75, "Qwen3.5-2B": 60.17,
                    "LFM3-1.7B-v3": 58.60, "Qwen3.5-0.8B": 49.93, "MiniCPM5-1B-Q5": 47.35, "FunctionGemma-270M": 23.48}.items():
        pct(f"unseen core + 150: {m}", 100 * sum(tol[m][i] for i in plus) / len(plus), want)
    for m, want in {"LFM3-1.7B-v3": (98, 0, 33, 59), "LFM3-1.7B": (31, 0, 35, 88)}.items():
        for g, w in zip(("riddle", "two_step", "near_template", "unseen_core"), want):
            pct(f"ToT-Time {g} correct: {m}", sum(tol[m][i] for i in grp[g]), w)
    for a, b, d, p in (("LFM3-1.7B", "LFM3-1.7B-v3", 6.15, 5.8e-32), ("MiniCPM5-2B", "LFM3-1.7B", 1.03, 0.057), ("MiniCPM5-2B", "Qwen3.5-2B", 5.61, None), ("LFM3-1.7B", "Qwen3.5-2B", 4.57, None)):
        got = paired([tol[a][i] for i in plus], [tol[b][i] for i in plus])
        pct(f"with 150: {a} - {b} (pp)", got[0], d)
        if p: pval(f"with 150: {a} - {b} p", got[1], p)

    a3 = read("analyses/a3_tool_vs_cot_688.csv")
    dom = [r for r in a3 if r["regime"] == "domain"]
    conv = [r for r in dom if man[r["item_id"]]["units_conv"] == "1"]
    word = [r for r in dom if man[r["item_id"]]["units_wp"] == "1"]
    rest = [r for r in dom if man[r["item_id"]]["units_conv"] != "1"]
    for n, R, w in (("domain items", dom, 227), ("direct conversions", conv, 52), ("unit word problems", word, 23), ("other domain items", rest, 175)):
        pct(n, len(R), w)
    near = {r["item_id"]: r for r in read("analyses/tool_answers_1pct.csv")}
    both = {"LFM3-1.7B": ((2.20, 0.63), (-4.57, 0.29)), "MiniCPM5-2B": ((3.96, 0.41), (-9.14, 0.064)), "Qwen3.5-2B": ((9.69, 0.017), (1.71, 0.79))}
    for m, tight, loose, cv, wd, rt, rl, al in (
        ("LFM3-1.7B", (8.37, 0.037), (2.20, 0.63), 34.62, (-21.74, 0.125), (0.57, 1.0), (-4.57, 0.29), 0.0022),
        ("MiniCPM5-2B", (14.54, 0.0010), (3.96, 0.41), 59.62, (-30.43, 0.016), (1.14, 0.90), (-9.14, 0.064), 0.0036),
        ("Qwen3.5-2B", (17.62, 3.0e-5), (7.93, 0.060), 51.92, (-30.43, 0.039), (7.43, 0.12), (-0.57, 1.0), 8.3e-7)):
        t = lambda R: [tol[m][r["item_id"]] for r in R]
        for lab, R, col, (d, p) in (("domain 1e-6", dom, "ok", tight), ("domain 1%", dom, "ok1pct", loose), ("conversions 1e-6", conv, "ok", (cv, None)),
                                    ("unit word problems 1e-6", word, "ok", wd), ("other 175 1e-6", rest, "ok", rt), ("other 175 1%", rest, "ok1pct", rl)):
            got = paired(t(R), [int(r[f"cot_{m}-2048_{col}"]) for r in R])
            pct(f"{lab}: {m} tool - CoT-2048 (pp)", got[0], d)
            if p is not None: pval(f"{lab}: {m} p", got[1], p)
        for lab, R, (d, p) in (("domain, both sides at 1%", dom, both[m][0]), ("other 175, both sides at 1%", rest, both[m][1])):
            got = paired([int(near[r["item_id"]][f"tool_{m}_ok1pct"]) for r in R], [int(r[f"cot_{m}-2048_ok1pct"]) for r in R])
            pct(f"{lab}: {m} (pp)", got[0], d); pval(f"{lab}: {m} p", got[1], p)
        pval(f"all 688: {m} tool vs CoT-1024 p", paired(t(a3), [int(r[f"cot_{m}_ok"]) for r in a3])[1], al)
    fin = [r for r in dom if r["cot_LFM3-1.7B-2048_trunc"] == "0"]
    pct("LFM3-1.7B domain items finished at 2048", len(fin), 163); pct("LFM3-1.7B domain truncated at 2048 (%)", 100 * (len(dom) - len(fin)) / len(dom), 28.19)
    for col, d, p in (("ok", -5.52, 0.21), ("ok1pct", -11.04, 0.0021)):
        got = paired([tol["LFM3-1.7B"][r["item_id"]] for r in fin], [int(r[f"cot_LFM3-1.7B-2048_{col}"]) for r in fin])
        pct(f"finished items {col}: LFM3-1.7B tool - CoT-2048 (pp)", got[0], d); pval(f"finished items {col}: LFM3-1.7B p", got[1], p)

    wm = [r["item_id"] for r in read("analyses/a3_wm197_cot_modes.csv")]
    for m, want in {"Qwen3.5-9B": 82.23, "Gemma-4-31B": 85.28, "DeepSeek-V4.1-Flash": 91.37}.items():
        pct(f"WM-197 single-expression tool calls: {m}", 100 * sum(tol[m][i] for i in wm) / len(wm), want)
    gp = [r for r in read("analyses/posthoc_labels.csv") if r["gsmplus_perturbation"]]
    seed = {r["gsmplus_seed"]: r["item_id"] for r in gp if r["gsmplus_perturbation"] == "seed"}
    sub = [r for r in gp if r["gsmplus_perturbation"] == "numerical substitution" and r["gsmplus_seed"] in seed]
    for m, d, p in (("MiniCPM5-2B", -5.36, 0.18), ("LFM3-1.7B", -8.04, 0.035), ("Qwen3.5-2B", -6.25, 0.065)):
        got = paired([tol[m][r["item_id"]] for r in sub], [tol[m][seed[r["gsmplus_seed"]]] for r in sub])
        pct(f"GSM-Plus numerical substitution: {m} (pp)", got[0], d); pval(f"GSM-Plus numerical substitution: {m} p", got[1], p)
    dis = [i for i, r in man.items() if r["suite"] == "g12"]
    pct("Distractor: MiniCPM5-2B", 100 * sum(tol["MiniCPM5-2B"][i] for i in dis) / len(dis), 88.01)

    # answers counted only when the FINAL: line is present (no fallback parser)
    R = read("analyses/a3_wm197_cot_modes.csv")
    for m, d, p in (("MiniCPM5-2B", -14.21, 2.5e-5), ("LFM3-1.7B", -9.14, 0.0079), ("Qwen3.5-2B", -31.98, None), ("Qwen3.5-0.8B", -41.12, None), ("MiniCPM5-1B-Q4", 16.75, 8.8e-5), ("MiniCPM5-1B-Q5", 7.11, 0.15)):
        got = paired([int(r[f"{m}_sft_closed_nofb"]) for r in R], [int(r[f"{m}_base_cot_nofb"]) for r in R])
        pct(f"WM-197 FINAL only: {m} closed SFT - untrained (pp)", got[0], d)
        if p: pval(f"WM-197 FINAL only: {m} p", got[1], p)
    for m, d, p in (("MiniCPM5-1B-Q4", 2.88, 0.75), ("MiniCPM5-1B-Q5", -8.05, 0.17)):
        N = [r for r in R if r[f"{m}_base_think_trunc"] == "0" and r[f"{m}_sft_think_trunc"] == "0"]
        got = paired([int(r[f"{m}_sft_think_nofb"]) for r in N], [int(r[f"{m}_base_think_nofb"]) for r in N])
        pct(f"WM-197 FINAL only, neither truncated: {m} (pp)", got[0], d); pval(f"WM-197 FINAL only, neither truncated: {m} p", got[1], p)
    for f, sets in (("analyses/a3_wm197_cot_modes.csv", {"MiniCPM5-2B": (1.52, 0.68), "LFM3-1.7B": (5.08, 0.021)}), ("analyses/a3_wm461_cot_modes.csv", {"MiniCPM5-2B": (3.90, 0.050), "LFM3-1.7B": (8.03, 5.7e-8)})):
        R = read(f)
        for m, (d, p) in sets.items():
            got = paired([int(r[f"{m}_sft_think_ok"]) for r in R], [int(r[f"{m}_base_think_ok"]) for r in R])
            pct(f"{f[13:18]} both thinking, all items: {m} (pp)", got[0], d); pval(f"{f[13:18]} both thinking, all items: {m} p", got[1], p)

    for f, sets in (("analyses/a3_wm197_cot_modes.csv", {"MiniCPM5-2B": (-4.57, 0.064), "LFM3-1.7B": (0.51, 1.0), "MiniCPM5-1B-Q4": (-22.34, 1.0e-7), "MiniCPM5-1B-Q5": (-11.68, 0.0032)}),
                    ("analyses/a3_wm461_cot_modes.csv", {"MiniCPM5-2B": (-4.34, 0.0045), "LFM3-1.7B": (0.65, 0.76)})):
        R = read(f)
        for m, (d, p) in sets.items():
            ref = [int(r[f"{m}_base_cot_ok"] if r[f"{m}_base_think_trunc"] == "1" else r[f"{m}_base_think_ok"]) for r in R]
            got = paired([int(r[f"{m}_sft_think_ok"]) for r in R], ref)
            tag = "WM-197" if "197" in f else "WM-461"
            pct(f"{tag} all items: {m} thinking - reference (pp)", got[0], d); pval(f"{tag} all items: {m} p", got[1], p)
    return CHECKS


if __name__ == "__main__":
    res = run()
    for n, g, w, ok in res:
        print(f"{'MATCH   ' if ok else 'MISMATCH'} {n:62s} {g:.6g} (paper {w:g})")
    bad = sum(not r[3] for r in res)
    print(f"TOTAL CHECKS: {len(res)} | MISMATCH: {bad}")
    raise SystemExit(bool(bad))
