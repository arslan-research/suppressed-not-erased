#!/usr/bin/env python3
"""Draws the data figures of the paper from the released records, at printed size (text width 160 mm, column width 77 mm).
Needs numpy and matplotlib. Run: python stats/figures.py --out-dir figures"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stats.stats_lib import mcnemar_exact, paired_item_bootstrap, wilson_ci  # noqa: E402

MM = 1 / 25.4
TEXT, COL = 160 * MM, 77 * MM
GREY, LIGHT, INK = "#6B6B6B", "#D9D9D9", "#222222"
COLOR = {"DeepSeek-V4.1-Flash": "#222222", "Gemma-4-31B": "#117733", "Qwen3.5-9B": "#332288", "MiniCPM5-2B": "#0072B2", "LFM3-1.7B": "#D55E00",
         "Qwen3.5-2B": "#009E73", "LFM3-1.7B-v3": "#B07A00", "Qwen3.5-0.8B": "#3A9BD9", "MiniCPM5-1B-Q5": "#CC79A7", "MiniCPM5-1B-Q4": "#882255", "FunctionGemma-270M": "#666666"}
MARK = {"DeepSeek-V4.1-Flash": "D", "Gemma-4-31B": "^", "Qwen3.5-9B": "s", "MiniCPM5-2B": "o", "LFM3-1.7B": "^", "Qwen3.5-2B": "s", "LFM3-1.7B-v3": "v",
        "Qwen3.5-0.8B": "D", "MiniCPM5-1B-Q5": "p", "MiniCPM5-1B-Q4": "h", "FunctionGemma-270M": ">"}
LABEL = {m: m for m in COLOR} | {"LFM3-1.7B-v3": "LFM3-1.7B (v3)", "MiniCPM5-1B-Q5": "MiniCPM5-1B (Q5)", "MiniCPM5-1B-Q4": "MiniCPM5-1B (Q4)"}
ALL11 = ["DeepSeek-V4.1-Flash", "Gemma-4-31B", "Qwen3.5-9B", "MiniCPM5-2B", "LFM3-1.7B", "Qwen3.5-2B", "LFM3-1.7B-v3", "Qwen3.5-0.8B", "MiniCPM5-1B-Q5", "MiniCPM5-1B-Q4", "FunctionGemma-270M"]
BIG = ALL11[:3]
SFT = ["MiniCPM5-2B", "LFM3-1.7B", "Qwen3.5-2B", "Qwen3.5-0.8B", "MiniCPM5-1B-Q5", "MiniCPM5-1B-Q4", "FunctionGemma-270M"]
SUITE = {"karar": "Decision", "taze": "Fresh", "f4c": "Short", "gunluk": "Daily", "f4b": "Ambiguous", "karsit": "Contrast", "qbench": "QuestBench", "umwp": "UMWP", "tot": "ToT-Time",
         "soru": "WordArith", "gsm1k": "GSM1k", "gsmplus": "GSM-Plus", "msym": "MultiWM", "g04": "FollowUp", "g12": "Distractor", "bosluk": "HeldOut", "f4d": "TR-OOD"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.labelsize": 6.8, "ytick.labelsize": 7, "legend.fontsize": 6.8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "pdf.fonttype": 42, "mathtext.default": "regular", "axes.edgecolor": INK, "text.color": INK, "axes.unicode_minus": True})


def rd(p: str) -> list[dict[str, str]]:
    with open(ROOT / "data" / p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def signed(v: float, d: int = 1) -> str:
    return f"{v:+.{d}f}".replace("-", "\u2212")


def acc(v: list[int]) -> tuple[float, float, float]:
    lo, hi = wilson_ci(sum(v), len(v))
    return 100 * sum(v) / len(v), lo, hi


def rows_axis(ax, names, labels=True):
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)), [LABEL.get(n, n) for n in names] if labels else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for k in range(0, len(names), 2):
        ax.axhspan(k - 0.5, k + 0.5, color="#F5F5F5", lw=0, zorder=0)


def point(ax, y, v, name, filled=True, marker=None, ms=4.6, dy=0.0, z=4):
    m, lo, hi = v
    c = COLOR[name]
    ax.errorbar(m, y + dy, xerr=[[m - lo], [hi - m]], fmt=marker or "o", ms=ms, color=c, mfc=c if filled else "white", mec=c, mew=1.0, elinewidth=0.8, capsize=0, zorder=z)


KEY = dict(color=GREY, lw=0, marker="o", ms=4.6, mew=1.0)


class Data:
    def __init__(self):
        self.man = rd("manifest.csv")
        self.by = {r["item_id"]: r for r in self.man}
        self.tol = {m: {r["item_id"]: int(r["tolerant"]) for r in rd(f"records/{m}.csv")} for m in ALL11}
        self.err = {m: {r["item_id"]: r["error_code"] for r in rd(f"records/{m}.csv")} for m in ALL11}
        self.a4, self.a3 = rd("analyses/a4_natural1000.csv"), rd("analyses/a3_tool_vs_cot_688.csv")
        self.w1, self.w4 = rd("analyses/a3_wm197_cot_modes.csv"), rd("analyses/a3_wm461_cot_modes.csv")
        self.lat = json.loads((ROOT / "data/summary/b2_latency_memory.json").read_text("utf-8"))
        self.core = [r["item_id"] for r in self.man if r["unseen_core"] == "1"]


def fam(m: str) -> str:
    return "MiniCPM5-1B" if m.startswith("MiniCPM5-1B") else m


def fig_flow(D, out):
    """Schematic of the assistant (no data)."""
    fig = plt.figure(figsize=(TEXT, 55 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(0, 55))
    ax.axis("off")
    B, G, O = "#0072B2", "#117733", "#B34E00"

    def box(x, y, w, h, title, body, c, dash=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=c, lw=0.9, ls=(0, (4, 2)) if dash else "-"))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=c)
        if body:
            ax.text(x + w / 2, y + (h - 5.2) / 2, body, ha="center", va="center", fontsize=6.7, linespacing=1.25)

    def arrow(p, q, c=INK, **k):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=c, shrinkA=0, shrinkB=0, **k))

    box(1, 27, 25, 21, "User query", "earlier turns,\ndate, country,\ncurrency", GREY)
    box(32, 27, 30, 21, "Linear selector", "character 1- to 5-grams\n145 tools \u2192 top 8\n(eval_expr always kept)", B)
    box(68, 27, 30, 21, "On-device SLM", "one pass, thinking off,\nJSON action under\na grammar", B)
    box(104, 42, 22, 9, "tool call", "", B)
    box(104, 32.5, 22, 7.5, "clarify", "", GREY)
    box(104, 23, 22, 7.5, "reject", "", GREY)
    box(132, 32.5, 27, 18.5, "Solver", "symbolic, units,\nfinance;\ndeterministic", G)
    arrow((26, 37.5), (32, 37.5))
    arrow((62, 37.5), (68, 37.5))
    for y in (46, 36.2, 26.8):
        arrow((98, 37.5), (104, y))
    arrow((126, 46), (132, 46))
    ax.text(115, 43.6, "name + arguments", ha="center", va="center", fontsize=6.4)
    ax.text(115, 33.9, "asks the user", ha="center", va="center", fontsize=6.4)
    ax.text(115, 24.4, "out of scope", ha="center", va="center", fontsize=6.4)
    box(32, 2, 94, 13, "Structural recovery", "missing parentheses in an expression call: adds up to three;\nany other failure, or if that fails: appends the error and asks once more", O, dash=True)
    ax.plot([152, 152], [32.5, 5.5], color=O, lw=0.9)
    arrow((152, 5.5), (126, 5.5), O)
    ax.text(153, 20, "failed\ncall", ha="left", va="center", fontsize=6.7, color=O, linespacing=1.0)
    ax.plot([126, 146], [12, 12], color=O, lw=0.9)
    arrow((146, 12), (146, 32.5), O)
    ax.text(145, 16, "repaired call", ha="right", va="center", fontsize=6.7, color=O)
    arrow((83, 15), (83, 27), O)
    ax.text(84.2, 21, "one retry", ha="left", va="center", fontsize=6.7, color=O)
    arrow((137, 32.5), (137, 26), G)
    ax.text(137, 23.6, "answer", ha="center", va="center", fontsize=7, color=G, fontweight="bold")
    fig.savefig(out / "fig1_system_flow.pdf")
    return fig


def fig_gain_cost(D, out):
    """What SFT buys and costs: three dumbbell panels on the same rows."""
    fig, ax = plt.subplots(1, 3, figsize=(TEXT, 58 * MM), gridspec_kw=dict(width_ratios=[1.15, 0.95, 1.1], left=0.175, right=0.985, top=0.80, bottom=0.17, wspace=0.10))
    clar = [r for r in D.a4 if r["gold_action"] == "tool_call"]
    for i, m in enumerate(SFT):
        z = f"zs_{fam(m)}" if f"zs_{fam(m)}_strict" in D.a4[0] else f"zs_{m}"
        pan = [([int(r[f"{z}_strict"]) for r in D.a4], [int(r[f"c1_{m}_strict"]) for r in D.a4]), ([int(r[f"{z}_fc"]) for r in clar], [int(r[f"c1_{m}_fc"]) for r in clar])]
        if m != "FunctionGemma-270M":
            pan.append(([int(r[f"{m}_base_cot_ok"]) for r in D.w1], [int(r[f"{m}_sft_closed_ok"]) for r in D.w1]))
        for a, (b, c) in zip(ax, pan):
            vb, vc = acc(b), acc(c)
            a.annotate("", (vc[0], i), (vb[0], i), arrowprops=dict(arrowstyle="-", color=COLOR[m], lw=1.6, alpha=0.35, shrinkA=0, shrinkB=0), zorder=2)
            point(a, i, vb, m, filled=False)
            point(a, i, vc, m)
            a.text(1.0, i, signed(vc[0] - vb[0]), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.8, color=INK)
    ref = acc([int(r["zs_Qwen3.5-9B_strict"]) for r in D.a4])[0]
    ax[0].axvline(ref, color=COLOR["Qwen3.5-9B"], lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax[0].text(ref - 1, 6.42, "untrained\nQwen3.5-9B", ha="right", va="bottom", fontsize=6.3, color=COLOR["Qwen3.5-9B"], linespacing=0.95)
    for a, t, x, lim, tk in zip(ax, ["(a) Gain: Natural-1000", "(b) Gain: fewer false clarify", "(c) Cost: closed-thinking CoT"],
                                ["Strict accuracy (%, n = 1,000)", f"False clarify (%, n = {len(clar)})", "Accuracy on WM-197 (%, n = 197)"], [(0, 101), (-2, 80), (12, 109)], [range(0, 81, 20), range(0, 61, 20), range(20, 101, 20)]):
        rows_axis(a, SFT, a is ax[0])
        a.set(xlim=lim, xlabel=x, xticks=tk)
        a.set_title(t, pad=11)
        a.text(1.0, 1.015, "change, pp", transform=a.transAxes, ha="right", va="bottom", fontsize=6.3, color=GREY)
    ax[2].text(16, 6, "no thinking mode", va="center", fontsize=6.6, color=GREY, style="italic")
    fig.legend(handles=[Line2D([], [], **KEY, mfc="white", label="untrained"), Line2D([], [], **KEY, label="after SFT")], loc="upper left", bbox_to_anchor=(0.165, 1.0), ncols=2, handletextpad=0.2, columnspacing=1.6, borderpad=0.1)
    fig.savefig(out / "fig2_gain_cost.pdf")
    return fig


def fig_thinking(D, out):
    """Fine-tuned minus untrained CoT under three comparisons."""
    fig, ax = plt.subplots(figsize=(COL, 76 * MM), gridspec_kw=dict(left=0.315, right=0.985, top=0.855, bottom=0.125))
    grp = [("LFM3-1.7B", "WM-197", D.w1), ("LFM3-1.7B", "WM-461", D.w4), ("MiniCPM5-2B", "WM-197", D.w1), ("MiniCPM5-2B", "WM-461", D.w4), ("MiniCPM5-1B-Q5", "WM-197", D.w1), ("MiniCPM5-1B-Q4", "WM-197", D.w1)]
    for g, (m, s, R) in enumerate(grp):
        N = [r for r in R if r[f"{m}_base_think_trunc"] == "0" and r[f"{m}_sft_think_trunc"] == "0"]
        if g % 2 == 0:
            ax.axhspan(g - 0.5, g + 0.5, color="#F5F5F5", lw=0, zorder=0)
        for k, (S, b, c, mk, fill) in enumerate(((R, "base_cot", "sft_closed", "s", "white"), (R, "base_think", "sft_think", "o", "white"), (N, "base_think", "sft_think", "o", None))):
            for tag, dx, al in (("ok", 0, 1),):
                st = paired_item_bootstrap([int(r[f"{m}_{b}_{tag}"]) for r in S], [int(r[f"{m}_{c}_{tag}"]) for r in S])
                lo, hi = st["ci95_pp"]
                y = g + (k - 1) * 0.27
                ax.errorbar(st["diff_pp"], y, xerr=[[st["diff_pp"] - lo], [hi - st["diff_pp"]]], fmt=mk, ms=4.2, color=COLOR[m], mfc=fill or COLOR[m], mew=1, elinewidth=0.9, zorder=4)
        # the same three differences when only FINAL: lines count
            nb = paired_item_bootstrap([int(r[f"{m}_{b}_nofb"]) for r in S], [int(r[f"{m}_{c}_nofb"]) for r in S])["diff_pp"]
            ax.plot(nb, y, marker="|", ms=5.5, color=INK, mew=1.1, zorder=5)
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_ylim(5.5, -0.5)
    ax.set_yticks(range(6), [f"{LABEL[m]}\n{s}" for m, s, _ in grp], linespacing=1.05)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-38, 25), xlabel="Fine-tuned \u2212 untrained CoT accuracy (pp)", xticks=[-30, -20, -10, 0, 10, 20])
    h = [Line2D([], [], color=GREY, marker="s", mfc="white", lw=0.9, ms=4.2, label="both closed"), Line2D([], [], color=GREY, marker="o", mfc="white", lw=0.9, ms=4.2, label="both thinking, all items"),
         Line2D([], [], color=GREY, marker="o", lw=0.9, ms=4.2, label="both thinking, both finish"), Line2D([], [], color=INK, marker="|", lw=0, ms=5.5, mew=1.1, label="only FINAL: lines count")]
    fig.legend(handles=h, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.005), columnspacing=1.0, handletextpad=0.4, handlelength=1.6, borderpad=0.1)
    fig.savefig(out / "fig3_thinking.pdf")
    return fig


def fig_tool_cot(D, out):
    """Tool calls against CoT by type of item, and latency."""
    M = ["MiniCPM5-2B", "LFM3-1.7B", "Qwen3.5-2B", "Qwen3.5-0.8B", "MiniCPM5-1B-Q5", "FunctionGemma-270M"]
    fig, ax = plt.subplots(1, 4, figsize=(TEXT, 58 * MM), gridspec_kw=dict(left=0.175, right=0.99, top=0.80, bottom=0.17, wspace=0.09, width_ratios=[1, 1, 1, 1.05]))
    dom = [r for r in D.a3 if r["regime"] == "domain"]
    conv = [r for r in dom if D.by[r["item_id"]]["units_conv"] == "1"]
    sets = [("(a) Unit conversions", conv), ("(b) Other domain items", [r for r in dom if r not in conv]), ("(c) Word math", [r for r in D.a3 if r["regime"] != "domain"])]
    for a, (t, R) in zip(ax, sets):
        for i, m in enumerate(M):
            tool = acc([D.tol[m][r["item_id"]] for r in R])
            ck = f"cot_{m}_ok" if f"cot_{m}_ok" in R[0] else f"cot_{fam(m)}_ok"
            cot = acc([int(r[ck]) for r in R])
            point(a, i, cot, m, filled=False, dy=0.17)
            point(a, i, tool, m, dy=-0.17)
            if f"cot_{m}-2048_ok" in R[0]:
                c2 = 100 * sum(int(r[f"cot_{m}-2048_ok"]) for r in R) / len(R)
                a.plot(c2, i + 0.17, marker="x", ms=4.2, mew=1.2, color=INK, zorder=6)
        rows_axis(a, M, a is ax[0])
        a.set(xlim=(-4, 104), xticks=range(0, 101, 25), xlabel=f"Accuracy (%, n = {len(R)})")
        a.set_title(t)
    a = ax[3]
    T = D.lat["t4_gpu_matched_688"]
    for i, m in enumerate(M):
        if m in T:
            for d, k, f in ((-0.17, "tool", True), (0.17, "cot", False)):
                p50, p95 = T[m][f"{k}_e2e_p50_s"], T[m][f"{k}_e2e_p95_s"]
                a.plot([p50, p95], [i + d] * 2, color=COLOR[m], lw=1, zorder=3)
                a.plot(p50, i + d, "o", ms=4.6, color=COLOR[m], mfc=COLOR[m] if f else "white", mew=1, zorder=4)
                a.plot(p95, i + d, "|", ms=6, mew=1.2, color=COLOR[m], zorder=4)
        else:
            a.text(1.05, i, "not measured on T4", va="center", fontsize=6.4, color=GREY, style="italic")
    rows_axis(a, M, False)
    a.set(xscale="log", xlim=(0.9, 32), xlabel="T4 latency (s, all 688 items)")
    a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_title("(d) Latency")
    h = [Line2D([], [], **KEY, label="fine-tuned model, tool call"), Line2D([], [], **KEY, mfc="white", label="untrained model, CoT (1,024 tokens)"), Line2D([], [], color=INK, lw=0, marker="x", ms=4.2, mew=1.2, label="CoT, 2,048 tokens")]
    fig.legend(handles=h, loc="upper left", ncols=3, bbox_to_anchor=(0.165, 1.0), handletextpad=0.2, columnspacing=1.6, borderpad=0.1)
    fig.savefig(out / "fig4_tool_vs_cot.pdf")
    return fig


def fig_errors(D, out):
    C = [("wrong arguments", ["right_tool_wrong_args"], "#274B6D"), ("call instead of clarify", ["call_instead_of_clarify"], "#E9B949"), ("wrong tool", ["wrong_tool"], "#A85B32"),
         ("clarify instead of call", ["clarify_instead_of_call"], "#BCD6EA"), ("solver error", ["engine_error"], "#7C6A9C"), ("other", ["wrong_clarify_param", "reject_errors", "invalid_json"], "#222222")]
    fig, ax = plt.subplots(1, 2, figsize=(TEXT, 68 * MM), gridspec_kw=dict(left=0.175, right=0.985, top=0.82, bottom=0.145, wspace=0.06, width_ratios=[1.45, 1]))
    a, b = ax
    U = [i for i in D.core]
    for i, m in enumerate(ALL11):
        x = 0.0
        for n, codes, c in C:
            v = 100 * sum(D.err[m][j] in codes for j in U) / len(U)
            a.barh(i, v, left=x, height=0.66, color=c, edgecolor="white", lw=0.4, zorder=3)
            if n == "wrong arguments":
                a.text(v - 0.6 if v > 8 else v / 2, i, f"{v:.1f}", ha="right" if v > 8 else "center", va="center", color="white", fontsize=6.4, zorder=4)
            x += v
        a.text(x + 0.9, i, f"{x:.1f}", va="center", fontsize=6.8)
        for k, col, mk in (("units_conv", True, "s"), ("units_wp", True, "x")):
            I = [r["item_id"] for r in D.man if r["unseen_core"] == "1" and r[k] == "1"]
            point(b, i, acc([D.tol[m][j] for j in I]), m, filled=col, marker=mk, ms=4.2)
    for z in ax:
        rows_axis(z, ALL11, z is a)
        z.axhline(2.5, color=INK, lw=0.6, ls=(0, (3, 2)))
    a.set(xlim=(0, 84), xlabel="Share of Unseen-Core items answered wrongly (%, n = 6,627)")
    a.set_title("(a) Kinds of error")
    b.set(xlim=(-3, 103), xlabel="Tolerant accuracy (%)", xticks=range(0, 101, 25))
    b.set_title("(b) Units: problems vs. conversions")
    a.text(83.5, 0.0, "larger, untrained", ha="right", va="center", fontsize=6.4, color=GREY, style="italic")
    a.text(83.5, 3.0, "fine-tuned", ha="right", va="center", fontsize=6.4, color=GREY, style="italic")
    fig.legend(handles=[Patch(color=c, label=n) for n, _, c in C], loc="upper left", ncols=3, bbox_to_anchor=(0.165, 1.005), handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderpad=0.1, labelspacing=0.3)
    fig.legend(handles=[Line2D([], [], **(KEY | dict(marker="x", ms=4.2)), label="word problems (n = 178)"), Line2D([], [], **(KEY | dict(marker="s", ms=4.2)), label="direct conversions (n = 356)")], loc="upper right", bbox_to_anchor=(0.985, 1.005), handletextpad=0.2, borderpad=0.1, labelspacing=0.3)
    fig.savefig(out / "fig5_errors.pdf")
    return fig


def fig_heatmap(D, out):
    B = [("Daily use and action", ["f4c", "karar", "gunluk", "f4b", "f4d"]), ("Domain and units", ["karsit", "taze", "tot", "conv", "wp"]), ("Word math and abstention", ["soru", "gsm1k", "msym", "gsmplus", "umwp", "qbench"]), ("Template-seen", ["g04", "g12", "bosluk"])]
    cols, edges = [], [0]
    for t, ss in B:
        for s in ss:
            if s in ("conv", "wp"):
                I = [r["item_id"] for r in D.man if r["unseen_core"] == "1" and r["units_" + s] == "1"]
                cols.append(({"conv": "Units, conversions", "wp": "Units, problems"}[s], I))
            else:
                keep = {"Template-seen": lambda r: True}.get(t, lambda r: r["unseen_core"] == "1" or r["tr_ood"] == "1")
                cols.append((SUITE[s] + ("\u2020" if s == "f4d" else ""), [r["item_id"] for r in D.man if r["suite"] == s and keep(r)]))
        edges.append(len(cols))
    cols.append(("Unseen-Core", D.core))
    M = np.array([[100 * sum(D.tol[m][i] for i in I) / len(I) for _, I in cols] for m in ALL11])
    fig, ax = plt.subplots(figsize=(TEXT, 87 * MM), gridspec_kw=dict(left=0.175, right=0.93, top=0.91, bottom=0.315))
    xs = np.arange(len(cols), dtype=float)
    for e in edges[1:]:
        xs[e:] += 0.22
    cm = plt.get_cmap("viridis")
    for j, x in enumerate(xs):
        for i in range(len(ALL11)):
            v = M[i, j]
            y = i + (0.22 if i > 2 else 0)
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=cm(v / 100), ec="white", lw=0.5))
            ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=6.4, color="white" if v < 62 else INK, fontweight="bold" if j == len(cols) - 1 else "normal")
    ax.set(xlim=(-0.5, xs[-1] + 0.5), ylim=(len(ALL11) - 0.28, -0.5))
    ax.set_yticks([i + (0.22 if i > 2 else 0) for i in range(len(ALL11))], [LABEL[m] for m in ALL11])
    ax.set_xticks(xs, [f"{n} ({len(I):,})" for n, I in cols], rotation=52, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    for k, (t, _) in enumerate(B):
        l, r = xs[edges[k]] - 0.45, xs[edges[k + 1] - 1] + 0.45
        ax.plot([l, r], [-0.72, -0.72], color=INK, lw=0.8, clip_on=False)
        ax.text((l + r) / 2, -0.85, t, ha="center", va="bottom", fontsize=6.8)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, 100), cmap=cm)
    cax = fig.add_axes([0.945, 0.315, 0.012, 0.595])
    fig.colorbar(sm, cax=cax).outline.set_visible(False)
    cax.set_title("%", fontsize=6.8, fontweight="normal", loc="center")
    cax.tick_params(length=2, labelsize=6.5)
    fig.savefig(out / "fig6_benchmarks.pdf")
    return fig


def fig_lang_quant(D, out):
    fig, ax = plt.subplots(1, 2, figsize=(TEXT, 57 * MM), gridspec_kw=dict(left=0.075, right=0.985, top=0.83, bottom=0.17, wspace=0.60, width_ratios=[1.75, 1]))
    a, b = ax
    L = ["en", "es", "de", "fr", "it", "ar"]
    name = {"en": "English", "es": "Spanish", "de": "German", "fr": "French", "it": "Italian", "ar": "Arabic"}
    S = ["Qwen3.5-9B", "MiniCPM5-2B", "LFM3-1.7B", "Qwen3.5-2B", "Qwen3.5-0.8B", "MiniCPM5-1B-Q5", "FunctionGemma-270M"]
    sets = [[r["item_id"] for r in D.man if r["para9"] == "1" and r["language"] == l] for l in L] + [[r["item_id"] for r in D.man if r["tr_ood"] == "1"]]
    for x, I in enumerate(sets):
        x0 = x + (0.25 if x == 6 else 0)
        if x % 2 == 0:
            a.axvspan(x0 - 0.5, x0 + 0.5, color="#F5F5F5", lw=0, zorder=0)
        for k, m in enumerate(S):
            v, lo, hi = acc([D.tol[m][i] for i in I])
            c = COLOR[m]
            a.errorbar(x0 + (k - 3) * 0.12, v, yerr=[[v - lo], [hi - v]], fmt=MARK[m], ms=3.6, color=c, mfc="white" if m in BIG else c, mew=0.9, elinewidth=0.7, zorder=3)
    a.set_xticks([0, 1, 2, 3, 4, 5, 6.25], [f"{name[l]}\n({len(I)})" for l, I in zip(L, sets)] + [f"Turkish\u2020\n({len(sets[6])})"])
    a.tick_params(axis="x", length=0)
    a.set(ylim=(0, 100), xlim=(-0.5, 6.75), ylabel="Tolerant accuracy (%)")
    a.set_title("(a) Accuracy by language", pad=4)
    q = rd("analyses/a5_quantization_dev678.csv")
    Q = [("MiniCPM5-2B", "q4"), ("MiniCPM5-2B", "q5"), ("LFM3-1.7B", "q4"), ("Qwen3.5-2B", "q4"), ("Qwen3.5-0.8B", "q4"), ("MiniCPM5-1B", "q4"), ("MiniCPM5-1B", "q5"), ("FunctionGemma-270M", "q4")]
    for i, (m, k) in enumerate(Q):
        st = paired_item_bootstrap([int(r[f"{m}_f16_ok"]) for r in q], [int(r[f"{m}_{k}_ok"]) for r in q])
        c = COLOR.get(m) or COLOR["MiniCPM5-1B-" + k.upper()]
        b.errorbar(st["diff_pp"], i, xerr=[[st["diff_pp"] - st["ci95_pp"][0]], [st["ci95_pp"][1] - st["diff_pp"]]], fmt="o", ms=4.4, color=c, elinewidth=0.9, zorder=3)
    rows_axis(b, [f"{m}, {k.upper()}" for m, k in Q])
    b.axvline(0, color=INK, lw=0.7, zorder=1)
    b.set(xlabel="Change from F16 on Dev-678 (pp)", xlim=(-6, 3.4), xticks=[-4, -2, 0, 2])
    b.set_title("(b) Quantization", pad=4)
    h = [Line2D([], [], color=COLOR[m], lw=0, marker=MARK[m], ms=4, mfc="white" if m in BIG else COLOR[m], mew=0.9, label=LABEL[m] + (" (untrained)" if m in BIG else "")) for m in S]
    fig.legend(handles=h, loc="upper left", ncols=4, bbox_to_anchor=(0.055, 1.005), handletextpad=0.2, columnspacing=1.2, borderpad=0.1, labelspacing=0.3)
    fig.savefig(out / "fig7_language_quantization.pdf")
    return fig


def fig_mac(D, out):
    fig, ax = plt.subplots(figsize=(COL, 58 * MM), gridspec_kw=dict(left=0.135, right=0.98, top=0.975, bottom=0.165))
    W = D.lat["apple_silicon_metal_single_slot"]
    off = {"Qwen3.5-9B": (0, 9, "center"), "MiniCPM5-2B": (0, 6, "left"), "LFM3-1.7B": (-5, 8, "right"), "Qwen3.5-2B": (12, -4, "left"), "LFM3-1.7B-v3": (-6, 2, "right"), "Qwen3.5-0.8B": (-5, 7, "right"),
           "MiniCPM5-1B-Q5": (17, 1, "left"), "MiniCPM5-1B-Q4": (3, -6, "left"), "FunctionGemma-270M": (4, 8, "left")}
    for m, (dx, dy, ha) in off.items():
        w = W[m]["warm_n97"]
        v = acc([D.tol[m][i] for i in D.core])[0]
        x, x2 = w["e2e_p50_ms"] / 1000, w["e2e_p95_ms"] / 1000
        c = COLOR[m]
        ax.plot([x, x2], [v, v], color=c, lw=1, zorder=2)
        ax.plot(x2, v, "|", color=c, ms=5, mew=1.1, zorder=2)
        ax.errorbar(x, v, fmt=MARK[m], ms=5, color=c, mfc="white" if m in BIG else c, mew=1, zorder=3)
        ax.annotate(LABEL[m] + ("\n(untrained)" if m in BIG else ""), (x, v), (dx, dy), textcoords="offset points", ha=ha, va="center" if abs(dy) < 4 else ("bottom" if dy > 0 else "top"), fontsize=6.7, color=c, linespacing=0.95)
    ax.set(xscale="log", xlim=(0.2, 12), ylim=(15, 90), xlabel="Latency on a Mac: median, bar to 95th percentile (s)", ylabel="Unseen-Core tolerant accuracy (%)")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(axis="y", color="#EBEBEB", lw=0.5)
    ax.set_axisbelow(True)
    fig.savefig(out / "fig8_mac_latency.pdf")
    return fig


def fig_forest(D, out):
    T = [("paren_repair_one_retry", "Structural recovery (2B)", "All 18 benchmarks", 1), ("1b_q5km_mixed", "Q5KM instead of Q4KM (1B)", "Decontaminated core", 1),
         ("second_pass_base_cot", "Second pass: untrained CoT", "Held-out routing", 0), ("trunc_guarded_cot_expl", "Same, truncation-guarded", "Held-out routing", 2), ("arabic_unit_prompt_tag", "Arabic unit prompt tag", "Non-unit tag items", 0),
         ("base_plan_engine_hybrid", "Untrained plan + solver", "WM-197", 0), ("lora_checkpoint_soup", "LoRA checkpoint soup", "Dev-678 (F16)", 0), ("majority_vote_n5", "Majority vote (N = 5)", "Dev-678", 0),
         ("paren_repair_abst_guard", "Parenthesis repair + guard", "Out of sample", 0), ("selector_narrowing_k6", "Selector narrowing (K = 6)", "Dev-678", 0), ("2b_q5km_mixed", "Q5KM instead of Q4KM (2B)", "Dev-678", 0),
         ("lora_scale_1b", "LoRA scale (1B)", "Dev-678 (F16)", 0), ("runtime_lora_parity", "LoRA applied at run time", "Dev-678", 0), ("selector_rule_patch", "Selector rule patch", "Changed items", 0)]
    by = defaultdict(list)
    for r in rd("analyses/s5_interventions.csv"):
        by[r["intervention_id"]].append((int(r["base_ok"]), int(r["cand_ok"])))
    fig, ax = plt.subplots(figsize=(TEXT, 74 * MM), gridspec_kw=dict(left=0.475, right=0.72, top=0.90, bottom=0.12))
    PASS, FAIL = "#0072B2", "#6B6B6B"
    for i, (k, n, pool, kind) in enumerate(T):
        b, c = zip(*by[k])
        st = paired_item_bootstrap(b, c)
        col = PASS if kind == 1 else FAIL
        lo, hi = st["ci95_pp"]
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, xmin=-1.94, xmax=2.14, color="#F5F5F5", lw=0, clip_on=False, zorder=0)
        ax.errorbar(st["diff_pp"], i, xerr=[[st["diff_pp"] - lo], [hi - st["diff_pp"]]], fmt="D" if kind == 1 else "o", ms=2.6, color=col, mfc="white" if kind == 2 else col, mew=1, elinewidth=1, zorder=3)
        w = "bold" if kind == 1 else "normal"
        tr = ax.get_yaxis_transform()
        ax.text(-1.91, i, n, transform=tr, va="center", fontweight=w)
        ax.text(-0.87, i, f"{pool}", transform=tr, va="center", ha="left", fontsize=6.6, color=GREY)
        ax.text(-0.07, i, f"{len(b):,}", transform=tr, va="center", ha="right", fontsize=6.6, color=GREY)
        ax.text(1.28, i, signed(st["diff_pp"], 2), transform=tr, va="center", ha="right", fontweight=w)
        ax.text(1.32, i, f"[{signed(lo, 2)}, {signed(hi, 2)}]", transform=tr, va="center", ha="left", fontsize=6.6)
        ax.text(2.12, i, f"+{sum(y > x for x, y in by[k])} / \u2212{sum(y < x for x, y in by[k])}", transform=tr, va="center", ha="right", fontsize=6.6, color=GREY)
    for x, t, ha in ((-1.91, "Intervention", "left"), (-0.87, "Decision pool", "left"), (-0.07, "n", "right"), (1.05, "change [95% interval]", "left"), (2.12, "fixed/broken", "right")):
        ax.text(x, 1.02, t, transform=ax.transAxes, ha=ha, va="bottom", fontweight="bold")
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_ylim(len(T) - 0.5, -0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-14, 17), xlabel="Change in accuracy (pp)", xticks=range(-10, 16, 5))
    fig.legend(handles=[Line2D([], [], color=PASS, marker="D", lw=1, ms=3, label="passes all gates"), Line2D([], [], color=FAIL, marker="o", lw=1, ms=3, label="fails a gate"), Line2D([], [], color=FAIL, marker="o", mfc="white", lw=1, ms=3, label="exploratory")],
               loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.01), handlelength=1.6, borderpad=0.1)
    fig.savefig(out / "fig9_interventions.pdf")
    return fig


ALL = {"flow": fig_flow, "gain": fig_gain_cost, "thinking": fig_thinking, "tool": fig_tool_cot, "errors": fig_errors, "heatmap": fig_heatmap, "language": fig_lang_quant, "mac": fig_mac, "forest": fig_forest}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D = Data()
    for k, f in ALL.items():
        if not a.only or k in a.only.split(","):
            f(D, out)
            print("drawn:", k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
