#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
figures.py — Regenerate the paper's 7 empirical data figures (Figures 2–8) as standalone
vector SVGs using ONLY Python stdlib + numpy and `data/` (zero plotting dependencies).

Covered figures (7 of 8; Figure 1 is a schematic system-flow diagram):
  - fig2_sft_gain_erosion.svg    : Natural-1000 SFT gain, false-clarify collapse, WM-197 CoT modes
  - fig3_tool_vs_cot_pareto.svg  : Matched 688-item accuracy vs T4 p95 latency
  - fig4_exam_heatmap.svg        : 18-suite x 11-model Unseen-All tolerant accuracy heatmap
  - fig5_error_taxonomy.svg      : 8-class Unseen-Core error breakdown & Units-conv vs Units-WP
  - fig6_lang_quant.svg          : Parallel-9 + TR-OOD language profile & Dev-678 quantization
  - fig7_mac_metal_pareto.svg    : Apple Silicon Metal latency/memory vs Unseen-Core accuracy
  - fig8_interventions_forest.svg: Forest plot of 13 staged interventions + 1 exploratory arm

Usage:
    python stats/figures.py --out-dir /tmp/paper_figures
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stats import stats_lib as SL  # noqa: E402

SUITE_DISPLAY: dict[str, str] = {
    "karar": "Decision",
    "taze": "Fresh",
    "f4c": "Short",
    "gunluk": "Daily",
    "f4b": "Ambiguous",
    "karsit": "Contrast",
    "qbench": "QuestBench",
    "umwp": "UMWP",
    "birim": "Units",
    "tot": "ToT-Time",
    "soru": "WordArith",
    "gsm1k": "GSM1k",
    "gsmplus": "GSM-Plus",
    "msym": "MultiWM",
    "g04": "FollowUp",
    "g12": "Distractor",
    "bosluk": "HeldOut",
    "f4d": "TR-OOD",
}

MODEL_COLORS: dict[str, str] = {
    "DeepSeek-V4.1-Flash": "#222222",
    "Gemma-4-31B": "#117733",
    "Qwen3.5-9B": "#332288",
    "MiniCPM5-2B": "#0072B2",
    "LFM3-1.7B": "#D55E00",
    "Qwen3.5-2B": "#009E73",
    "LFM3-1.7B-v3": "#E69F00",
    "Qwen3.5-0.8B": "#56B4E9",
    "MiniCPM5-1B-Q5": "#CC79A7",
    "MiniCPM5-1B-Q4": "#882255",
    "FunctionGemma-270M": "#666666",
}

PRIMARY_11: list[str] = list(MODEL_COLORS.keys())


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _acc(vals: list[int]) -> float:
    return 100.0 * sum(vals) / len(vals) if vals else 0.0


class SvgCanvas:
    """Minimal pure-stdlib SVG builder for crisp publication-style vector charts."""

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.els: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="Arial, Helvetica, sans-serif">',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        ]

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = "#333", sw: float = 1.2, dash: str = "") -> None:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.els.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{da}/>'
        )

    def rect(self, x: float, y: float, w: float, h: float, fill: str, stroke: str = "none", sw: float = 0.5) -> None:
        self.els.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(0.0, w):.2f}" height="{max(0.0, h):.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def circle(self, cx: float, cy: float, r: float, fill: str, stroke: str = "#fff", sw: float = 1.0) -> None:
        self.els.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        txt: str,
        size: float = 10.0,
        fill: str = "#1a1a1a",
        anchor: str = "middle",
        weight: str = "normal",
    ) -> None:
        esc = html.escape(txt)
        self.els.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc}</text>'
        )

    def save(self, path: Path) -> Path:
        path.write_text("\n".join(self.els + ["</svg>"]) + "\n", encoding="utf-8")
        return path


def _draw_axes(
    svg: SvgCanvas,
    x0: float,
    y0: float,
    w: float,
    h: float,
    y_min: float,
    y_max: float,
    title: str,
    y_ticks: list[float],
) -> None:
    svg.text(x0 + w / 2, y0 - 10, title, size=11, weight="bold")
    for yt in y_ticks:
        py = y0 + h - (yt - y_min) / (y_max - y_min) * h
        svg.line(x0, py, x0 + w, py, stroke="#e2e8f0", sw=0.8)
        svg.text(x0 - 6, py + 3.5, f"{yt:.0f}", size=9, anchor="end", fill="#475569")
    svg.line(x0, y0, x0, y0 + h, stroke="#334155", sw=1.1)
    svg.line(x0, y0 + h, x0 + w, y0 + h, stroke="#334155", sw=1.1)


def build_figures(out_dir: Path, repo_root: Path = REPO_ROOT) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = repo_root / "data"
    manifest = _read_csv(data_dir / "manifest.csv")
    records = {
        m: {r["item_id"]: r for r in _read_csv(data_dir / "records" / f"{m}.csv")}
        for m in PRIMARY_11
    }
    a3 = _read_csv(data_dir / "analyses" / "a3_tool_vs_cot_688.csv")
    wm = _read_csv(data_dir / "analyses" / "a3_wm197_cot_modes.csv")
    a4 = _read_csv(data_dir / "analyses" / "a4_natural1000.csv")
    a5 = _read_csv(data_dir / "analyses" / "a5_quantization_dev678.csv")
    s5 = _read_csv(data_dir / "analyses" / "s5_interventions.csv")
    b2 = json.loads((data_dir / "summary" / "b2_latency_memory.json").read_text("utf-8"))

    written: list[Path] = []

    # --- Figure 2: SFT gain, FC collapse, WM-197 CoT modes ---
    svg2 = SvgCanvas(780, 270)
    _draw_axes(svg2, 48, 36, 190, 185, 0, 80, "(a) Natural-1000 Strict Gain", [0, 20, 40, 60, 80])
    _draw_axes(svg2, 290, 36, 175, 185, 0, 70, "(b) False-Clarify (n=818)", [0, 20, 40, 60])
    _draw_axes(svg2, 518, 36, 235, 185, 55, 100, "(c) WM-197 CoT & Plan Modes", [60, 70, 80, 90, 100])
    a4_tc = [r for r in a4 if r["gold_action"] == "tool_call"]
    for sft_m, zs_m in [
        ("MiniCPM5-2B", "MiniCPM5-2B"),
        ("LFM3-1.7B", "LFM3-1.7B"),
        ("Qwen3.5-2B", "Qwen3.5-2B"),
        ("Qwen3.5-0.8B", "Qwen3.5-0.8B"),
        ("MiniCPM5-1B-Q5", "MiniCPM5-1B"),
    ]:
        col = MODEL_COLORS[sft_m]
        za = _acc([int(r[f"zs_{zs_m}_strict"]) for r in a4])
        ca = _acc([int(r[f"c1_{sft_m}_strict"]) for r in a4])
        zf = _acc([int(r[f"zs_{zs_m}_fc"]) for r in a4_tc])
        cf = _acc([int(r[f"c1_{sft_m}_fc"]) for r in a4_tc])
        y1 = 36 + 185 - za / 80.0 * 185
        y2 = 36 + 185 - ca / 80.0 * 185
        svg2.line(82, y1, 202, y2, stroke=col, sw=1.8)
        svg2.circle(82, y1, 3.8, "#fff", col, 1.4)
        svg2.circle(202, y2, 3.8, col)
        fy1 = 36 + 185 - zf / 70.0 * 185
        fy2 = 36 + 185 - cf / 70.0 * 185
        svg2.line(322, fy1, 432, fy2, stroke=col, sw=1.8)
        svg2.circle(322, fy1, 3.8, "#fff", col, 1.4)
        svg2.circle(432, fy2, 3.8, col)
    svg2.text(82, 236, "Zero-Shot", size=9)
    svg2.text(202, 236, "SFT (v4)", size=9)
    svg2.text(322, 236, "Zero-Shot", size=9)
    svg2.text(432, 236, "SFT (v4)", size=9)

    wm_labels = ["Base CoT", "Closed CoT", "Think CoT*", "SFT Tool"]
    for idx_lbl, lbl in enumerate(wm_labels):
        svg2.text(548 + idx_lbl * 60, 236, lbl, size=8.5)
    for m_wm in ("MiniCPM5-2B", "LFM3-1.7B"):
        col = MODEL_COLORS[m_wm]
        ys = [
            _acc([int(r[f"{m_wm}_base_cot_ok"]) for r in wm]),
            _acc([int(r[f"{m_wm}_sft_closed_ok"]) for r in wm]),
            _acc([int(r[f"{m_wm}_sft_think_ok"]) for r in wm]),
            _acc([int(r[f"{m_wm}_sft_tool_ok"]) for r in wm]),
        ]
        pts = [(548 + i * 60, 36 + 185 - (y - 55.0) / 45.0 * 185) for i, y in enumerate(ys)]
        for i in range(len(pts) - 1):
            svg2.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], stroke=col, sw=1.7)
        for px, py in pts:
            svg2.circle(px, py, 3.8, col)
    written.append(svg2.save(out_dir / "fig2_sft_gain_erosion.svg"))

    # --- Figure 3: Tool vs CoT Pareto (688 items) ---
    svg3 = SvgCanvas(680, 270)
    _draw_axes(svg3, 52, 36, 265, 185, 0, 100, "(a) Domain Calculations (n=227)", [0, 25, 50, 75, 100])
    _draw_axes(svg3, 382, 36, 265, 185, 0, 100, "(b) Word-Math (n=461)", [0, 25, 50, 75, 100])
    a3_dom = [r for r in a3 if r["regime"] == "domain"]
    a3_wrd = [r for r in a3 if r["regime"] == "word_math"]
    t4_lat = b2["t4_gpu_matched_688"]

    def _lx(sec: float, x0: float, w: float) -> float:
        lo_l, hi_l = math.log10(0.8), math.log10(60.0)
        return x0 + (math.log10(max(0.8, sec)) - lo_l) / (hi_l - lo_l) * w

    for m_p, cot_k in [
        ("MiniCPM5-2B", "MiniCPM5-2B"),
        ("LFM3-1.7B", "LFM3-1.7B"),
        ("Qwen3.5-2B", "Qwen3.5-2B"),
        ("Qwen3.5-0.8B", "Qwen3.5-0.8B"),
        ("MiniCPM5-1B-Q5", "MiniCPM5-1B"),
        ("Qwen3.5-9B", "Qwen3.5-9B"),
    ]:
        li = t4_lat[m_p]
        col = MODEL_COLORS[m_p]
        dt = _acc([int(records[m_p][r["item_id"]]["tolerant"]) for r in a3_dom])
        dc = _acc([int(r[f"cot_{cot_k}_ok"]) for r in a3_dom])
        wt = _acc([int(records[m_p][r["item_id"]]["tolerant"]) for r in a3_wrd])
        wc = _acc([int(r[f"cot_{cot_k}_ok"]) for r in a3_wrd])
        x_t1, x_c1 = _lx(li["tool_e2e_p95_s"], 52, 265), _lx(li["cot_e2e_p95_s"], 52, 265)
        y_t1, y_c1 = 36 + 185 - dt / 100.0 * 185, 36 + 185 - dc / 100.0 * 185
        svg3.line(x_t1, y_t1, x_c1, y_c1, stroke=col, sw=1.4)
        svg3.circle(x_t1, y_t1, 4.0, col)
        svg3.circle(x_c1, y_c1, 4.0, "#fff", col, 1.4)
        x_t2, x_c2 = _lx(li["tool_e2e_p95_s"], 382, 265), _lx(li["cot_e2e_p95_s"], 382, 265)
        y_t2, y_c2 = 36 + 185 - wt / 100.0 * 185, 36 + 185 - wc / 100.0 * 185
        svg3.line(x_t2, y_t2, x_c2, y_c2, stroke=col, sw=1.4)
        svg3.circle(x_t2, y_t2, 4.0, col)
        svg3.circle(x_c2, y_c2, 4.0, "#fff", col, 1.4)
    svg3.text(184, 248, "Pooled T4 p95 Latency (log scale, s)", size=9.5)
    svg3.text(514, 248, "Pooled T4 p95 Latency (log scale, s)", size=9.5)
    written.append(svg3.save(out_dir / "fig3_tool_vs_cot_pareto.svg"))

    # --- Figure 4: 18-suite x 11-model heatmap ---
    suites_ord = list(SUITE_DISPLAY.keys())
    svg4 = SvgCanvas(720, 440)
    svg4.text(390, 22, "Tolerant Accuracy Across 18 Suites and 11 Models (%)", size=12, weight="bold")
    cw, ch = 52.0, 19.5
    ox, oy = 105.0, 42.0
    for j, m in enumerate(PRIMARY_11):
        svg4.text(ox + j * cw + cw / 2, oy + 18 * ch + 16, m[:10], size=8)
    for i, su in enumerate(suites_ord):
        sub = [r for r in manifest if r["suite"] == su and int(r["unseen_all"]) == 1]
        if not sub:
            sub = [r for r in manifest if r["suite"] == su]
        svg4.text(ox - 8, oy + i * ch + 13, SUITE_DISPLAY[su], size=9, anchor="end")
        for j, m in enumerate(PRIMARY_11):
            val = _acc([int(records[m][r["item_id"]]["tolerant"]) for r in sub])
            shade = int(245 - (val / 100.0) * 165)
            fill = f"rgb({shade},{min(255, shade + 15)},245)"
            svg4.rect(ox + j * cw, oy + i * ch, cw - 1, ch - 1, fill=fill)
            svg4.text(ox + j * cw + cw / 2, oy + i * ch + 13, f"{val:.1f}", size=8)
    written.append(svg4.save(out_dir / "fig4_exam_heatmap.svg"))

    # --- Figure 5: Error taxonomy & Units-conv vs Units-WP ---
    uc_rows = [r for r in manifest if int(r["unseen_core"]) == 1]
    err_palette = [
        ("right_tool_wrong_args", "#D55E00"),
        ("call_instead_of_clarify", "#E69F00"),
        ("wrong_tool", "#0072B2"),
        ("clarify_instead_of_call", "#56B4E9"),
        ("engine_error", "#CC79A7"),
        ("wrong_clarify_param", "#009E73"),
        ("reject_errors", "#882255"),
        ("invalid_json", "#444444"),
    ]
    svg5 = SvgCanvas(760, 300)
    svg5.text(235, 22, "(a) Unseen-Core 8-Class Error Share (%)", size=11, weight="bold")
    svg5.text(575, 22, "(b) Units-conv (356) vs Units-WP (178)", size=11, weight="bold")
    u_conv = [r for r in uc_rows if int(r["units_conv"]) == 1]
    u_wp = [r for r in uc_rows if int(r["units_wp"]) == 1]
    for idx_m, m in enumerate(PRIMARY_11):
        ry = 40 + idx_m * 21
        svg5.text(128, ry + 11, m[:15], size=8.5, anchor="end")
        cur_x = 134.0
        for cat, c_hex in err_palette:
            pct = 100.0 * sum(1 for r in uc_rows if records[m][r["item_id"]]["error_code"] == cat) / len(uc_rows)
            bw = pct / 80.0 * 240.0
            svg5.rect(cur_x, ry + 2, bw, 13, fill=c_hex)
            cur_x += bw
        cv = _acc([int(records[m][r["item_id"]]["tolerant"]) for r in u_conv])
        wv = _acc([int(records[m][r["item_id"]]["tolerant"]) for r in u_wp])
        svg5.rect(440, ry + 1, cv / 100.0 * 270.0, 6.5, fill="#0072B2")
        svg5.rect(440, ry + 8.5, wv / 100.0 * 270.0, 6.5, fill="#D55E00")
    written.append(svg5.save(out_dir / "fig5_error_taxonomy.svg"))

    # --- Figure 6: Parallel-9 language profile & Dev-678 quantization ---
    svg6 = SvgCanvas(720, 270)
    _draw_axes(svg6, 50, 36, 290, 185, 20, 100, "(a) Parallel-9 + TR-OOD Profile", [20, 40, 60, 80, 100])
    _draw_axes(svg6, 400, 36, 275, 185, 50, 95, "(b) Dev-678 Quantization Sensitivity", [50, 65, 80, 95])
    langs = ["en", "es", "de", "fr", "it", "ar"]
    p9 = [r for r in manifest if int(r["para9"]) == 1]
    tr = [r for r in manifest if int(r["tr_ood"]) == 1]
    for idx_l, lg in enumerate(langs + ["tr*"]):
        svg6.text(65 + idx_l * 43, 236, lg, size=9)
    for m in PRIMARY_11[:-1]:
        col = MODEL_COLORS[m]
        ys = [_acc([int(records[m][r["item_id"]]["tolerant"]) for r in p9 if r["language"] == lg]) for lg in langs]
        ys.append(_acc([int(records[m][r["item_id"]]["tolerant"]) for r in tr]))
        pts = [(65 + i * 43, 36 + 185 - (y - 20.0) / 80.0 * 185) for i, y in enumerate(ys)]
        for i in range(5):
            svg6.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], stroke=col, sw=1.4)
        for px, py in pts:
            svg6.circle(px, py, 3.2, col)

    for idx_q, ql in enumerate(["F16", "Q4KM-mixed", "Q5KM-mixed"]):
        svg6.text(435 + idx_q * 102, 236, ql, size=9)
    for fam, col_m in [
        ("MiniCPM5-2B", "MiniCPM5-2B"),
        ("LFM3-1.7B", "LFM3-1.7B"),
        ("Qwen3.5-2B", "Qwen3.5-2B"),
        ("Qwen3.5-0.8B", "Qwen3.5-0.8B"),
        ("MiniCPM5-1B", "MiniCPM5-1B-Q4"),
        ("FunctionGemma-270M", "FunctionGemma-270M"),
    ]:
        col = MODEL_COLORS[col_m]
        vals = [
            _acc([int(r[f"{fam}_f16_ok"]) for r in a5]),
            _acc([int(r[f"{fam}_q4_ok"]) for r in a5]),
        ]
        if fam in ("MiniCPM5-1B", "MiniCPM5-2B"):
            vals.append(_acc([int(r[f"{fam}_q5_ok"]) for r in a5]))
        pts = [(435 + i * 102, 36 + 185 - (v - 50.0) / 45.0 * 185) for i, v in enumerate(vals)]
        for i in range(len(pts) - 1):
            svg6.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], stroke=col, sw=1.6)
        for px, py in pts:
            svg6.circle(px, py, 3.8, col)
    written.append(svg6.save(out_dir / "fig6_lang_quant.svg"))

    # --- Figure 7: Apple Silicon Metal Pareto ---
    svg7 = SvgCanvas(460, 290)
    _draw_axes(svg7, 56, 36, 365, 200, 15, 90, "Apple Silicon Metal Pareto (Warm n=97)", [20, 40, 60, 80])
    mac_d = b2["apple_silicon_metal_single_slot"]
    for m in PRIMARY_11:
        if m not in mac_d or "warm_n97" not in mac_d[m]:
            continue
        e50 = mac_d[m]["warm_n97"]["e2e_p50_s"]
        q_gb = mac_d[m]["quantized_gb"] or 0.5
        acc_uc = _acc([int(records[m][r["item_id"]]["tolerant"]) for r in uc_rows])
        px = 56 + (math.log10(e50) - math.log10(0.25)) / (math.log10(9.0) - math.log10(0.25)) * 365
        py = 36 + 200 - (acc_uc - 15.0) / 75.0 * 200
        svg7.circle(px, py, 4.0 + 2.2 * math.sqrt(q_gb), MODEL_COLORS[m])
        svg7.text(px, py - 8, m[:12], size=7.8)
    svg7.text(238, 265, "Warm Single-Slot E2E p50 Latency (log scale, s)", size=9.5)
    written.append(svg7.save(out_dir / "fig7_mac_metal_pareto.svg"))

    # --- Figure 8: Forest plot of 14 staged interventions + 1 exploratory arm ---
    by_iv: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in s5:
        by_iv[r["intervention_id"]].append(r)
    iv_order = list(by_iv.keys())
    svg8 = SvgCanvas(720, 380)
    svg8.text(360, 22, "All 14 Staged Inference Interventions + 1 Exploratory Arm (pp, 95% CI)", size=11, weight="bold")
    x_zero = 220.0 + (0.0 - (-14.0)) / (18.0 - (-14.0)) * 360.0
    svg8.line(x_zero, 36, x_zero, 355, stroke="#475569", sw=1.0, dash="4,3")
    for idx_i, iv_id in enumerate(iv_order):
        ry = 48 + idx_i * 20
        rows_iv = by_iv[iv_id]
        b_v = [int(r["base_ok"]) for r in rows_iv]
        c_v = [int(r["cand_ok"]) for r in rows_iv]
        st = SL.paired_item_bootstrap(b_v, c_v, n_boot=10000, seed=42)
        fx = sum(c == 1 and b == 0 for b, c in zip(b_v, c_v))
        br = sum(c == 0 and b == 1 for b, c in zip(b_v, c_v))
        col = (
            "#007A53"
            if iv_id in ("1b_q5km_mixed", "paren_repair_one_retry", "paren_repair_retry_lfm3")
            else ("#6B7280" if iv_id.endswith("_expl") else "#B83A3A")
        )
        svg8.text(210, ry + 3, iv_id, size=8.5, anchor="end", fill=col, weight="bold" if col == "#007A53" else "normal")
        x_lo = 220.0 + (max(-14.0, st["ci95_pp"][0]) + 14.0) / 32.0 * 360.0
        x_hi = 220.0 + (min(18.0, st["ci95_pp"][1]) + 14.0) / 32.0 * 360.0
        x_pt = 220.0 + (st["diff_pp"] + 14.0) / 32.0 * 360.0
        svg8.line(x_lo, ry, x_hi, ry, stroke=col, sw=1.8)
        svg8.circle(x_pt, ry, 3.6, "#fff" if iv_id.endswith("_expl") else col, col, 1.3)
        svg8.text(592, ry + 3, f"{st['diff_pp']:+.2f} pp (+{fx}/-{br})", size=8.3, anchor="start", fill=col)
    written.append(svg8.save(out_dir / "fig8_interventions_forest.svg"))

    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate empirical paper figures (Figures 2-8) from data/.")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated SVG figures.")
    args = ap.parse_args()
    paths = build_figures(Path(args.out_dir), REPO_ROOT)
    for p in paths:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
