#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stats_lib.py — Self-contained statistical library (stdlib + numpy only).

Implements:
  - Exact two-sided McNemar test (overflow-free rational arithmetic via fractions.Fraction)
  - Step-down Holm-Bonferroni FWER adjustment and Benjamini-Hochberg FDR adjustment
  - Wilson score 95% confidence interval
  - Cohen's kappa for binary raters
  - Paired item-level bootstrap 95% CI (exact multinomial fast-path for binary {0, 1} vectors)
  - Shared-draw natural cluster bootstrap (3,109 Unseen-Core clusters; 2,792 Decontam-Core clusters)
  - Six-component Daily Use Score (DUS) and 105-cluster stratified bootstrap
"""
from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Iterable

import numpy as np

DUS_WEIGHTS: dict[str, float] = {
    "decision": 0.25,
    "fresh": 0.15,
    "units_conv": 0.10,
    "short": 0.20,
    "multiturn": 0.15,
    "coverage": 0.15,
}

DUS_MICRO_COMPONENTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("decision", "dus_decision", ("karar",)),
    ("fresh", "dus_fresh", ("taze",)),
    ("units_conv", "dus_units_conv", ("birim",)),
    ("short", "dus_short", ("gunluk", "f4c")),
    ("multiturn", "dus_multiturn", ("gunluk",)),
)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test for discordant counts b (A=1, B=0) and c (A=0, B=1)."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if 2 * k >= n:
        return 1.0
    comb_i = 1
    total = 1
    for i in range(1, k + 1):
        comb_i = comb_i * (n - i + 1) // i
        total += comb_i
    return min(1.0, float(Fraction(2 * total, 1 << n)))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving dictionary keys."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - idx) * float(p)))
        out[k] = running
    return out


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    """Full-precision Benjamini-Hochberg FDR q-values preserving dictionary keys."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    raw_q: list[tuple[str, float]] = []
    for rank, (k, p) in enumerate(ordered, 1):
        raw_q.append((k, min(1.0, float(p) * m / rank)))
    out: dict[str, float] = {}
    running = 1.0
    for k, q in reversed(raw_q):
        running = min(running, q)
        out[k] = running
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson 95% confidence interval in percentage [0, 100] rounded to 2 decimal places."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [
        round(max(0.0, 100.0 * (center - half)), 2),
        round(min(100.0, 100.0 * (center + half)), 2),
    ]


def cohens_kappa(x: list[int], y: list[int]) -> float | None:
    """Cohen's kappa for two binary 0/1 sequences of equal length."""
    if len(x) != len(y):
        raise ValueError(f"Sequence lengths differ: {len(x)} != {len(y)}")
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    px = sum(x) / n
    py = sum(y) / n
    pe = px * py + (1.0 - px) * (1.0 - py)
    return round((po - pe) / (1.0 - pe), 3) if pe < 1.0 else None


def paired_item_bootstrap(
    base_scores: Iterable[int | float],
    cand_scores: Iterable[int | float],
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap 95% CI (in percentage points) for mean(cand) - mean(base)."""
    a_arr = np.asarray(list(base_scores), dtype=np.float64)
    b_arr = np.asarray(list(cand_scores), dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Paired lengths differ: {a_arr.shape} != {b_arr.shape}")
    n = int(a_arr.size)
    if n == 0:
        return {
            "n": 0,
            "base_acc": None,
            "cand_acc": None,
            "diff_pp": None,
            "ci95_pp": [None, None],
            "p_boot": 1.0,
        }
    diffs_pp = 100.0 * (b_arr - a_arr)
    mean_a = float(100.0 * a_arr.mean())
    mean_b = float(100.0 * b_arr.mean())
    obs_diff = float(diffs_pp.mean())

    rng = np.random.default_rng(seed)
    uniq_vals = np.unique(diffs_pp)
    if np.all(np.isin(uniq_vals, (-100.0, 0.0, 100.0))):
        n_pos = int(np.sum(diffs_pp > 0.0))
        n_neg = int(np.sum(diffs_pp < 0.0))
        n_zero = n - n_pos - n_neg
        probs = np.array([n_pos / n, n_neg / n, n_zero / n], dtype=np.float64)
        counts = rng.multinomial(n, probs, size=n_boot)
        boot_diffs = np.sort(100.0 * (counts[:, 0] - counts[:, 1]) / n)
    else:
        idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)
        boot_diffs = np.sort(diffs_pp[idx].mean(axis=1))

    lo_idx = max(0, int((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    neg_share = float((boot_diffs <= 0.0).mean())
    pos_share = float((boot_diffs >= 0.0).mean())
    p_boot = min(1.0, 2.0 * min(neg_share, pos_share))
    return {
        "n": n,
        "base_acc": round(mean_a, 2),
        "cand_acc": round(mean_b, 2),
        "diff_pp": round(obs_diff, 2),
        "ci95_pp": [round(float(boot_diffs[lo_idx]), 2), round(float(boot_diffs[hi_idx]), 2)],
        "p_boot": round(p_boot, 6),
    }


def natural_cluster_draws(
    cluster_ids: list[str],
    scores_by_model: dict[str, list[int]],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[int, dict[str, np.ndarray], dict[str, list[float]]]:
    """Run shared-draw natural cluster bootstrap over an evaluation slice."""
    clusters: dict[str, list[int]] = defaultdict(list)
    for pos, cid in enumerate(cluster_ids):
        clusters[cid].append(pos)

    uniq_cids = sorted(clusters.keys())
    n_clusters = len(uniq_cids)
    cnt_c = np.array([len(clusters[c]) for c in uniq_cids], dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters), dtype=np.int32)
    den = cnt_c[draws_idx].sum(axis=1)

    draws_out: dict[str, np.ndarray] = {}
    ci_out: dict[str, list[float]] = {}
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    for model_name, vec in scores_by_model.items():
        sum_c = np.array([sum(vec[pos] for pos in clusters[c]) for c in uniq_cids], dtype=np.float64)
        arr = 100.0 * (sum_c[draws_idx].sum(axis=1) / den)
        draws_out[model_name] = arr
        s = np.sort(arr)
        ci_out[model_name] = [round(float(s[lo_idx]), 2), round(float(s[hi_idx]), 2)]

    return n_clusters, draws_out, ci_out


def pairwise_binary_matrix(
    scores_by_model: dict[str, list[int]],
    order: list[str],
    cluster_draws: dict[str, np.ndarray] | None = None,
    n_boot_item: int = 10000,
    n_boot_cluster: int = 5000,
    seed: int = 42,
) -> list[dict]:
    """Compute all ordered pairs (i < j) with McNemar, Holm, BH, item bootstrap, and optional cluster bootstrap."""
    arrs = {m: np.asarray(scores_by_model[m], dtype=np.int8) for m in order}
    raw_p: dict[str, float] = {}
    pairs: list[dict] = []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            ma, mb = order[i], order[j]
            aa, ab = arrs[ma], arrs[mb]
            a_only = int(np.sum((aa == 1) & (ab == 0)))
            b_only = int(np.sum((aa == 0) & (ab == 1)))
            p_mcn = mcnemar_exact(a_only, b_only)
            boot = paired_item_bootstrap(ab, aa, n_boot=n_boot_item, seed=seed)
            key = f"{ma} vs {mb}"
            raw_p[key] = p_mcn
            pairs.append(
                {
                    "key": key,
                    "a": ma,
                    "b": mb,
                    "acc_a": boot["cand_acc"],
                    "acc_b": boot["base_acc"],
                    "diff_pp": boot["diff_pp"],
                    "ci95_pp": boot["ci95_pp"],
                    "a_only": a_only,
                    "b_only": b_only,
                    "p_mcnemar": p_mcn,
                }
            )
    h_map = holm_bonferroni(raw_p)
    bh_map = benjamini_hochberg(raw_p)
    for row in pairs:
        row["p_holm"] = h_map[row["key"]]
        row["q_bh"] = bh_map[row["key"]]

    if cluster_draws is not None:
        cl_raw_p: dict[str, float] = {}
        lo_idx = max(0, int(0.025 * n_boot_cluster))
        hi_idx = min(n_boot_cluster - 1, int(0.975 * n_boot_cluster))
        for row in pairs:
            diffs = cluster_draws[row["a"]] - cluster_draws[row["b"]]
            s = np.sort(diffs)
            neg = float((diffs <= 0.0).mean())
            pos = float((diffs >= 0.0).mean())
            p_c = round(min(1.0, 2.0 * min(neg, pos)), 6)
            row["cluster_ci95_pp"] = [round(float(s[lo_idx]), 2), round(float(s[hi_idx]), 2)]
            row["p_cluster_boot"] = p_c
            cl_raw_p[row["key"]] = p_c
        cl_holm = holm_bonferroni(cl_raw_p)
        for row in pairs:
            row["p_cluster_holm"] = cl_holm[row["key"]]

    return pairs


def compute_dus_and_bootstrap(
    manifest_rows: list[dict],
    tolerant_by_model: dict[str, dict[str, int]],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Compute six-component DUS and 105-cluster stratified bootstrap CIs from manifest + records."""
    dus_rows = [r for r in manifest_rows if int(r["dus"]) == 1]
    clusters_by_suite: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in dus_rows:
        clusters_by_suite[r["suite"]][r["dus_cluster_id"]].append(r)

    ordered_clusters_per_suite = {
        s: sorted(cmap.keys()) for s, cmap in sorted(clusters_by_suite.items())
    }
    rng = np.random.default_rng(seed)
    boot_indices = {
        s: rng.integers(0, len(cids), size=(n_boot, len(cids)), dtype=np.int32)
        for s, cids in ordered_clusters_per_suite.items()
    }

    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    summary_by_model: dict[str, dict] = {}
    draws_by_model: dict[str, np.ndarray] = {}

    for model_name, tol_map in tolerant_by_model.items():
        comp_points: dict[str, float] = {}
        tot_obs = 0.0
        tot_boot = np.zeros(n_boot, dtype=np.float64)

        for comp_key, flag_col, suites in DUS_MICRO_COMPONENTS:
            num_obs = 0.0
            den_obs = 0.0
            num_boot = np.zeros(n_boot, dtype=np.float64)
            den_boot = np.zeros(n_boot, dtype=np.float64)
            for s in suites:
                cids = ordered_clusters_per_suite[s]
                ks = np.array(
                    [
                        sum(tol_map[it["item_id"]] for it in clusters_by_suite[s][cid] if int(it[flag_col]) == 1)
                        for cid in cids
                    ],
                    dtype=np.float64,
                )
                ns = np.array(
                    [
                        sum(1 for it in clusters_by_suite[s][cid] if int(it[flag_col]) == 1)
                        for cid in cids
                    ],
                    dtype=np.float64,
                )
                idx = boot_indices[s]
                num_boot += ks[idx].sum(axis=1)
                den_boot += ns[idx].sum(axis=1)
                num_obs += float(ks.sum())
                den_obs += float(ns.sum())
            acc_obs = 100.0 * num_obs / den_obs
            acc_boot = 100.0 * np.divide(num_boot, den_boot, out=np.zeros_like(num_boot), where=den_boot > 0)
            comp_points[comp_key] = round(acc_obs, 2)
            tot_obs += DUS_WEIGHTS[comp_key] * acc_obs
            tot_boot += DUS_WEIGHTS[comp_key] * acc_boot

        # Coverage component: macro mean over Daily (gunluk) tool clusters
        gun_cids = ordered_clusters_per_suite["gunluk"]
        kaps_arr = np.array(
            [
                sum(tol_map[it["item_id"]] for it in clusters_by_suite["gunluk"][cid] if int(it["dus_coverage"]) == 1)
                / max(1, sum(1 for it in clusters_by_suite["gunluk"][cid] if int(it["dus_coverage"]) == 1))
                for cid in gun_cids
            ],
            dtype=np.float64,
        )
        cov_obs = float(100.0 * kaps_arr.mean())
        cov_boot = 100.0 * kaps_arr[boot_indices["gunluk"]].mean(axis=1)
        comp_points["coverage"] = round(cov_obs, 2)
        tot_obs += DUS_WEIGHTS["coverage"] * cov_obs
        tot_boot += DUS_WEIGHTS["coverage"] * cov_boot

        s_tot = np.sort(tot_boot)
        summary_by_model[model_name] = {
            "dus": round(tot_obs, 2),
            "dus_ci95": [round(float(s_tot[lo_idx]), 2), round(float(s_tot[hi_idx]), 2)],
            "components": comp_points,
        }
        draws_by_model[model_name] = tot_boot

    return summary_by_model, draws_by_model


def pairwise_dus_matrix(
    order: list[str],
    dus_summary: dict[str, dict],
    dus_draws: dict[str, np.ndarray],
) -> list[dict]:
    """Compute pairwise DUS cluster-bootstrap differences, CIs, and Holm/BH adjusted p-values."""
    pairs: list[dict] = []
    raw_p: dict[str, float] = {}
    n_boot = int(next(iter(dus_draws.values())).size)
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            ma, mb = order[i], order[j]
            obs = dus_summary[ma]["dus"] - dus_summary[mb]["dus"]
            diffs = dus_draws[ma] - dus_draws[mb]
            s = np.sort(diffs)
            neg = float((diffs <= 0.0).mean())
            pos = float((diffs >= 0.0).mean())
            p = min(1.0, 2.0 * min(neg, pos))
            key = f"{ma} vs {mb}"
            raw_p[key] = p
            pairs.append(
                {
                    "key": key,
                    "a": ma,
                    "b": mb,
                    "dus_a": dus_summary[ma]["dus"],
                    "dus_b": dus_summary[mb]["dus"],
                    "diff_pp": round(obs, 2),
                    "ci95_pp": [round(float(s[lo_idx]), 2), round(float(s[hi_idx]), 2)],
                    "p_boot": round(p, 6),
                }
            )
    h_map = holm_bonferroni(raw_p)
    bh_map = benjamini_hochberg(raw_p)
    for row in pairs:
        row["p_holm"] = h_map[row["key"]]
        row["q_bh"] = bh_map[row["key"]]
    return pairs


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for a 2x2 contingency table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"Contingency counts must be non-negative: {(a, b, c, d)}")
    n = a + b + c + d
    if n == 0:
        return 1.0
    r1 = a + b
    c1 = a + c
    denom = math.comb(n, c1)
    p0 = Fraction(math.comb(r1, a) * math.comb(n - r1, c), denom)
    p_sum = Fraction(0)
    for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1):
        px = Fraction(math.comb(r1, x) * math.comb(n - r1, c1 - x), denom)
        if px <= p0:
            p_sum += px
    return min(1.0, float(p_sum))


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function (continued fraction, Lentz's method)."""
    if x <= 0.0 or x >= 1.0:
        return float(x >= 1.0)
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    c, d = 1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0))
    h = d
    for m in range(1, 500):
        num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d, c = 1.0 / (1.0 + num * d), 1.0 + num / c
        h *= d * c
        num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d, c = 1.0 / (1.0 + num * d), 1.0 + num / c
        h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return front * h


def spearman_p(x: list[float], y: list[float]) -> float:
    """Two-sided p-value of Spearman's rank correlation (average ranks, t approximation)."""

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=v.__getitem__)
        out = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return out

    rx, ry = ranks(x), ranks(y)
    n = len(rx)
    mean = (n + 1) / 2.0
    sxy = sum((a - mean) * (b - mean) for a, b in zip(rx, ry))
    rho = sxy / math.sqrt(sum((a - mean) ** 2 for a in rx) * sum((b - mean) ** 2 for b in ry))
    df = n - 2
    if abs(rho) >= 1.0 - 1e-12:
        return 0.0
    t2 = rho * rho * df / (1.0 - rho * rho)
    return _betainc(df / 2.0, 0.5, df / (df + t2))
