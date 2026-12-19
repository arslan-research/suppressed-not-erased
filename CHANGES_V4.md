# Changes Relative to Commit `0d3c4e8`

This release extends the public verification package with the eight additional measurements added in the updated paper, while preserving all `2,092` existing checks identically:

## New and Extended Data
- **`data/records/LFM3-1.7B+Recovery.csv`**: Full `10,155`-row item-level record file (`tolerant`, `strict`, `action`, `error_code`) for parenthesis repair plus one failure-gated retry on `LFM3-1.7B` (raising the record file count from `12` to `13`).
- **`data/analyses/a4_natural1000.csv`**: Added `zs_FunctionGemma-270M_{strict,tol,fc,json_ok,schema_ok}` (zero-shot baseline) and `c2_LFM3-1.7B-v3_{strict,tol,fc,json_ok,schema_ok}` (unconstrained grammar-off ablation).
- **`data/analyses/a3_tool_vs_cot_688.csv`**: Added `zs_FunctionGemma-270M_{tol,strict}`, `cot_FunctionGemma-270M_{ok,ok1pct,trunc}`, and full-688 T4 `cot_LFM3-1.7B-2048-t4_{ok,ok1pct,trunc}`.
- **`data/analyses/a3_wm197_cot_modes.csv`**: Extended `WM-197` closed-thinking vs. open-thinking CoT and tool arms to `Qwen3.5-2B`, `Qwen3.5-0.8B`, `MiniCPM5-1B-Q4`, and `MiniCPM5-1B-Q5` (including base-median and unclosed-`<think>` flags).
- **`data/analyses/a3_wm461_cot_modes.csv`**: Added unseen Word-Math (`n = 461`) base, closed-thinking, open-thinking, and tool arms for `MiniCPM5-2B` and `LFM3-1.7B`.
- **`data/analyses/s5_interventions.csv` & `s5_lfm3_recovery_retries.csv`**: Appended `paren_repair_retry_lfm3` (`n = 10,155`, `+13/-0`) and added the `101`-row opaque retry-anatomy table (`clarify` vs. `tool_call`, verbatim repeats, false-clarify flips).
- **`data/summary/b2_latency_memory.json` & `dus_gates.json`**: Completed `n = 20` peak physical memory footprints (`0` swaps) for all `9` local models, `MiniCPM5-1B-Q5` cross-OS export parity summary, full-688 T4 `CoT-2048` latency/speedup for `LFM3-1.7B`, `WM-197`/`WM-461`/`FunctionGemma-270M` CoT latency profiles, and `LFM3-1.7B+Recovery` DUS gates (`10/10` vs. `LFM3-1.7B`).

## Verification & Tests
- **`stats/stats_lib.py` & `stats/recompute.py`**: Added pure-stdlib exact two-sided Fisher test (`fisher_exact_2x2`) and `297` new expected-value checks in `expected/paper_numbers.json`, bringing total verified checks from `2,092` to `2,389` (`0` mismatches).
- **`tests/test_recompute.py`**: Added schema checks for all new files/columns, `LFM3-1.7B+Recovery` and `WM-461` checks, Fisher exact tests, and a negative test verifying that a deliberately altered expected value fails `recompute_all`.
