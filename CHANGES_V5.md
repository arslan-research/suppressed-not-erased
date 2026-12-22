# Release v2.1 (22 December 2026)

This release accompanies the revised paper. The records of the 11 evaluated models are unchanged.

## New data
- **Untrained models with thinking enabled** on WM-197 (all five thinking-capable models) and WM-461 (`MiniCPM5-2B`, `LFM3-1.7B`).
- **A matched baseline for `MiniCPM5-1B-Q5`**: the untrained model at `Q5KM-mixed` precision (59.39% on WM-197). Earlier releases compared Q5 with the untrained Q4 file (54.31%), so its differences change from -15.7 / +3.0 pp to -20.8 / -2.0 pp (thinking closed / enabled).
- **A 4,096-token rerun** of the WM-197 CoT arms of `Qwen3.5-2B` and `Qwen3.5-0.8B`.
- **Memory under three settings** (`data/summary/b3_memory_settings.json`).
- **Item labels** for the perturbation and step-count analyses (`data/analyses/posthoc_labels.csv`).

## Changed conclusions
- With thinking enabled, the fine-tuned `LFM3-1.7B` matches its untrained version on the items that neither version truncates. `MiniCPM5-2B` stays 4.65 to 5.00 pp behind and `MiniCPM5-1B` 12.64 to 25.00 pp, so not all of their loss is suppression.
- The peak footprints of the first release leave out memory-mapped weights. With the weights loaded they are 0.59 to 1.99 GB for the v4 models.

## Code
- `stats/recompute.py` checks 2,811 values (2,389 before). `stats/stats_lib.py` gains a Spearman test.
