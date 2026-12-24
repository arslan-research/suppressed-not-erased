# Suppressed, Not Erased? What Supervised Fine-Tuning Buys and Costs Small Tool-Calling Calculator Assistants

**Author:** Kadir Sinan Arslan  
**Preprint:** `arXiv:XXXX.XXXXX`  
**Release:** v2.2 (see [`CHANGES_V6.md`](CHANGES_V6.md))

This repository accompanies the paper *"Suppressed, Not Erased? What Supervised Fine-Tuning Buys and Costs Small Tool-Calling Calculator Assistants"*. It provides the item-level evaluation records, split and cluster manifest, model-level runtime summaries, and standalone statistical code needed to recompute the accuracies, confidence intervals, paired hypothesis tests, error breakdowns, judge audits, and Daily Use Score (DUS) results in the paper's tables. A few descriptive figures in the text (output lengths, literal counts, solver error codes) need the withheld verbatim outputs and are not recomputed here.

---

## What Is Released vs. What Is Withheld

### Released in This Repository
- **`data/manifest.csv`** — One row for each of the 10,155 evaluation items across all 18 suites, with opaque stable identifiers, split and slice membership flags, language tags, natural cluster identifiers (3,109 Unseen-Core clusters; 2,792 Decontam-Core clusters), DUS cluster identifiers (105 suite-by-function strata across 952 items), coarse writer-family labels, upstream public benchmark mappings where derivable, and UTF-8 prompt SHA-256 digests.
- **`data/records/<model>.csv`** — Item-level correctness (`tolerant`, `strict`), canonical action class (`tool_call`, `direct_answer`, `clarify`, `reject`, `invalid`), and 8-class error taxonomy labels across all 10,155 items for the 11 primary evaluated models plus `MiniCPM5-2B+Recovery` and `LFM3-1.7B+Recovery` (`13` files total).
- **`data/analyses/*.csv`** — Item-level binary (`0`/`1`) and categorical vectors for the paired Tool-vs.-CoT study (`688` items including `FunctionGemma-270M` zero-shot/CoT, the `2048`-token extended arms of the three 1.7B–2.5B models plus the full-688 T4 `LFM3-1.7B` CoT-2048 run, and the `60`-item Apple Silicon CoT slice), zero-shot Daily Use Score records of the three untrained base models (`952` items), template-seen `WM-197` closed-think vs. open-think CoT of the untrained and fine-tuned models and single-expression plan modes (`197` items across all five thinking-capable models including `MiniCPM5-1B` Q4/Q5), a `4,096`-token rerun of the `WM-197` CoT arms for `Qwen3.5-2B` and `Qwen3.5-0.8B`, unseen Word-Math `WM-461` closed-think vs. open-think CoT modes of the untrained and fine-tuned `MiniCPM5-2B` and `LFM3-1.7B` (`461` items), item labels for the post hoc perturbation and step-count analyses, `Natural-1000` SFT and grammar-constraint ablations (`1,000` items across both cells including `FunctionGemma-270M` zero-shot and `LFM3-1.7B-v3` GBNF-off), `Dev-678` quantization sensitivity (`678` items), all 14 staged inference interventions plus 1 exploratory arm (`s5_interventions.csv`) and the 101-item `LFM3-1.7B+Recovery` retry anatomy (`s5_lfm3_recovery_retries.csv`), and cross-family LLM-judge audit verdicts (`yargic_verdicts.csv`).
- **`data/summary/*.json`** — Model-level summaries that cannot be represented as per-item binary vectors: single-slot Apple Silicon Metal (`n=20` peak physical footprints for all 9 local models, `n=97` warm latencies, and `MiniCPM5-1B-Q5` export parity) and T4 latency/memory profiles (`b2_latency_memory.json`), peak footprints of the seven v4 exports under three memory settings (`b3_memory_settings.json`), DUS regression gate inputs and verdicts (`dus_gates.json`), and top-8 linear selector recall curves (`a6_selector_recall.json`).
- **`expected/paper_numbers.json`** — Reference values reported in the paper tables and text.
- **`stats/` & `tests/`** — Self-contained Python statistical library (`stdlib + numpy` only), full verification runner (`stats/recompute.py`), the script that draws the paper's figures (`stats/figures.py`, needs `matplotlib`), and `unittest` suite (`tests/test_recompute.py`).

### Withheld Proprietary Components and Confidentiality Access
Because the fine-tuned checkpoints power a deployed commercial calculator application, five production assets remain proprietary and are not included here:
1. Trained LoRA adapters and quantized checkpoint weights.
2. Linear tool-selector weights.
3. The deterministic solver/engine implementation.
4. The closed synthetic v4 training and validation corpus (`21,951` training + `200` validation rows).
5. The production contract (system prompt, GBNF grammars, and the 145-function catalogue/schema).

In-house synthetic test prompts (`24.84%` of Unseen-Core) and verbatim model outputs are also withheld because raw call payloads expose both the production schema and the underlying prompts. Public-benchmark items carry their upstream dataset name and index in `data/manifest.csv` so their prompts can be retrieved directly from the original benchmark releases.

**Confidential access for peer review:** Reviewers may request the verbatim evaluation outputs under confidentiality by contacting `kadirsinanarslan.research@gmail.com`.

---

## Quick Start

Python 3.10+ and `numpy` are enough for every check; drawing the figures also needs `matplotlib` (`pip install matplotlib`):

```bash
pip install -r requirements.txt
```

Recompute all 2,811 checked paper numbers (Tables 1–4 and the appendix tables, including the thinking-mode controls and Panel B of the post hoc table; 3,109-cluster Unseen-Core bootstraps, 105-cluster DUS bootstraps, pairwise exact McNemar matrices, Fisher exact tests, and Holm/BH multiplicity adjustments):

```bash
python stats/recompute.py
```

Recompute the 127 values that are new in v2.2 (temporal items, tolerance and unit splits, truncation and answer-parser checks, all-items thinking check):

```bash
python stats/recompute_v22.py
```

Run the automated unit test suite:

```bash
python -m unittest discover -v tests
```

Optionally redraw the paper's figures from the released records (Figures 2–9 are data figures, Figure 1 is a schematic). The PDFs come out at printed size:

```bash
python stats/figures.py --out-dir figures
```

---

## Scoring Version

All `tolerant` / `strict` values, analyses and expected numbers in this release come from the final scorer used in the paper (it repairs the 740 Units gold calls with identical source and target units and implements the metric definitions of the Protocol section). Relative to the first public snapshot of this repository (7 December), 7,341 of the 121,860 item-level records change (107 `tolerant` and 7,259 `strict` flags, mostly Units items), so the records, the zero-shot Natural-1000 baselines, the Table 4 intervention pools, the DUS gate baseline (`85.44`) and the judge-audit verdicts are updated; the two `2048`-token CoT arms (`MiniCPM5-2B`, `Qwen3.5-2B`) and the zero-shot DUS records are new. Every pool of Table 4 Panel B is scored on the final gold set, the Out-of-sample 3,492 pool included.

---

## Suite Code Mapping (18 Evaluation Suites)

| `suite` Code | Paper Name | Total Items | Unseen-Core Items | Primary Source / Role |
|---|---|---:|---:|---|
| `karar` | Decision | 817 | 213 | Action routing (`tool_call` / `clarify` / `reject`) |
| `g12` | Distractor | 317 | 8 | Distractor robustness (predominantly template-seen) |
| `g04` | FollowUp | 620 | 5 | Multi-turn follow-up (predominantly template-seen) |
| `birim` | Units | 1,000 | 534 | Direct conversions (`units_conv`) & unit word problems (`units_wp`) |
| `soru` | WordArith | 1,408 | 1,306 | Public word arithmetic (`SVAMP`, `MSVAMP`, `GSM8K`) |
| `taze` | Fresh | 594 | 167 | Fresh domain & temporal calculations |
| `gsm1k` | GSM1k | 500 | 471 | Public math reasoning (`GSM1k`) |
| `gsmplus` | GSM-Plus | 1,080 | 1,051 | Public math perturbations (`GSM-Plus`) |
| `msym` | MultiWM | 746 | 723 | Multilingual symbolic word math (`GSM-Symbolic`) |
| `umwp` | UMWP | 600 | 582 | Answerable vs. unanswerable math (`UMWP`) |
| `qbench` | QuestBench | 200 | 198 | Missing-variable clarification (`QuestBench`) |
| `tot` | ToT-Time | 299 | 113 | Temporal and duration arithmetic (`Test-of-Time`) |
| `bosluk` | HeldOut | 186 | 0 | Held-out story templates (`Seen+HeldOut`) |
| `karsit` | Contrast | 1,011 | 761 | Minimal-pair contrast triplets across 6 languages |
| `f4b` | Ambiguous | 116 | 78 | Underspecified & boundary queries |
| `f4c` | Short | 110 | 81 | Terse mobile-style queries |
| `f4d` | TR-OOD | 54 | 0 | Zero-shot Turkish out-of-distribution check (`36` test, `18` dev) |
| `gunluk` | Daily | 497 | 336 | Everyday single-turn & multi-turn utility queries |

---

## Column Dictionary

### 1. `data/manifest.csv` (`10,155` rows)
- `item_id`: Opaque stable item identifier (`<suite>-<0001..NNNN>`).
- `suite`: Evaluation suite code (see table above).
- `unseen_core`: `1` if in the primary 6-language Unseen-Core pool (`n = 6,627`), else `0`.
- `unseen_all`: `1` if in `Unseen-Core` union `TR-OOD` (`n = 6,663`), else `0`.
- `template_disjoint`: `1` if in the strict template-disjoint pool (`n = 6,031`), else `0`.
- `decontam_core`: `1` if in the 12-suite decontaminated plain core (`n = 5,371`), else `0`.
- `public_nonllm`: `1` if in the public/programmatic non-LLM slice of Unseen-Core (`n = 4,981`), else `0`.
- `seen_heldout`: `1` if in `Seen+HeldOut` (`n = 2,996`), else `0`.
- `custom_dev`: `1` if in the custom development split (`n = 496`), else `0`.
- `tr_ood`: `1` if in the zero-shot Turkish OOD test split (`n = 36`), else `0`.
- `para9`: `1` if in the balanced 9-suite 6-language `Parallel-9` slice (`n = 4,199`), else `0`.
- `en_only`: `1` if in the `English-Only` Unseen-Core complement (`n = 2,428`), else `0`.
- `dus`: `1` if among the `952` unique Daily Use Score items, else `0`.
- `dus_decision`, `dus_fresh`, `dus_units_conv`, `dus_short`, `dus_multiturn`, `dus_coverage`: Binary (`0`/`1`) membership indicators for the six weighted DUS components (weights `0.25, 0.15, 0.10, 0.20, 0.15, 0.15`).
- `units_conv`, `units_wp`: Binary (`0`/`1`) indicators partitioning `birim` into direct conversions vs. multi-step unit word problems.
- `cot_688`, `mac_cot_60`, `natural_1000`, `wm_197`, `heldout_routing`: Binary (`0`/`1`) membership indicators for the matched 688-item CoT split, 60-item Apple Silicon CoT slice, Natural-1000 ablation slice, template-seen WM-197 slice, and 4,775-item held-out routing pool.
- `selector_k8_miss`: `1` on the 28 Unseen-Core `tool_call` items where the top-8 linear selector omitted the target function, else `0`.
- `language`: ISO language code (`en`, `ar`, `de`, `fr`, `es`, `it`, `tr`).
- `cluster_id`: Opaque natural cluster identifier (`NC-0001..NC-NNNN`, merging parallel translations and perturbation twins; `3,109` clusters on Unseen-Core, `2,792` on Decontam-Core).
- `dus_cluster_id`: Opaque DUS stratum-cluster identifier (`DUS-<suite>-<01..42>`, `105` clusters across `952` DUS items; empty when `dus = 0`).
- `writer_family`: Coarse provenance class (`public`, `programmatic`, `frontier_llm`, `in_house`).
- `public_source`, `public_index`: Upstream public dataset name and item index when derived from an external public corpus; empty otherwise.
- `prompt_sha256`: Lowercase hexadecimal SHA-256 digest of the UTF-8 user prompt string.

### 2. `data/records/<model>.csv` (`13` files, `10,155` rows each)
Files cover `DeepSeek-V4.1-Flash`, `Gemma-4-31B`, `Qwen3.5-9B`, `MiniCPM5-2B`, `MiniCPM5-2B+Recovery`, `LFM3-1.7B`, `LFM3-1.7B+Recovery`, `Qwen3.5-2B`, `LFM3-1.7B-v3`, `Qwen3.5-0.8B`, `MiniCPM5-1B-Q5`, `MiniCPM5-1B-Q4`, and `FunctionGemma-270M`.
- `item_id`: Matches `data/manifest.csv`.
- `tolerant`: `1` if correct under the paper's primary (Tolerant) metric, else `0`: execution equivalence on `tool_call` items (the 260 bare-number Units items ignore units) and multilingual keyword matching of parameter names/messages on annotated `clarify` items.
- `strict`: `1` if correct under the secondary (Strict) metric, else `0`: execution equivalence with unit strings matched when present; annotated `clarify` items are checked on parameter names only.
- `action`: Canonical predicted action (`tool_call`, `direct_answer`, `clarify`, `reject`, `invalid`).
- `error_code`: Mutually exclusive 8-class taxonomy label when `tolerant = 0` (`wrong_tool`, `right_tool_wrong_args`, `clarify_instead_of_call`, `call_instead_of_clarify`, `wrong_clarify_param`, `reject_errors`, `invalid_json`, `engine_error`); empty string when `tolerant = 1`.

### 3. `data/analyses/*.csv`
- **`a3_tool_vs_cot_688.csv` (`688` rows):** `item_id`, `regime` (`domain` `n=227` or `word_math` `n=461`), zero-shot tool-calling indicators (`zs_<model>_tol`, `zs_<model>_strict`, including `FunctionGemma-270M`), free-text CoT correctness at `1e-6` (`cot_<model>_ok`), `1%` relative tolerance (`cot_<model>_ok1pct`), and token-limit truncation (`cot_<model>_trunc`; including `FunctionGemma-270M`, the `2048`-token Mac-extended arms `LFM3-1.7B-2048`, `MiniCPM5-2B-2048`, `Qwen3.5-2B-2048`, and the full-688 T4 `LFM3-1.7B-2048-t4` arm), plus 60-item Apple Silicon CoT indicators (`mac60_*`).
- **`a3_wm197_cot_modes.csv` (`197` rows):** `item_id` and `0`/`1` indicators (`_ok`, `_nofb` no-fallback parser, `_trunc` truncated, `_base_above_med`, `_sft_think_unclosed`) on template-seen `WM-197` for base CoT, closed-think SFT CoT, exploratory open-think SFT CoT, SFT tool calling, and standalone/hybrid constrained plan + solver execution across `MiniCPM5-2B`, `LFM3-1.7B`, `Qwen3.5-2B`, `Qwen3.5-0.8B`, `MiniCPM5-1B-Q4`, and `MiniCPM5-1B-Q5` (closed/think/tool).
- **`a3_wm461_cot_modes.csv` (`461` rows):** `item_id` and `0`/`1` indicators (`_ok`, `_nofb`, `_trunc`, `_base_above_med`, `_sft_think_unclosed`, `_sft_tool_ok`) on the unseen Word-Math 461 slice (`regime = word_math` of the 688 split) for `MiniCPM5-2B` and `LFM3-1.7B`.
- **Untrained thinking arms (both files above):** `<model>_base_think_ok`, `_nofb`, `_trunc`, `_unclosed` give the untrained model with thinking enabled. In `a3_wm197_cot_modes.csv`, `MiniCPM5-1B-Q5_base_cot_*` is the untrained model at the same `Q5KM-mixed` precision, which replaces the Q4 baseline used for Q5 in earlier releases.
- **`a3_wm197_qwen_4096.csv` (`197` rows):** the same indicators for the four CoT arms (`base_cot`, `sft_closed`, `sft_think`, `base_think`) of `Qwen3.5-2B` and `Qwen3.5-0.8B` with a `4,096`-token limit.
- **`posthoc_labels.csv`:** item labels (GSM-Plus seed group and perturbation type, human equation steps) for Panel B of the post hoc diagnostics table.
- **`tool_answers_1pct.csv` (`688` rows):** `item_id` and `tool_<model>_ok1pct` for the three 1.7B–2.5B models: whether the fine-tuned tool answer is right within 1% of the key.
- **`tot_time_groups.csv` (`299` rows):** `item_id` and `group` of every ToT-Time item (`unseen_core`, `riddle`, `two_step`, `near_template`); the last three are outside Unseen-Core.
- **`a4_natural1000.csv` (`1,000` rows):** `item_id`, `gold_action`, Cell 1 grammar-constrained (`c1_<model>_strict`, `c1_<model>_tol`, `c1_<model>_fc`), zero-shot base (`zs_<model>_*`, including `FunctionGemma-270M` with `_json_ok` and `_schema_ok`), and Cell 2 unconstrained (`c2_<model>_strict`, `c2_<model>_tol`, `c2_<model>_fc`, `c2_<model>_json_ok`, `c2_<model>_schema_ok`, including `LFM3-1.7B-v3`) binary indicators.
- **`a5_quantization_dev678.csv` (`678` rows):** `item_id` (`478` `custom_dev` IDs + `200` opaque `valid-0001..0200` IDs), `in_f4_dev_478`, `is_tool_call`, and `F16` / `Q4KM-mixed` / `Q5KM-mixed` correctness and false-clarify indicators.
- **`dus_zero_shot.csv` (`952` rows):** `item_id` of every unique Daily Use Score item and the `0`/`1` Tolerant correctness (`zs_<model>_tol`) of the untrained `MiniCPM5-2B`, `LFM3-1.7B` and `Qwen3.5-2B` base models (Q4_K_M, same system prompt and grammar as the SFT models), used for the zero-shot DUS rows and the SFT gain in the appendix.
- **`s5_interventions.csv` (`43,200` rows):** Tidy paired binary records (`intervention_id,item_id,base_ok,cand_ok`) across all 14 staged inference interventions (including `paren_repair_retry_lfm3`, `n=10,155`) and 1 exploratory arm reported in Table 4 Panel B and Figure 8.
- **`s5_lfm3_recovery_retries.csv` (`101` rows):** Opaque retry-item indicators (`item_id,gold_action,base_ok,cand_ok,verbatim_repeat,false_clarify_flip`) for the 101 retried queries of `LFM3-1.7B+Recovery`.
- **`yargic_verdicts.csv` (`763` rows):** Cross-family LLM-judge binary verdicts (`slice,model,item_id,judge,verdict`) across `general_300` (`300` `luna` + `241` `haiku`) and `clarify_150` (`150` `luna` + `72` `haiku`).

### 4. `data/summary/*.json`
- **`b2_latency_memory.json`:** Single-slot Apple Silicon Metal latency (`warm_n97` and `all_n100`), quantized checkpoint sizes, `ps` RSS and `n=20` peak physical footprints (`time -l`, zero swaps) for all 9 local models, `MiniCPM5-1B-Q5` export parity summary, `LFM3-1.7B+Recovery` retry latency, pooled 688-item T4 latencies/speedups (including full-688 `LFM3-1.7B_vs_CoT-2048`), `FunctionGemma-270M` Mac CoT-688 latency, and `WM-197` / `WM-461` / `CoT-60` latency summaries.
- **`b3_memory_settings.json`:** peak physical footprint (`time -l`, `n=20`, one run per cell) of the seven v4 exports with default flags, with memory-mapped weights and no prompt cache, and with the weights loaded into memory and no prompt cache. The macOS footprint in `b2_latency_memory.json` uses default flags: it leaves out memory-mapped weights and includes the prompt cache.
- **`dus_gates.json`:** DUS regression gate (`G1`–`G10`) numeric inputs and pass/fail verdicts against the previous-generation `LFM3-1.7B-v3` baseline (DUS `85.44`, including `LFM3-1.7B+Recovery`) and paired intervention baselines (including `paren_repair_retry_lfm3_vs_lfm3`).
- **`a6_selector_recall.json`:** Linear selector `recall@K` (`K = 4, 6, 8, 10, 12`) over the `5,623` Unseen-Core `tool_call` items and per-model net selector error ceilings.

---

## License

- **Code (`stats/`, `tests/`):** Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Data (`data/`, `expected/`):** Released under the **Creative Commons Attribution 4.0 International License ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))**.
