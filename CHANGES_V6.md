# Release v2.2

This release accompanies a revision of the paper's text. The records of the 11 evaluated models and all analyses of v2.1 are unchanged.

## New data and code
- `data/analyses/tot_time_groups.csv`: the group of each of the 299 ToT-Time items (`unseen_core` 113, `riddle` 100, `two_step` 50, `near_template` 36).
- `data/analyses/tool_answers_1pct.csv`: for the 688 matched items and the three 1.7B-2.5B models, whether the fine-tuned tool answer is right when its final number is accepted within 1% of the key (the same allowance the CoT columns `ok1pct` have).
- `stats/recompute_v22.py`: checks the 127 values that are new in the text against the item-level records.

- `stats/figures.py`: now draws the figures of the paper themselves (before, it drew simplified SVG versions). All figures were redrawn at printed size; Figure 3 (thinking on and off) is new, and the figure of tool calls against chain-of-thought now shows unit conversions and other domain items separately.

## Changed or added statements
- **ToT-Time.** Unseen-Core holds 113 of the 299 items; the paper now says so and gives the results with the 150 riddle and two-step items added back (`n = 6,777`). The v3-to-v4 gain is then +6.15 pp instead of +7.30 pp, and `MiniCPM5-2B` leads `LFM3-1.7B` by 1.03 pp (item-level p = 0.057) instead of 0.21 pp. The order of the models does not change.
- **Domain calculations.** The lead of tool calls over 2,048-token CoT comes from the 52 direct unit conversions; on the other 175 items it is +0.57 to +7.43 pp (p >= 0.12), and on the 23 unit word problems tool calls are behind. The 1% comparison now allows both sides the same tolerance: +2.20 (p = 0.63), +3.96 (p = 0.41) and +9.69 pp (p = 0.017).
- **Answer parser.** If only `FINAL:` lines count, closed-thinking SFT lowers CoT in four of the five thinking models; `MiniCPM5-1B` gains.
- **Single-expression calls.** Larger untrained models reach 82.23-91.37% on WM-197 with the same call format, so the level of about 77% is not a limit of the format.
- **Distractor** (`MiniCPM5-2B`): 88.01%, not 88.64%.
- **All 688 matched items.** The untrained models' chain-of-thought is more accurate than fine-tuned tool calling for the three 1.7B-2.5B models.
- **Thinking check that keeps all items** (post hoc), in addition to the comparison on items that neither version truncates.
- **License.** Gemma-4-31B is under Apache 2.0, not the Gemma Terms of Use.
