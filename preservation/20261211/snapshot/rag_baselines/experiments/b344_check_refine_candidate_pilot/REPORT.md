# Check-and-Refine candidate design: fast diagnostic

Phase: **complete**

64 outcome-blind questions per model, balanced across five subsets. Frozen current source checker, full V+T evidence and unchanged current threshold for every variant. This isolates candidate/refinement design under that checker. It does not evaluate retrained checkers or a checker restricted to images.

Existing identical stage outputs are reused. Counts and stage time sums are diagnostic cost proxies, not measured fresh online latency. All 64 questions stay in the denominator; different-output cases are highlighted separately.

| Model | Variant | Answers | Strict | Factual | Complete | Avg3 | Avg3 delta vs current | Wins / losses / ties |
|---|---|---:|---:|---:|---:|---:|---:|---|
| q3 | current_jt | 64 | 54.69 | 64.06 | 76.56 | 65.10 | +0.00 | 0 / 0 / 64 |
| q3 | joint_only | 64 | 53.12 | 62.50 | 75.00 | 63.54 | -1.56 | 3 / 5 / 56 |
| q3 | visual_only | 64 | 59.38 | 59.38 | 78.12 | 65.62 | +0.52 | 10 / 10 / 44 |
| q3 | visual_text_refinement | 64 | 60.94 | 62.50 | 81.25 | 68.23 | +3.12 | 11 / 9 / 44 |
| q3 | visual_text_pair | 64 | 56.25 | 60.94 | 79.69 | 65.62 | +0.52 | 4 / 5 / 55 |
| q3 | three_drafts | 64 | 59.38 | 65.62 | 78.12 | 67.71 | +2.60 | 3 / 1 / 60 |
| q3 | draft_joint | 64 | 48.44 | 57.81 | 68.75 | 58.33 | -6.77 | 3 / 10 / 51 |
| q3 | draft_visual | 64 | 51.56 | 60.94 | 64.06 | 58.85 | -6.25 | 11 / 19 / 34 |
| q3 | draft_text | 64 | 40.62 | 48.44 | 70.31 | 53.12 | -11.98 | 2 / 13 / 49 |
| q35 | current_jt | 64 | 48.44 | 56.25 | 70.31 | 58.33 | +0.00 | 0 / 0 / 64 |
| q35 | joint_only | 64 | 46.88 | 54.69 | 67.19 | 56.25 | -2.08 | 3 / 5 / 56 |
| q35 | visual_only | 64 | 53.12 | 59.38 | 76.56 | 63.02 | +4.69 | 15 / 14 / 35 |
| q35 | visual_text_refinement | 64 | 53.12 | 57.81 | 78.12 | 63.02 | +4.69 | 14 / 12 / 38 |
| q35 | visual_text_pair | 64 | 56.25 | 62.50 | 71.88 | 63.54 | +5.21 | 11 / 7 / 46 |
| q35 | three_drafts | 64 | 56.25 | 65.62 | 73.44 | 65.10 | +6.77 | 7 / 0 / 57 |
| q35 | draft_joint | 64 | 42.19 | 50.00 | 65.62 | 52.60 | -5.73 | 3 / 7 / 54 |
| q35 | draft_visual | 64 | 50.00 | 60.94 | 71.88 | 60.94 | +2.60 | 15 / 14 / 35 |
| q35 | draft_text | 64 | 35.94 | 43.75 | 62.50 | 47.40 | -10.94 | 3 / 14 / 47 |
| q35 | always_refine_visual | 64 | 46.88 | 54.69 | 73.44 | 58.33 | +0.00 | 13 / 16 / 35 |

Full paired outcomes: `RESULTS.json`. Differentiating cases: `DIFFERENTIATING_CASES.json`. All candidate scores and source-stage provenance remain in `full/` and `banks/`.

J = joint image-and-text draft; V = visual draft; T = textual draft. `current_jt` starts with J+T; `joint_only` starts with J; `visual_only` starts with V and uses visual refinement; `visual_text_refinement` starts with V and uses visual plus textual refinement; `visual_text_pair` starts with V+T; `three_drafts` starts with J+V+T. The last two use visual refinement, anchored on V and J respectively.

The JSON also includes 10,000 paired bootstrap resamples within each subset. These exploratory intervals retain the balanced-panel weights and are not adjusted for testing multiple designs.

Positive differences are signals for a separately trained-checker follow-up, not proof of benchmark superiority. A frozen checker trained on joint/text proposals may favor its original candidate distribution. No threshold or configuration is fitted on these 64 outcomes.
