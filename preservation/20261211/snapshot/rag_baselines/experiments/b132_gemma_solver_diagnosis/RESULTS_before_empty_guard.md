# Gemma: VisDoM versus preserving B116 diagnosis

Diagnostic panel: the same 200 questions for both models, 40 per dataset, selected by a fixed question-ID hash without using model outcomes. Existing drafts, visual/text notes and VisDoM reader responses are reused. No prompts are selected from full-test score sweeps. This is benchmark-informed exploratory diagnosis, not an untouched final test. All changed B116 solvers retain a 512-token cap. VisDoM branch-removal ablations retain the original 1,000-token fusion cap and 512-token cached readers. Thinking off. Frozen Qwen3.5-27B evaluation judge.

## gemma3_4b

| Configuration | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| Base direct (cached) | 21.0% (42) | 33.0% (66) | 39.5% (79) | 31.17% |
| B116 visual-only (cached) | 22.0% (44) | 37.0% (74) | 41.0% (82) | 33.33% |
| B116 + text (cached) | 21.5% (43) | 34.5% (69) | 41.5% (83) | 32.50% |
| VisDoM both branches (cached) | 25.0% (50) | 35.0% (70) | 49.5% (99) | 36.50% |
| B116: allow explicit textual corrections | 22.5% (45) | 36.5% (73) | 41.0% (82) | 33.33% |
| B108-style visual-priority solver, same notes | 24.0% (48) | 40.5% (81) | 41.5% (83) | 35.33% |
| VisDoM fusion, visual reader only | 21.5% (43) | 31.5% (63) | 47.0% (94) | 33.33% |
| VisDoM fusion, text reader only | 16.5% (33) | 26.5% (53) | 27.5% (55) | 23.50% |
| VisDoM visual reader Answer section | 21.0% (42) | 32.0% (64) | 37.5% (75) | 30.17% |
| VisDoM text reader Answer section | 21.5% (43) | 24.5% (49) | 23.5% (47) | 23.17% |

Paired strict repairs/harms: {"policy_only": {"baseline": "b116_text", "paired": {"repairs": 3, "harms": 1}}, "visual_priority": {"baseline": "b116_text", "paired": {"repairs": 7, "harms": 2}}, "fusion_visual_only": {"baseline": "visdom", "paired": {"repairs": 4, "harms": 11}}, "fusion_text_only": {"baseline": "visdom", "paired": {"repairs": 12, "harms": 29}}, "reader_visual_answer": {"baseline": "visdom", "paired": {"repairs": 14, "harms": 22}}, "reader_text_answer": {"baseline": "visdom", "paired": {"repairs": 23, "harms": 30}}}

## gemma4_e4b

| Configuration | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| Base direct (cached) | 29.0% (58) | 52.0% (104) | 47.0% (94) | 42.67% |
| B116 visual-only (cached) | 31.0% (62) | 55.5% (111) | 50.0% (100) | 45.50% |
| B116 + text (cached) | 38.0% (76) | 60.5% (121) | 56.5% (113) | 51.67% |
| VisDoM both branches (cached) | 46.5% (93) | 65.0% (130) | 60.0% (120) | 57.17% |
| B116: allow explicit textual corrections | 39.5% (79) | 66.0% (132) | 56.5% (113) | 54.00% |
| B108-style visual-priority solver, same notes | 37.0% (74) | 58.5% (117) | 54.0% (108) | 49.83% |
| VisDoM fusion, visual reader only | 35.0% (70) | 55.5% (111) | 46.5% (93) | 45.67% |
| VisDoM fusion, text reader only | 34.5% (69) | 62.0% (124) | 41.0% (82) | 45.83% |
| VisDoM visual reader Answer section | 37.5% (75) | 51.5% (103) | 46.0% (92) | 45.00% |
| VisDoM text reader Answer section | 28.5% (57) | 45.0% (90) | 30.5% (61) | 34.67% |

Paired strict repairs/harms: {"policy_only": {"baseline": "b116_text", "paired": {"repairs": 7, "harms": 4}}, "visual_priority": {"baseline": "b116_text", "paired": {"repairs": 11, "harms": 13}}, "fusion_visual_only": {"baseline": "visdom", "paired": {"repairs": 2, "harms": 25}}, "fusion_text_only": {"baseline": "visdom", "paired": {"repairs": 5, "harms": 29}}, "reader_visual_answer": {"baseline": "visdom", "paired": {"repairs": 15, "harms": 33}}, "reader_text_answer": {"baseline": "visdom", "paired": {"repairs": 14, "harms": 50}}}

