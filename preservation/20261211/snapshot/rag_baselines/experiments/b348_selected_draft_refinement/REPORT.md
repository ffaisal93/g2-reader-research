# Refine the higher-ranked draft: controlled diagnostic

Phase: **complete**

128 outcome-blind questions per model, balanced across subsets, where the textual draft ranked higher and the frozen checker triggered refinement. Both previous pilot panels are excluded. This conditional panel does not estimate full-benchmark accuracy.

Current: saved visual-anchored result. Neutral visual: visual-anchored revision with modality-neutral editor wording. Neutral text: textual-anchored revision with identical neutral wording. All use the same visual evidence note and frozen checker; no new retrieval or checker fitting.

| Model | Method | Graded / 128 | Strict | Factual | Complete | Avg3 |
|---|---|---:|---:|---:|---:|---:|
| q3 | current | 128 | 47.66 | 50.78 | 71.88 | 56.77 |
| q3 | initial_text | 128 | 46.09 | 49.22 | 73.44 | 56.25 |
| q3 | neutral_visual | 128 | 46.88 | 49.22 | 72.66 | 56.25 |
| q3 | neutral_text | 128 | 48.44 | 51.56 | 76.56 | 58.85 |
| q3 | neutral_visual_revision | 128 | 39.84 | 44.53 | 67.19 | 50.52 |
| q3 | neutral_text_revision | 128 | 46.88 | 50.78 | 71.09 | 56.25 |
| q35 | current | 128 | 34.38 | 39.84 | 68.75 | 47.66 |
| q35 | initial_text | 128 | 26.56 | 32.03 | 68.75 | 42.45 |
| q35 | neutral_visual | 128 | 34.38 | 40.62 | 67.19 | 47.40 |
| q35 | neutral_text | 128 | 28.12 | 32.03 | 71.88 | 44.01 |
| q35 | neutral_visual_revision | 128 | 32.81 | 40.62 | 64.06 | 45.83 |
| q35 | neutral_text_revision | 128 | 28.91 | 31.25 | 72.66 | 44.27 |

The JSON contains paired gains, losses and exploratory bootstrap intervals. These intervals treat questions within subsets as sampling units and do not adjust for shared documents or multiple comparisons. No main-table scores or policies are changed. Recorded stages are reused, so this is not a fresh latency measurement.
