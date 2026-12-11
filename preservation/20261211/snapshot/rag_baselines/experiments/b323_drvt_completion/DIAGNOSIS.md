# Why SCOPE still trails matched VisDoM on Gemma

Retrospective diagnostics on the completed native-HF matched full2271 panel. These labels are for explanation only, not policy training, threshold fitting or selecting a deployable oracle. The original historical vLLM scores remain separate.

| Model | SCOPE strict correct | VisDoM1000 strict correct | Fusion correct, all J/T/R wrong | Observed correct candidate, wrong selection | Skipped R would be correct |
|---|---:|---:|---:|---:|---:|
| q3 | 1082 | 1015 | 120 | 196 | 110 |
| q35 | 1139 | 1039 | 183 | 135 | 116 |
| gemma4_e4b | 1064 | 1171 | 245 | 104 | 92 |

The last two columns overlap and must not be added. The first coverage column measures answers absent from the current candidate pool, not necessarily a wrong retrieval. Current online candidates are joint draft J, text proposal T and optionally planned refinement R. Neither the original DR-VT nor the full VisDoM fusion answer is selectable. Gemma repairs220 VisDoM failures but loses327 VisDoM successes, a net strict deficit107. A perfect J/T/R selector is an unachievable diagnostic bound and still cannot recover the245 fusion-only correct cases.

Immediate correction: add original DR-VT in the same native runtime, preserving its original SEARCH-query BM25, text GROUND512 and missing-only preserving SOLVE512. Reuse exact native visual inputs and stages. Original paper scores are not overwritten. This completes the matched baseline panel; it is not itself an improved SCOPE policy.

Improvement experiments must use separate training/source-held calibration data. The previously recorded hypotheses—source-view coverage, faithful fallback reuse, and optional strong fusion—remain hypotheses, with actual all-metric and runtime checks required before claiming success.
