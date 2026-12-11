# Clean-development signed-gain controller

Development only: 234 FIT and 134 source-held CAL questions per checkpoint. These are not benchmark scores. The frozen recipe did not pass all three models; existing references remain in place.

| Model | SCOPE Avg3 | Strongest fixed Avg3 | Promoted controller Avg3 | Decision |
|---|---:|---:|---:|---|
| q3 | 46.77% | 47.51% | — | No promotion |
| q35 | 45.77% | 48.51% | 51.49% | Promising; fresh quality and actual serving cost still required |
| gemma4_e4b | 43.03% | 49.25% | — | No promotion |

Qwen3: penalty0.10 matches best fixed strict but loses one completeness count versus SCOPE; penalty0.05 preserves SCOPE but misses best fixed strict by one. Gemma: penalty0.01 improves Avg3 over fusion, but strict is49/134 against fusion50/134. These failures are retained, rather than relaxing floors after seeing outcomes.

The Qwen3.5 selected controller reaches55/134 strict,64/134 factual,88/134 complete; its generation-only FIT cost proxy is below fusion. That proxy excludes verification overhead and is not a measured latency or cost win.

All actual generation, source features and6598 distinct primary judgments are complete. The unused held tail allocation was cancelled only after46 requests were completed on the other owned teacher and exact prompt hashes validated.
