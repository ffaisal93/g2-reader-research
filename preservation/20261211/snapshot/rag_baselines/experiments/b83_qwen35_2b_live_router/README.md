# B83 Qwen3.5-2B live guarded router

Qwen3.5-2B port of B83. The direct path starts from the selected optimized Q35-B47 raw checkpoint. Search, locate, ask, ground, and solve are independent Q35-2B LoRA specialists trained on the unchanged B82 task datasets. The B83 routing and output guards remain unchanged.

## Final status

- Selected specialist bank: `lr5e5`, selected on `dev150` without using `heldout1364`.
- Full evaluation: 1,514 predictions and 1,514 Qwen3.5-27B judgments.
- Result: 14.46% EM, 33.54% word F1, 48.48% strict, 55.35% factual, and 75.56% complete.
- The full report is in `FULL_EVAL_REPORT.md`; the deployable configuration is in `DEPLOYMENT.json`.
