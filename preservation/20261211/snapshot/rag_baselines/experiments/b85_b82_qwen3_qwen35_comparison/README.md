# B82 Qwen3 versus Qwen3.5 comparison

Full `complete1514` comparison of prompt-only and trained B82 for Qwen3-VL-2B and Qwen3.5-2B. B82 runs the selected modular composition on every question: direct draft and search in parallel, then locate, ground, and solve.

The trained Qwen3 B82 arm reuses the previously completed frozen evaluation. All missing arms use the same inputs and Qwen3.5-27B judge rubric.
