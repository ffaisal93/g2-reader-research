# B102: full VisDoMBench evaluation

This experiment extends the frozen 1,514-question evaluation to all 2,271
official VisDoMBench questions.  It preserves the original 1,514 retrieved
contexts and builds the missing FeTaTab (350) and SciGraphQA (407) contexts
with the official ColQwen2-v0.1 top-5 visual retrieval recipe.

Runtime and cache data must remain under Frontier scratch.  The target matrix
is five systems (base, prompt-only B82, B47, trained B82, and B98) for both
Qwen3-2B and Qwen3.5-2B.
