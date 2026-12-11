# Text-only RAG: full VisDoMBench

One direct reader call with original-question BM25 top5 chunks. No images, planning, grounding or fusion. Same direct answer instruction as the visual baseline with modality terms changed; max256 answer tokens, temperature0, thinking off. Frozen Qwen3.5-27B judge.

| Model | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| Gemma-3-4B | 28.05% | 41.04% | 49.23% | 39.44% |
| Gemma-4-E4B | 34.79% | 60.15% | 46.76% | 47.23% |
| InternVL3.5-4B | 2.69% | 10.61% | 3.48% | 5.59% |
| Ministral-3-3B | 39.54% | 47.82% | 62.97% | 50.11% |
| Qwen2.5-VL-3B | 32.80% | 46.81% | 54.87% | 44.83% |
| Qwen3-VL-2B | 33.60% | 42.40% | 56.36% | 44.12% |
| Qwen3.5-2B | 28.93% | 40.73% | 49.32% | 39.66% |
| Qwen3.5-0.8B | 20.21% | 30.16% | 39.54% | 29.97% |
| Qwen3.5-4B | 38.66% | 53.63% | 56.32% | 49.54% |
| Qwen3.5-9B | 43.46% | 59.58% | 62.04% | 55.03% |
| Qwen3.5-2B (B47 trained) | 34.87% | 44.69% | 62.04% | 47.20% |
| Qwen3-VL-4B | 44.47% | 52.71% | 64.29% | 53.82% |
| Qwen3-VL-2B (B47 trained) | 37.47% | 45.27% | 62.13% | 48.29% |
| SmolVLM2-2.2B | 3.13% | 20.78% | 6.87% | 10.26% |
