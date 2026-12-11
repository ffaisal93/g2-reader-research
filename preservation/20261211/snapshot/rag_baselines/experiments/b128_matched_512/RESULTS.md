# Matched text-512 / solver-512 comparisons

Full 2,271-question benchmark, Qwen3-VL-2B and Qwen3.5-2B. B116 variants use B47 only for the direct draft, with base B82 evidence and base final solvers. B108 is evaluated with all-base and all-B47 checkpoints. Textual grounding and final solver caps are 512 throughout these new variants; thinking off. Cached upstream visual stages are fixed. Frozen Qwen3.5-27B judge; no reference answers enter generation.

## q3

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| B108 all-B47 | 42.76% (971) | 55.57% (1262) | 66.62% (1513) | 54.98% |
| B116 visual-only: B47 draft + base B82 | 43.15% (980) | 52.09% (1183) | 69.88% (1587) | 55.04% |
| B116 + draft-aware text: B47 draft + base B82 | 43.55% (989) | 53.32% (1211) | 70.15% (1593) | 55.67% |
| B116 + text: B47 draft + base B82 | 44.96% (1021) | 53.37% (1212) | 72.35% (1643) | 56.89% |
| B108 | 45.93% (1043) | 54.43% (1236) | 71.11% (1615) | 57.16% |

## q35

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| B108 all-B47 | 46.28% (1051) | 57.07% (1296) | 67.94% (1543) | 57.10% |
| B108 | 48.97% (1112) | 58.56% (1330) | 69.00% (1567) | 58.84% |
| B116 + text: B47 draft + base B82 | 47.20% (1072) | 54.69% (1242) | 77.01% (1749) | 59.64% |
| B116 + draft-aware text: B47 draft + base B82 | 48.35% (1098) | 55.61% (1263) | 76.35% (1734) | 60.11% |
| B116 visual-only: B47 draft + base B82 | 48.79% (1108) | 55.88% (1269) | 76.97% (1748) | 60.55% |

