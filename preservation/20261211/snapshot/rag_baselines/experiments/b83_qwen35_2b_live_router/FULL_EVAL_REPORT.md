# Qwen3.5-2B B83 full evaluation

**Status: PASS** — 1,514 unique predictions and 1,514 Qwen3.5-27B judgments.

The `lr5e5` specialist bank was selected only on `dev150`; `heldout1364` remained sealed.

## dev150

| System | N | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Original Qwen3 B47 | 150 | 17.33% | 42.66% | 41.33% (62) | 52.67% (79) | 65.33% (98) |
| Original Qwen3 B83 | 150 | 15.33% | 40.56% | 42.00% (63) | 53.33% (80) | 69.33% (104) |
| Optimized Q35-B47 direct | 150 | 11.33% | 30.69% | 45.33% (68) | 51.33% (77) | 76.00% (114) |
| Q35-B83 live router | 150 | 11.33% | 31.49% | 45.33% (68) | 57.33% (86) | 72.67% (109) |

## heldout1364

| System | N | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Original Qwen3 B47 | 1364 | 20.89% | 44.17% | 44.35% (605) | 52.71% (719) | 72.87% (994) |
| Original Qwen3 B83 | 1364 | 20.01% | 43.68% | 45.09% (615) | 53.52% (730) | 75.44% (1029) |
| Optimized Q35-B47 direct | 1364 | 14.15% | 33.35% | 46.48% (634) | 52.49% (716) | 74.27% (1013) |
| Q35-B83 live router | 1364 | 14.81% | 33.76% | 48.83% (666) | 55.13% (752) | 75.88% (1035) |

## complete1514

| System | N | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Original Qwen3 B47 | 1514 | 20.54% | 44.02% | 44.06% (667) | 52.71% (798) | 72.13% (1092) |
| Original Qwen3 B83 | 1514 | 19.55% | 43.37% | 44.78% (678) | 53.50% (810) | 74.83% (1133) |
| Optimized Q35-B47 direct | 1514 | 13.87% | 33.08% | 46.37% (702) | 52.38% (793) | 74.44% (1127) |
| Q35-B83 live router | 1514 | 14.46% | 33.54% | 48.48% (734) | 55.35% (838) | 75.56% (1144) |

## Q35-B83 by dataset (complete1514)

| Dataset | N | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| paper_tab | 377 | 3.18% | 23.76% | 32.36% (122) | 45.36% (171) | 55.44% (209) |
| slidevqa | 551 | 29.40% | 40.33% | 53.54% (295) | 59.71% (329) | 79.85% (440) |
| spiqa | 586 | 7.68% | 33.45% | 54.10% (317) | 57.68% (338) | 84.47% (495) |

## Paired Q35-B83 comparisons

| Baseline | Split | Criterion | Q35-B83 only | Baseline only | Net | Difference | Exact p |
|---|---|---|---:|---:|---:|---:|---:|
| Optimized Q35-B47 direct | dev150 | strict | 17 | 17 | +0 | +0.00 pp | 1.0000 |
| Optimized Q35-B47 direct | dev150 | factual | 22 | 13 | +9 | +6.00 pp | 0.1755 |
| Optimized Q35-B47 direct | dev150 | complete | 11 | 16 | -5 | -3.33 pp | 0.4421 |
| Optimized Q35-B47 direct | heldout1364 | strict | 127 | 95 | +32 | +2.35 pp | 0.0372 |
| Optimized Q35-B47 direct | heldout1364 | factual | 141 | 105 | +36 | +2.64 pp | 0.0254 |
| Optimized Q35-B47 direct | heldout1364 | complete | 110 | 88 | +22 | +1.61 pp | 0.1354 |
| Optimized Q35-B47 direct | complete1514 | strict | 144 | 112 | +32 | +2.11 pp | 0.0525 |
| Optimized Q35-B47 direct | complete1514 | factual | 163 | 118 | +45 | +2.97 pp | 0.0086 |
| Optimized Q35-B47 direct | complete1514 | complete | 121 | 104 | +17 | +1.12 pp | 0.2861 |
| Original Qwen3 B47 | dev150 | strict | 23 | 17 | +6 | +4.00 pp | 0.4296 |
| Original Qwen3 B47 | dev150 | factual | 23 | 16 | +7 | +4.67 pp | 0.3368 |
| Original Qwen3 B47 | dev150 | complete | 23 | 12 | +11 | +7.33 pp | 0.0895 |
| Original Qwen3 B47 | heldout1364 | strict | 210 | 149 | +61 | +4.47 pp | 0.0015 |
| Original Qwen3 B47 | heldout1364 | factual | 210 | 177 | +33 | +2.42 pp | 0.1037 |
| Original Qwen3 B47 | heldout1364 | complete | 163 | 122 | +41 | +3.01 pp | 0.0177 |
| Original Qwen3 B47 | complete1514 | strict | 233 | 166 | +67 | +4.43 pp | 0.0009 |
| Original Qwen3 B47 | complete1514 | factual | 233 | 193 | +40 | +2.64 pp | 0.0587 |
| Original Qwen3 B47 | complete1514 | complete | 186 | 134 | +52 | +3.43 pp | 0.0043 |
| Original Qwen3 B83 | dev150 | strict | 21 | 16 | +5 | +3.33 pp | 0.5114 |
| Original Qwen3 B83 | dev150 | factual | 22 | 16 | +6 | +4.00 pp | 0.4177 |
| Original Qwen3 B83 | dev150 | complete | 19 | 14 | +5 | +3.33 pp | 0.4869 |
| Original Qwen3 B83 | heldout1364 | strict | 200 | 149 | +51 | +3.74 pp | 0.0074 |
| Original Qwen3 B83 | heldout1364 | factual | 205 | 183 | +22 | +1.61 pp | 0.2864 |
| Original Qwen3 B83 | heldout1364 | complete | 136 | 130 | +6 | +0.44 pp | 0.7592 |
| Original Qwen3 B83 | complete1514 | strict | 221 | 165 | +56 | +3.70 pp | 0.0051 |
| Original Qwen3 B83 | complete1514 | factual | 227 | 199 | +28 | +1.85 pp | 0.1908 |
| Original Qwen3 B83 | complete1514 | complete | 155 | 144 | +11 | +0.73 pp | 0.5631 |

## Deployment

- Default path: optimized Q35-B47 direct answer.
- Guarded path: search → locate → ground → solve for explicit calculation/comparison questions.
- Unsafe specialist outputs fall back to the direct answer.
- Routes: {'direct_default': 1309, 'b82_calculation': 199, 'direct_invalid_b82': 6}.
- All models are Qwen3.5-2B; Qwen3.5-27B is used only as the frozen evaluator.
