<!-- SCOPE FULL COST START -->

### SCOPE: measured execution cost

Quality uses all 2,271 questions per checkpoint. Cost uses the fixed 100-question paired panel per checkpoint, with two warmed resident replicas and counterbalanced mode order. All attempted source verification and cache-snapshot work is charged. CUDA stage seconds are summed device intervals, not provisioned GPU-hours, energy, or throughput. Cold loading is excluded.

**Qwen3-VL-2B**

| System | Mean response seconds | Mean summed CUDA seconds |
|---|---:|---:|
| Joint draft | 9.718 | 9.002 |
| SCOPE | 21.326 | 25.878 |
| Always-planned reference | 22.313 | 31.531 |
| Matched VisDoM (fusion 512) | 29.590 | 46.502 |
| Matched VisDoM (fusion 1000) | 29.731 | 46.793 |

| SCOPE compared with | Response time saved, source CI | CUDA time saved, source CI | Response time saved, host CI | CUDA time saved, host CI |
|---|---:|---:|---:|---:|
| Always-planned reference | 4.42% ([-12.55, 17.55]) | 17.93% ([4.13, 29.20]) | 4.42% ([-6.68, 15.09]) | 17.93% ([8.76, 26.94]) |
| Matched VisDoM (fusion 512) | 27.93% ([15.79, 37.67]) | 44.35% ([34.97, 51.92]) | 27.93% ([19.38, 36.25]) | 44.35% ([38.38, 50.15]) |
| Matched VisDoM (fusion 1000) | 28.27% ([16.83, 37.72]) | 44.70% ([35.25, 52.30]) | 28.27% ([19.64, 36.53]) | 44.70% ([38.65, 50.52]) |
| Joint draft | -119.45% ([-151.48, -92.94]) | -187.47% ([-230.48, -152.22]) | -119.45% ([-149.08, -92.94]) | -187.47% ([-226.74, -152.32]) |

Positive savings mean SCOPE uses less measured time; negative savings mean it uses more. Intervals are paired 95% clustered bootstrap intervals; an interval crossing zero does not establish a speedup. Planning was executed on 1066/2,271 requests.

| Full-suite quality comparator | Strict repairs | Strict harms | Strict / factual / complete net counts | Avg3 delta (pp) |
|---|---:|---:|---|---:|
| Matched VisDoM (fusion 512) | 331 | 260 | +71 / -42 / +254 | +4.15 |
| Matched VisDoM (fusion 1000) | 327 | 260 | +67 / -47 / +248 | +3.93 |
| Always-planned reference | 250 | 181 | +69 / +78 / +40 | +2.74 |
| Draft-Refine visual (B116) | 332 | 220 | +112 / +101 / +91 | +4.46 |
| Visual RAG | 431 | 182 | +249 / +122 / +382 | +11.05 |

A higher Avg3 can coexist with a lower strict score. Quality retention must be assessed for all three metrics; the table does not label every average improvement a win.

**Qwen3.5-2B**

| System | Mean response seconds | Mean summed CUDA seconds |
|---|---:|---:|
| Joint draft | 10.845 | 10.141 |
| SCOPE | 21.695 | 29.511 |
| Always-planned reference | 25.187 | 36.180 |
| Matched VisDoM (fusion 512) | 41.505 | 63.239 |
| Matched VisDoM (fusion 1000) | 43.326 | 65.108 |

| SCOPE compared with | Response time saved, source CI | CUDA time saved, source CI | Response time saved, host CI | CUDA time saved, host CI |
|---|---:|---:|---:|---:|
| Always-planned reference | 13.86% ([3.26, 25.27]) | 18.43% ([9.97, 27.37]) | 13.86% ([3.19, 23.66]) | 18.43% ([10.71, 26.23]) |
| Matched VisDoM (fusion 512) | 47.73% ([41.21, 54.35]) | 53.33% ([47.91, 58.86]) | 47.73% ([40.63, 54.41]) | 53.33% ([47.62, 58.90]) |
| Matched VisDoM (fusion 1000) | 49.93% ([43.95, 56.08]) | 54.67% ([49.47, 59.89]) | 49.93% ([43.06, 56.26]) | 54.67% ([49.09, 60.07]) |
| Joint draft | -100.05% ([-128.98, -73.60]) | -191.02% ([-228.83, -157.51]) | -100.05% ([-124.95, -78.45]) | -191.02% ([-223.18, -162.35]) |

Positive savings mean SCOPE uses less measured time; negative savings mean it uses more. Intervals are paired 95% clustered bootstrap intervals; an interval crossing zero does not establish a speedup. Planning was executed on 705/2,271 requests.

| Full-suite quality comparator | Strict repairs | Strict harms | Strict / factual / complete net counts | Avg3 delta (pp) |
|---|---:|---:|---|---:|
| Matched VisDoM (fusion 512) | 578 | 202 | +376 / +340 / +721 | +21.09 |
| Matched VisDoM (fusion 1000) | 381 | 281 | +100 / +105 / +296 | +7.35 |
| Always-planned reference | 171 | 150 | +21 / +68 / -39 | +0.73 |
| Draft-Refine visual (B116) | 312 | 342 | -30 / -12 / +5 | -0.54 |
| Visual RAG | 369 | 318 | +51 / -37 / +249 | +3.86 |

A higher Avg3 can coexist with a lower strict score. Quality retention must be assessed for all three metrics; the table does not label every average improvement a win.

**Gemma4-E4B**

| System | Mean response seconds | Mean summed CUDA seconds |
|---|---:|---:|
| Joint draft | 8.419 | 7.735 |
| SCOPE | 12.960 | 20.034 |
| Always-planned reference | 16.841 | 23.681 |
| Matched VisDoM (fusion 512) | 76.223 | 118.820 |
| Matched VisDoM (fusion 1000) | 79.370 | 121.970 |

| SCOPE compared with | Response time saved, source CI | CUDA time saved, source CI | Response time saved, host CI | CUDA time saved, host CI |
|---|---:|---:|---:|---:|
| Always-planned reference | 23.05% ([15.34, 29.66]) | 15.40% ([8.15, 21.56]) | 23.05% ([14.09, 30.37]) | 15.40% ([6.97, 22.99]) |
| Matched VisDoM (fusion 512) | 83.00% ([79.78, 85.69]) | 83.14% ([80.15, 85.71]) | 83.00% ([80.50, 85.27]) | 83.14% ([80.75, 85.37]) |
| Matched VisDoM (fusion 1000) | 83.67% ([80.69, 86.21]) | 83.57% ([80.70, 86.02]) | 83.67% ([81.35, 85.77]) | 83.57% ([81.30, 85.68]) |
| Joint draft | -53.94% ([-68.40, -41.09]) | -159.00% ([-180.65, -140.00]) | -53.94% ([-68.67, -42.15]) | -159.00% ([-180.17, -140.98]) |

Positive savings mean SCOPE uses less measured time; negative savings mean it uses more. Intervals are paired 95% clustered bootstrap intervals; an interval crossing zero does not establish a speedup. Planning was executed on 325/2,271 requests.

| Full-suite quality comparator | Strict repairs | Strict harms | Strict / factual / complete net counts | Avg3 delta (pp) |
|---|---:|---:|---|---:|
| Matched VisDoM (fusion 512) | 514 | 205 | +309 / +427 / +453 | +17.45 |
| Matched VisDoM (fusion 1000) | 220 | 327 | -107 / +20 / -142 | -3.36 |
| Always-planned reference | 174 | 104 | +70 / +103 / +26 | +2.92 |
| Draft-Refine visual (B116) | 541 | 185 | +356 / +307 / +272 | +13.72 |
| Visual RAG | 580 | 195 | +385 / +368 / +280 | +15.16 |

A higher Avg3 can coexist with a lower strict score. Quality retention must be assessed for all three metrics; the table does not label every average improvement a win.

<!-- SCOPE FULL COST END -->
