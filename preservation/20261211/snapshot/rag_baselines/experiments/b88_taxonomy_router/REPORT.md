# B88 fast taxonomy router

## Purpose

Test whether a question-only CPU classifier can reproduce the performance of the
evaluation-derived B83 guardrail. This is a reproduction diagnostic; the specialist
eligibility rule was motivated by prior evaluation analysis and is not claimed as a clean,
evaluation-independent routing discovery.

## Training data

- 1,716 unique B39/B40/B47 training questions.
- Zero exact normalized question overlap with complete1514.
- Five Qwen3.5-27B votes for each of planning, answer cardinality, and terminal operation.
- 25,740 total teacher decisions.
- Four 2-2-1 planning ties resolved with the taxonomy's frozen priority rule.
- Route target distribution: 425 specialist-eligible, 1,291 B47-default.

The deployed input is question text only. The classifier is a word/character TF-IDF model
with logistic-regression heads and requires no GPU or LLM routing call.

## Taxonomy accuracy on complete1514

| Head | Accuracy |
|---|---:|
| Planning structure | 55.09% |
| Answer cardinality | 76.22% |
| Terminal operation | 69.48% |
| Direct high-precision eligibility head | 83.88% |

The selected route is derived from the predicted cardinality and operation heads. Against
the B87 structural route target it has 86.26% accuracy, 72.52% precision, and 52.27% recall.
It selects B82 on 222 questions before output guarding.

## Frozen-answer simulation: complete1514

Each route selects an existing, independently judged B47 or B82 answer. No answer is regenerated.

| Model family | Route | B82 selected | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-2B | B47 only | 0 | 667 | 798 | 1,092 |
| Qwen3-2B | Historical B83 keyword route, matched judgments | 205 | 673 | 809 | 1,086 |
| Qwen3-2B | **Learned taxonomy route + guard** | **197** | **677** | **808** | **1,093** |
| Qwen3.5-2B | Q35-B47 only | 0 | 702 | 793 | 1,127 |
| Qwen3.5-2B | Historical B83 keyword route, matched judgments | 205 | 717 | 814 | 1,113 |
| Qwen3.5-2B | **Learned taxonomy route + guard** | **215** | **721** | **819** | **1,114** |

Published B83 rows were judged as separately assembled arms and are therefore included only
as external reference: Qwen3 B83 = 678/810/1,133 and Qwen3.5 B83 = 734/838/1,144
(strict/factual/complete). The matched frozen-candidate simulation is the controlled route
comparison. The learned Qwen3 route is within one strict point of the published B83 row. The
learned Qwen3.5 route is 13 strict points below the published B83 row, but improves over the
historical keyword route under the same frozen judgments by +4 strict, +5 factual, and +1 complete.

## Heldout1364

| Model family | Route | B82 selected | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-2B | B47 only | 0 | 605 | 719 | 994 |
| Qwen3-2B | Historical B83 keyword route | 186 | 614 | 733 | 988 |
| Qwen3-2B | **Learned taxonomy route + guard** | **178** | **615** | **729** | **995** |
| Qwen3.5-2B | Q35-B47 only | 0 | 634 | 716 | 1,013 |
| Qwen3.5-2B | Historical B83 keyword route | 186 | 647 | 734 | 1,003 |
| Qwen3.5-2B | **Learned taxonomy route + guard** | **194** | **649** | **738** | **1,001** |

## Verdict

The approach is promising but does not yet reproduce the same individual route decisions.
It matches Qwen3 B83-level strict performance, and it improves the matched historical B83
route for Qwen3.5. It still misses too many specialist cases for a final automatic router.

The direct binary eligibility head is overly conservative: 83.33% precision but only 25.97%
recall on complete1514. The taxonomy-derived route is better balanced.

## Missing training data

The taxonomy-derived route has 147 false negatives:

| Missing target group | Count |
|---|---:|
| Pair/mixed | 65 mixed-operation misses, predominantly pair questions |
| Arithmetic | 39 |
| Pair/explanation | 36 |
| Counting/aggregation | 7 |

It also has 61 false positives, dominated by 39 retrieval questions mistakenly treated as
specialist questions.

Add grounded examples in this order:

1. Pair questions with mixed outputs, especially SPIQA-style questions.
2. Pair questions asking for a value plus an explanation.
3. Arithmetic paraphrases without explicit words such as `difference`, `sum`, or `average`.
4. Hard-negative numerical retrieval questions that contain calculation-like language but
   require only transcription.
5. Verification questions and single-hop numerical lookups to strengthen the B47 boundary.
6. Counting questions across paper tables and slide charts.

For the clean automatic router, generate these on unused documents, run the frozen B47 and
B82 systems, judge both with Qwen3.5-27B, and train separate Qwen3 and Qwen3.5 performance
heads. Keep B47 as the target for ties. Do not use complete1514 to fit those heads or thresholds.

## Artifacts

- `data/training_questions.jsonl`: deduplicated questions.
- `data/training_taxonomy.jsonl`: finalized teacher labels.
- `data/LABEL_SUMMARY.json`: label counts and panel agreement.
- `results/qwen3/REPORT.json`: Qwen3 route simulation.
- `results/qwen35/REPORT.json`: Qwen3.5 route simulation.
- `results/*/models/*.joblib`: trained CPU classifiers.
- `results/*/predictions.jsonl`: per-question predicted taxonomy and routes.
- `results/*/route_errors.jsonl`: route classification errors.
