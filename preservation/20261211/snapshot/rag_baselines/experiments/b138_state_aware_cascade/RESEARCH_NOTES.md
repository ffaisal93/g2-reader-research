# Research-guided next experiment: state-aware value-of-evidence cascade

## What the relevant primary works suggest

- **Self-REF / Learning to Route LLMs with Confidence Tokens (ICML2025):** learning confidence attached to actual model answers can be more useful for routing than generic verbal confidence. Our adaptation tests a learned head over frozen multimodal decoder states; it does not claim to reproduce Self-REF's token-training objective. https://proceedings.mlr.press/v267/chuang25b.html
- **Language Model Cascades: Token-Level Uncertainty and Beyond (ICLR2024):** deferral should account for variable-length token uncertainty; internal representations can add useful information. We therefore compare uncertainty-only features with frozen draft-state features and the previous question/draft sparse baseline. https://research.google/pubs/language-model-cascades-token-level-uncertainty-and-beyond/
- **Gatekeeper / I Know What I Don't Know:** train/calibrate specifically for deferral rather than assuming ordinary answer likelihood is a calibrated correctness estimate. Our targets are observed gains and harms of buying another evidence route. https://arxiv.org/abs/2502.19335
- **FLARE:** use evidence acquisition conditionally when uncertainty calls for it. The proposed middle action buys a single text-supported editor call before the more costly visual planning route. This is not FLARE's sentence-level retrieval algorithm. https://arxiv.org/abs/2305.06983
- **AutoMix (NeurIPS2024):** a cascade can use self-verification but must account for noisy confidence. We explicitly test controller overhead and compare with always-direct and always-full routes. https://proceedings.neurips.cc/paper_files/paper/2024/hash/ecda225cb187b40ea8edc1f46b03ffda-Abstract-Conference.html
- **Faster Cascades via Speculative Decoding (ICLR2025):** cascades and token-level speculative verification are different mechanisms. Our first implementation is adaptive evidence acquisition, not exact speculative decoding or a distribution-preserving decoder. https://research.google/pubs/faster-cascades-via-speculative-decoding/

## Why the previous pilot was insufficient

The earlier early gate used question/draft surface features or external BGE representations, and escalated to an adaptive prompt that was weaker than the strong fixed solvers. A cheaper gate beating that weak fallback is not sufficient. Small per-family outcome data also made policy selection unstable.

## Proposed change

```text
Frozen base model -> direct draft + decoder state + token uncertainty
                              |
                      learned action head
                 /            |              \
              STOP       TEXT_REPAIR        FULL_PLAN
            1 call        2 calls total    stronger fixed route
```

The head is trained from actual route outcomes, not from question type or a family-specific hand rule. The representation is intended to come from the same draft-generation pass at deployment; offline teacher-forced extraction may be used for training, but must not be counted as free inference. No27B model is deployed.

The full fallback must be selected using development data only and compared against a strong fixed baseline. The middle action is a single editor call with original-question BM25 chunks and the draft. All alternatives retain the draft rather than discarding already-generated work.

## Evidence required before claiming success

- Fresh source-document confirmation excluded from fitting and threshold selection.
- Strict correctness and the existing three-metric mean, with paired intervals; no hiding quality loss behind a weaker comparator.
- Always-direct, always-text-repair and always-full controls.
- Measured online generation/feature/controller latency and input/output tokens. Logical call reductions alone are not measured compute savings.
- Replay results must be labeled replay. A same-pass hidden-state implementation must be benchmarked before claiming no extra LLM pass.
- If the controller cannot identify improvements reliably, expand training outcomes or train confidence behavior; do not tune the fresh confirmation set until it passes.

## Additional adaptive-RAG comparisons

- Adaptive-RAG (NAACL2024) selects strategies through learned question-complexity estimates: https://aclanthology.org/2024.naacl-long.389/ . We test whether seeing the model's actual draft and internal state adds value beyond a question-only classifier.
- MBA-RAG (COLING2025) optimizes strategy selection with a bandit reward trading accuracy against retrieval cost: https://aclanthology.org/2025.coling-main.218/ . Our small offline outcome table supplies action counterfactuals directly; a simple cost-constrained head is the first test before RL.
- SPARKLE (ACL2026) learns a separate structured proxy agent for retrieval, independently of the answer model: https://aclanthology.org/2026.acl-long.1793/ . Our first pilot avoids an additional deployed generative agent by reusing the frozen reader's same-pass state; this is a design difference, not a demonstrated advantage.

## Implemented pilot protocol

Three families: Qwen3-VL-2B, Qwen3.5-2B and Gemma4-E4B. All224 previously observed questions are development now:160 fitting and64 calibration. Reserve96 source-disjoint questions for confirmation. BM25 indexes all2184 input pages from the training pool, with3761 OCR chunks; no gold answer or evidence note is indexed. Development reuses frozen SEARCH/LOCATE/visual notes, but regenerates HF direct drafts, same-pass features and all candidate final answers. Fresh confirmation executes all stages on the same HF backend.

Full fallback is chosen between preserving planning and VisDoM fusion on fitting outcomes only, by strict correctness then average then lower cost. Train uncertainty-only and state+uncertainty heads using source-group cross-validation. Calibrate STOP/repair margins on the64 calibration outcomes. Freeze every choice before confirmation labels. Strong fixed controls retain their standard call counts: VisDoM3 (not4), preserving planning6. A cascade that buys fusion after its direct draft costs4.

A separate16-question/model paired run, fixed by an ID hash, measures real conditional skips, CUDA generation time and end-to-end wall time with the controller included. It excludes shared model/head loading and alternates execution order. It is an HF single-request benchmark, not vLLM production serving throughput.

The controller also receives13 cheap lexical/retrieval-support statistics from original-question BM25 chunks (retrieval scores, question overlap and numeric coverage). These have no source labels or teacher-generated taxonomy. Model selection compares uncertainty only, uncertainty+retrieval context, and state+uncertainty+context through source-group cross-validation. The outcome target is strict-correctness gain relative to the fallback, without invented reward weights. A single shared margin is calibrated over9 choices; both strict correctness and the three-metric mean must stay within1 percentage point of the fallback on calibration. The96-question confirmation remains an independent test, not a guarantee of non-inferiority.

## Review corrections before freezing

The complete review is recorded in REVIEW_AUDIT.json. Two previously accepted identical Qwen3.5 answers had inconsistent route-labelled grades; final training/confirmation instead share one anonymous grade for each exact question/answer pair, even across model families. Three relevant-page hashes crossed the initial document-ID fit/cal split. Grouping document aliases by those source hashes and applying a fixed, outcome-independent seven-fold stratified group split restores160fit/64cal with zero hash overlap; the fresh96 were unchanged. The fallback bank now also includes visual-only B116 and the generic B108 visual-priority policy. All additional development outputs reuse cached upstream states.

Parallel reader branches were part of earlier designs. Serial HF wall-time measurements cannot establish a speedup against optimized parallel serving; report measured feature-inclusive GPU time and separately labeled estimated critical-path time. A stronger direct512 control and natural-question transfer remain necessary before broader compute-optimality/generalization claims. No such claims should follow solely from the balanced96 pilot.
