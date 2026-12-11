# SCOPE-C: architecture, learned decisions, and prompt guide

This report documents the frozen implementation evaluated for Qwen3-VL-2B, Qwen3.5-2B, and Gemma4-E4B. It describes the deployed system rather than every experimental function in the repository.

## 1. Read this first: what is the learned policy?

**The outer policy is a tiny decision tree stored as JSON. It is not another language model, has no routing prompt, and does not generate a routing explanation.**

There are three different components:

| Component | What it does | What is trained? |
|---|---|---|
| Answer-generating reader | Writes drafts, evidence notes, refined answers, or fusion answers | Uses the frozen base QA checkpoint; these evaluated roles do not use the B47 reader or trained B82 task adapters |
| Source critic | Checks a proposed answer against the already encoded document sources; supplies quality estimates and a ranking score | A previously trained rank-8 LoRA verification adapter and small learned readouts |
| Outer policy | Decides whether to keep SCOPE, request the structured visual reader, or request fusion | A small decision tree fitted offline; runtime is ordinary numerical comparisons |

Think of them as **writer → checker → manager**. The checker scores an answer; the manager decides which computation to run. They are separate learned components.

All answer-writing roles within one evaluated system use the same model checkpoint. Parallel calls use two resident replicas of that checkpoint. The verification adapter is enabled for the source-checking suffix and disabled during QA generation. The 27B teacher is used offline, not during deployment.

## 2. The complete outer policy is very small

These are the actual frozen decisions, expressed in readable pseudocode:

```python
# Qwen3-VL-2B
return SCOPE(question, pages, chunks)

# Qwen3.5-2B
if the first text chunk matching any visual-source document is at rank 1 or 2:
    return SCOPE(question, pages, chunks)
else:
    answer = structured_visual_reader(question, pages)
    return answer if answer is nonempty else SCOPE(question, pages, chunks)

# Gemma4-E4B
candidate, source_rank = SCOPE(question, pages, chunks)
if source_rank > 0.2010834947108993:
    return candidate
else:
    answer = visual_text_fusion(question, pages, chunks)
    return answer if answer is nonempty else candidate
```

For Qwen3.5, a “match” means that a retrieved text chunk and one of the supplied page images belong to the same document. It does not mean that their contents agree or that the document is the correct one. The implemented feature is `first_matching_chunk_rank / number_of_chunks`; its learned cutoff is `0.5`. With five chunks, ranks 1–2 choose SCOPE; ranks 3–5 or no match choose the visual reader.

For Gemma, `source_rank` is the critic's ranking value for SCOPE's selected answer. **A ranking value of 0.201 is not a 20.1% correctness probability.**

Qwen3 has no newly promoted outer branch: none of the new candidate policies passed its calibration requirements. Its deployed outer rule retains the existing SCOPE procedure. That procedure still makes adaptive decisions internally.

The frozen files are [Qwen3](frozen/q3_policy.json), [Qwen3.5](frozen/q35_policy.json), and [Gemma](frozen/gemma4_e4b_policy.json).

## 3. What SCOPE itself does

SCOPE creates two answers in parallel:

```text
Question + five images + five text chunks → joint draft
Question + five text chunks              → text-only draft
                         parallel
                            ↓
                     source critic
                            ↓
             choose the higher-ranked draft
                            ↓
              sufficient predicted quality?
                 │                     │
                yes                   no
                 │                     │
             return it       SEARCH → LOCATE → GROUND → SOLVE
                                       │
                             score the refined answer
                                       │
                     return the highest-ranked nonempty
                     joint, textual, or refined answer
```

The joint draft sees **both images and text**. It is not an image-only B116 draft.

The critic produces two kinds of information:

1. Three quality estimates: correctness, factuality, and completeness.
2. A ranking score used to compare candidate answers for the same question.

First, SCOPE ranks the joint and textual drafts. It takes the minimum of the selected draft's three quality estimates. If this is below a checkpoint-specific threshold, it runs refinement. Otherwise, it returns the selected draft immediately.

| Checkpoint | Inner SCOPE refinement threshold |
|---|---:|
| Qwen3-VL-2B | 0.23677458825955366 |
| Qwen3.5-2B | 0.00381235655264559 |
| Gemma4-E4B | 0.0008212703617047674 |

These are calibrated operating thresholds on learned estimates. Their numerical scales differ across checkpoints. They should not be interpreted as literal, guaranteed probabilities of correctness.

**Two separate decisions exist:** the inner quality threshold decides whether to refine; the outer tree decides whether to retain SCOPE or use another reader. Gemma's outer `0.201...` ranking cutoff is different from its inner `0.000821...` quality cutoff.

An important safeguard: producing a refined answer does not force SCOPE to use it. SCOPE can retain an earlier draft if its ranking is higher. Empty text candidates are excluded; ties prefer earlier candidates; exact duplicate answers can reuse their critic score.

## 4. What SEARCH and the cached critic actually mean

### SEARCH is an evidence-request rewrite

In the deployed SCOPE path, SEARCH rewrites the question into a precise evidence request. It does not execute a web search or fetch another document set. LOCATE then selects from the already supplied page images, and GROUND reads those selected images.

The root text-only draft uses the original question and the original retrieved chunks. It does not wait for SEARCH, so it can run alongside the joint draft. SEARCH runs only when SCOPE decides refinement is needed.

There is no separate ASK/decomposition stage, coordinate-based crop tool, or new textual-grounding call inside this deployed SCOPE refinement path.

### The source critic reuses the source context

The joint reader saves its source-prefill cache: the encoded question, images, and retrieved text. The critic appends a short verification query containing the proposed answer to this cached source context.

The reused cache is the source prefix, not the joint draft's generated-answer history. The critic therefore evaluates each proposed answer against the same original source view.

The critic performs a model forward pass and reads hidden-state outputs through learned heads. It generates no textual verdict. Consequently:

- It is not another full image-reading or answer-generation call.
- It still costs compute: cache handling, the verification suffix, and the learned readouts are included in timing.
- It does not see a reference answer or know correctness with certainty.

## 5. How the outer tree was learned

The new policy uses the same 368-question dataset across the three checkpoint-specific fits: **234 FIT questions and 134 source-held CAL questions**. These are the outer-policy data; the existing neural critic was trained in a preceding stage.

For each FIT question, the pipeline actually executed the candidate answer procedures. An offline teacher compared their answers with trusted references and supplied the three quality flags. Thus training has observed outcomes for the available actions; inference does not have those outcomes.

The development action set included:

- Keep the existing SCOPE answer.
- Use the structured visual reader.
- Use visual–text fusion.
- Use visual draft-refine.
- Use visual–text draft-refine.

Only keep, structured visual reading, and fusion appear in the frozen deployed trees. The other procedures remain experimental controls rather than mandatory inference stages.

### What the learner tries to maximize

```text
Action utility = actual Avg3 improvement over SCOPE
                 − cost price × normalized additional generation work

Avg3 = (strict correctness + factuality + completeness) / 3
```

The three quality attributes have equal weight. There are no manually assigned 6/4/3 quality weights in this learner.

The cost-price grid is fixed: `0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 10, infinity`.

The tree builder tries feature cutoffs and chooses splits that improve total action utility. Candidate depths are 0–3, with at least 16 FIT examples per leaf and nine empirical-quantile candidate cutoffs per feature. Five target-source-group FIT folds select depth for each price; the selected tree is then refitted on all FIT questions. Supplied FIT distractor contexts can overlap these folds; the folds hold out target-source groups.

CAL selects among eligible price profiles. A promoted profile must preserve SCOPE's three CAL counts, match the strongest fixed CAL strict count, exceed the strongest fixed CAL Avg3, and pass a generation-work screening budget below fusion. Among eligible profiles, selection prefers higher summed quality counts, then lower predicted work. If none qualifies, retain SCOPE.

The development work proxy excludes verification overhead. Actual end-to-end warm measurements, including critic and cache work, are performed separately. CAL was reused across development hypotheses and is not an untouched test.

### What features can the tree inspect?

The candidate feature vector has 41 entries: a small projection of source-conditioned hidden states, quality estimates, ranking values, selected-route indicators, whether refinement happened, draft lengths and agreement, and retrieval-source metadata.

The fitted deployed trees are much simpler:

| Checkpoint | Final feature used | Tree depth | Selected cost price |
|---|---|---:|---:|
| Qwen3-VL-2B | None: retain SCOPE because no new profile passed CAL | 0 | No new profile |
| Qwen3.5-2B | First matching text-source rank, normalized by chunk count | 1 | 0.01 |
| Gemma4-E4B | Source-ranking score of SCOPE's selected answer | 1 | 0 |

The feature and cutoff were selected by the learning procedure. They were not written manually as model-family preferences. No taxonomy classifier is used in these deployed trees.

## 6. What “compiled” changes

Compilation means evaluating a learned condition as soon as its required observations exist.

For Qwen3.5, document-source matching is already known after retrieval. If the tree chooses the structured visual reader, SCOPE is skipped entirely, unless that reader returns an empty answer.

For Gemma, the tree needs SCOPE's selected-answer ranking score. SCOPE must run first. The compiler cannot legitimately invent that score before executing SCOPE.

For Qwen3, the outer tree retains SCOPE, so there is no newly promoted outer routing shortcut.

This is why the conceptual statement “SCOPE, then choose another reader” overstates the actual work for Qwen3.5. Eager and compiled execution were checked to return the same answers and decisions; compilation avoids work without changing the frozen answer-selection rule.

## 7. Every deployed prompt, summarized

Output caps are maxima, not fixed response lengths. All QA stages use greedy decoding with thinking mode disabled. The VisDoM-style readers still explicitly request evidence and a written reasoning section in their ordinary response format.

| ID | Stage | Input | Prompt summary | Output | Maximum new tokens |
|---|---|---|---|---|---:|
| P01 | Joint draft | Question, five page images, five text chunks | Answer every requested part; preserve entities, values, units and conditions; prioritize precise visible chart/table bindings; text can supplement prose | Concise final answer | 512 |
| P02 | Root text-only draft | Question and five text chunks | Answer completely using supplied evidence; do not invent missing facts | Concise final answer | 512 |
| P03 | SEARCH | Original question | Rewrite it as a precise evidence request; preserve scope, conditions and all requested parts; do not answer | Evidence request | 160 |
| P04 | LOCATE | Question, SEARCH request, five images | Identify relevant image IDs and visible table, figure, panel or text locations; do not answer | Source locations | 192 |
| P05 | GROUND | Original question and selected images | Transcribe needed visible facts with exact bindings; give facts rather than the derived final answer | `evidence:` and `reference:` lines | 320 |
| P06 | Preserving SOLVE | Question, joint draft, grounded visual note | Preserve the draft by default; correct only explicitly contradicted facts; retain every requested answer part | `final_answer: ...` | 512 |
| P07 | Source critic | Cached original source context, question, one proposed answer | Check source support, factual bindings and whether every requested part is answered | Three numerical estimates and ranking value through learned heads | **0 generated tokens**; a forward pass still runs |
| P08 | Structured visual reader | Question and five images | Extract relevant evidence, give a written reasoning section, then answer concisely and completely | Explicit Evidence / Chain of Thought / Answer sections | 512 |
| P09 | Fusion text reader | Question and five text chunks | Same structured reading format applied to textual evidence | Explicit Evidence / Chain of Thought / Answer sections | 512 |
| P10 | Fusion | Question and parsed outputs from P08 and P09 | Compare both responses; generally prefer visual evidence when both are logically supported; weigh the non-abstaining answer when the other declines; synthesize if needed | Explicit Analysis / Conclusion / Final Answer sections | **1,000** |

P02 and P09 are different prompts. P02 is an answer-only proposal inside SCOPE; P09 is the structured textual reader inside fusion.

P06 inherits the preserving editor instruction whose wording calls its draft a “direct visual answer draft.” In this SCOPE implementation, the actual user payload explicitly supplies the **joint image-and-text draft**. The exact appendix preserves this inherited wording rather than silently correcting the historical prompt.

P08 is shared by the standalone structured visual branch and the visual side of fusion. Neither receives dataset-specific instructions. The dataset-specific prompt dictionary elsewhere in the VisDoM module is not used by this SCOPE-C path.

The decision tree, source-matching feature, numerical heads, and threshold comparisons have no separate language-generation prompts.

### Prompts visible in the code but used only by comparison procedures

`serve.py` also contains `planned_visual(...)`, which implements fixed draft-refine controls. The deployed `execute_policy(...)` does not select this function in the frozen policies above.

| ID | Control-only prompt | Summary | Maximum new tokens |
|---|---|---|---:|
| C01 | Direct visual draft | Answer from the supplied page images, ignore distractors, perform required operations, return only the final answer | 256 |
| C02 | Textual GROUND | Extract exact facts for the SEARCH evidence request from newly retrieved chunks; give evidence and chunk references; do not calculate a final answer | 512 |
| C03 | Missing-only textual preserving SOLVE | Preserve the visual draft; text may fill an unanswered requested item but cannot replace an already answered visual item | 512 |

These controls reuse SEARCH, LOCATE, GROUND and, for the visual-only version, P06. Their SEARCH-based BM25 retrieval should not be confused with the deployed SCOPE path, whose root text draft uses the original retrieved chunks.

The upstream shared prompt dictionary also defines ASK and a generic `<SOLVE>` instruction. The deployed SCOPE refinement uses only SEARCH, LOCATE and GROUND from that dictionary; its actual SOLVE instruction is the preserving editor P06.

The [exact prompt reference](PROMPT_REFERENCE.md) includes the system instructions, user-message templates, source paths, and the offline grading prompt. [The JSON snapshot](PROMPT_REFERENCE.json) provides their machine-readable texts and source hashes.

## 8. Offline teacher prompt

The offline Qwen3.5-27B judge receives a question, trusted reference answer, and candidate answer. It returns correctness, factuality, and completeness flags, plus a short rationale. That teacher prompt is used to produce training labels or evaluate answers; it is not called by the deployed policy.

References are not inputs to the QA prompts, critic suffix, or outer tree. The established full benchmark was historically inspected, so its frozen transfer results should not be described as an untouched test. New policy fitting and calibration used separate FIT/CAL records.

## 9. Real example: why Gemma requests fusion

Recorded question:

> What is the percentage difference between football league 2?

The supplied chart shows **Yes: 71%** and **No: 29%** for Football League 2.

| Step | What actually happened |
|---|---|
| Joint and text drafts | Two answer proposals were generated in parallel |
| Inner critic decision | The selected draft's minimum quality estimate was about `0.000000891`, below Gemma's inner refinement threshold `0.000821` |
| Refinement | SEARCH, LOCATE, GROUND and preserving SOLVE ran |
| SCOPE selection | SCOPE still selected “The percentage for Football League 2 is 71%.” |
| Outer tree | The selected source-ranking score was `−0.352267`, below the outer cutoff `0.201083` |
| Extra reader | Structured visual and textual readers ran in parallel, followed by fusion |
| Visual evidence | The visual reader identified both 71% and 29%; textual retrieval did not provide a relevant answer |
| Final answer | The difference is **42 percentage points**, calculated as `71 − 29`; the recorded model response writes this as “42%” |

The outer tree did not know the correct answer was 42. It saw only the observed ranking value and followed the learned rule. The offline teacher's later correctness label is not an inference input.

This case pays for extra computation to repair an answer. Average savings arise on other cases where the policy retains a cheaper satisfactory answer. In the independent 80-case Gemma timing replication, average GPU work fell by 20.06%, but 51/80 individual adaptive requests were slower and observed p95 response time increased. Average savings do not imply that every request is faster.

[Recorded example](fresh/records/gemma4_e4b/194f72afba8b8795155765395a667152b7f027111327b562b518459c4ffc9a37.json)

## 10. Small Qwen3.5 example: skipping SCOPE

This example illustrates the routing arithmetic; it is not an additional measured result.

```text
Visual pages come from documents A and B.
Retrieved text chunks come from X, Y, Z, A, W.

First source match is at text rank 4.
Feature = 4 / 5 = 0.8.
0.8 > learned cutoff 0.5.

→ Run the structured visual reader.
→ Return its nonempty answer.
→ Do not run SCOPE's joint/text drafts, critic, or refinement.
```

If the first matching text source were at rank 1 or 2, this frozen policy would run SCOPE instead. Source overlap is a learned routing signal, not proof that text is correct or useful.

## 11. Generated calls and parallel execution

| Executed route | Generated LLM calls | Parallel portion |
|---|---:|---|
| Structured visual reader | 1 | None required |
| SCOPE without refinement | 2 | Joint draft and text-only draft |
| SCOPE with refinement | 6 | Joint/text drafts first; SEARCH → LOCATE → GROUND → SOLVE follows the critic's deferral decision |
| Gemma: SCOPE without refinement, then fusion | 5 | Joint/text drafts; later visual/text fusion readers |
| Gemma: SCOPE with refinement, then fusion | 9 | Same two parallel reader pairs, with refinement in between |

These counts exclude critic forward passes because they generate no text; their actual work is still charged. SCOPE checks up to two initial unique answers and, if necessary, one refined answer. Duplicate answer strings can reuse scores. The empty-answer fallback can add SCOPE calls to Qwen3.5's otherwise single-call visual branch.

The deployed system does not generate every candidate on every question. Generating all actor outputs is an offline training-data collection procedure.

## 12. Code map

| Question | Source |
|---|---|
| How does the outer policy execute? | [SCOPE-C serving](../../systems/b328_compiled_source_policy/serve.py), `execute_policy` |
| How are missing observations handled? | [Policy resolver](../../systems/b328_compiled_source_policy/policy.py), `resolve` and `known_from_retrieval` |
| What is the actual SCOPE execution order? | [Lazy SCOPE serving](../../systems/b319_lazy_search_serving/serve.py), `execute` |
| How are critic outputs computed? | [Source verification and ranking](../../systems/b317_shared_adaptive_serving/serve.py), `verify` |
| Where is the critic instruction? | [Critic query](../../systems/b292_trained_source_critic/data.py), `QUERY` |
| How is the tree trained and calibrated? | [Full-feedback policy learner](../../systems/b327_full_information_policy/run.py) |
| What are the features? | [Observed features and provenance](../../systems/b324_clean_global_options/postfit.py) |
| Which prompts are really used? | [Exact prompt reference](PROMPT_REFERENCE.md) |
| Where are the outcomes and limitations? | [Result summary](RESULTS.md), [evidence status](EVIDENCE_STATUS.json) |

Documentation only: this report does not change the frozen policy, model weights, prompts, or evaluation results.
