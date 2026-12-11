#!/usr/bin/env python3
"""Reproducible full-cache audit with empty-answer validation and paired pilot statistics."""
from __future__ import annotations
import json,math,re,collections
from pathlib import Path
from systems.b126_b116_text_supplement.run import ROOT,load,metrics,atomic
from systems.b104_visdom_reader.run_visdom import extract_sections
EXP=ROOT/'experiments/b132_gemma_solver_diagnosis';SRC=ROOT/'experiments/b131_multifamily_base/evaluation';OUT=ROOT/'analysis/gemma_visdom_vs_b116'
result={};pilot=json.loads((EXP/'RESULTS.json').read_text())['results']
for f in ['gemma3_4b','gemma4_e4b']:
 stages=load(SRC/f/'stages');pred={a:load(SRC/f/a/'records') for a in ['base','b116_visual','b116_text','visdom']};judge={a:load(SRC/f/a/'judgments','question_id') for a in pred}
 groups=collections.defaultdict(list)
 for q in stages:
  v=judge['visdom'][q]['judge']['correct'];b=judge['b116_text'][q]['judge']['correct'];groups['both' if v and b else 'visdom_only' if v else 'b116_only' if b else 'neither'].append(q)
 def evidence(t):return re.sub(r'^\s*evidence\s*:\s*','',re.split('reference:',t,flags=re.I)[0],flags=re.I).strip().strip('[] `').strip().lower()
 stats={'full_scores':{a:metrics(j.values()) for a,j in judge.items()},'groups':{g:len(qs) for g,qs in groups.items()},
  'visdom_only_text_input_empty':sum(not any(extract_sections(stages[q]['visdom_text']).values()) for q in groups['visdom_only']),
  'literal_text_not_found':sum(evidence(s['text_evidence'])=='not found' for s in stages.values()),'text_template_echo':sum('supported facts, or' in s['text_evidence'].lower() for s in stages.values()),
  'visdom_only_preserves_draft_exactly':sum(pred['b116_text'][q]['answer'].strip()==pred['b116_text'][q]['direct_answer_draft'].strip() for q in groups['visdom_only']),
  'pilot_paired':{}}
 for a in ['policy_only','visual_priority']:
  paired=pilot[f][a]['paired_vs_b116_text'];pvals={}
  for k,v in paired.items():
   n=v['repairs']+v['harms'];pvals[k]=min(1.,2*sum(math.comb(n,i) for i in range(min(v['repairs'],v['harms'])+1))/2**n) if n else 1.
  stats['pilot_paired'][a]={'counts':paired,'mcnemar_exact_two_sided_p':pvals,'interpretation':'exploratory; no multiple-testing correction'}
 result[f]=stats
atomic(OUT/'VALIDATED_AUDIT.json',result)
lines=['# Gemma: why VisDoM exceeds B116 + text','',
 'Investigation complete. All 200-question ablations for both Gemma models are generated and judged. Full-benchmark cache inspection and one manual image check supplement the pilot. No new full-benchmark model variant has been run.','',
 'I found and fixed an evaluation bug: the LLM judge sometimes hallucinated a correct response when the delivered answer was empty. Empty answers now count as deterministic failures for all three metrics. Original raw judgments and pre-correction summaries are retained. Validated derived reports use the same empty-answer guard for every compared configuration.','',
 '## Full 2,271-question scores after validation','','| Model | B116 visual strict | B116 + text strict | VisDoM strict |','|---|---:|---:|---:|']
for f,label in [('gemma3_4b','Gemma-3-4B'),('gemma4_e4b','Gemma-4-E4B')]:
 s=result[f]['full_scores'];lines.append('| '+label+' | '+' | '.join('{:.2f}%'.format(s[a]['correct']['percent']) for a in ['b116_visual','b116_text','visdom'])+' |')
lines+=['','## Controlled 200-question test','',
 'Same 200 questions for both models; 40 per dataset chosen by a fixed ID hash independently of model outcomes. These are exploratory benchmark-informed diagnostics, not an untouched final test. Cached B116 notes and drafts are fixed for the two priority changes. Both B116 solvers keep the 512-token limit. VisDoM branch-removal controls retain its 1,000-token fusion cap and original 512-token cached readers. These method budgets are not identical across B116 and VisDoM.','',
 '| Model | Existing B116 + text | Allow explicit text corrections | B108-style evidence priority | VisDoM |','|---|---:|---:|---:|---:|']
for f,label in [('gemma3_4b','Gemma 3'),('gemma4_e4b','Gemma 4')]:
 s=pilot[f];lines.append('| '+label+' | '+' | '.join('{:.1f}%'.format(s[a]['correct']['percent']) for a in ['b116_text','policy_only','visual_priority','visdom'])+' |')
lines+=['','Minimal text-correction changes repair 3 and harm 1 Gemma 3 answers; repair 7 and harm 4 Gemma 4 answers. The net strict gains are 1.0 and 1.5 points, with exact paired-test p-values 0.625 and 0.549. These small gains do not establish a dependable improvement. Gemma 4 factuality rises from 60.5% to 66.0% on the panel, while completeness stays at 56.5%. The broader B108-style policy lowers Gemma 4 strict correctness from 38.0% to 37.0%.','',
 '## What the modality ablation establishes','','| Model | VisDoM, both responses | Fusion with visual response only | Fusion with text response only |','|---|---:|---:|---:|']
for f,label in [('gemma3_4b','Gemma 3'),('gemma4_e4b','Gemma 4')]:
 s=pilot[f];lines.append('| '+label+' | '+' | '.join('{:.1f}%'.format(s[a]['correct']['percent']) for a in ['visdom','fusion_visual_only','fusion_text_only'])+' |')
lines+=['',
 'Gemma 4 benefits from complementary visual and textual evidence: removing either response substantially reduces the full fusion result. This is the same Gemma checkpoint in all roles, so the experiment does not reveal a stronger separate text model. It reveals a better reading/fusion procedure and useful textual evidence. Gemma 3 has less reliable textual evidence and depends more on its visual response. Standalone reader Answer-section scores are especially misleading without checking missing/truncated headings; the complete validated ablation table is in the experiment report.','',
 '## Why a priority change is insufficient','',
 '1. **The current rule blocks corrections.** B116 + text permits only missing-item additions and forbids text from correcting an existing answer. Relaxing this rule is sensible but, in this pilot, only a small part of the solution. Removing the default authority of the draft is not uniformly beneficial.','',
 '2. **The evidence supplied to the solvers differs.** VisDoM reads all five images with a 512-token structured evidence/reasoning/answer prompt. B116 starts with a 256-token direct draft, selects pages, and compresses them into a 320-token visual note. Gemma 4 selects one page for 2,134 questions, although a single selection is not inherently wrong. A solver cannot faithfully recover a fact that neither of its notes contains.','',
 '3. **Gemma 3 has an extraction-format problem.** Its text grounder echoes the literal `supported facts, or` template in 1,496/2,271 responses, and returns only `not found` in 671 evidence fields. A template-echo flag does not prove that every later line is empty, but it is a clear protocol failure. Gemma 4 has no template echoes and 409 literal not-found evidence fields.','',
 '4. **Text retrieval is not matched between existing systems.** VisDoM uses the original question for BM25; B116 uses SEARCH. Their top-five sets overlap by only 2.67 chunks on average for Gemma 3 and 3.31 for Gemma 4. Therefore the existing full-system difference is not a pure final-solver comparison.','',
 '5. **Final B116 answer truncation is not the cause.** Neither full-benchmark B116 + text solver hit its 512-token limit. VisDoM uses a different, longer structured fusion prompt and budget; simply raising B116 output limits would not repair the missing evidence.','',
 'Manual source check: in `scgqa_229`, Figure 11 on image 1 shows packet delivery ratio decreasing with the number of sources. Gemma 4 LOCATE chooses image 2 instead; its note gives a delay-caption description, and its text note names the chart without stating the trend. B116 preserves the incorrect draft saying increases; VisDoM sees the right chart and answers decreases. This is a location/reading failure that a simple priority swap cannot reliably repair.','',
 '## Recommendation','',
 'Keep precise visual bindings primary. Permit an explicit text-supported correction for the same entity, field, and condition instead of restricting text to missing items. Do not make text universally dominant or discard the draft indiscriminately. The next useful controlled change is the quality of the existing grounding outputs: avoid Gemma 3 template echoes and require the visual/text notes to contain the actual requested comparison, trend, or explanation facts rather than a caption or question restatement. Keep the number of calls and token caps fixed when testing that change. The current evidence does not justify replacing the full-benchmark method based on a priority-only tweak.','',
 'Artifacts: `VALIDATED_AUDIT.json`, `CACHE_AUDIT.json` (original pre-validation audit), per-model inspected examples, `experiments/b132_gemma_solver_diagnosis/RESULTS.md`, raw predictions/judgments, and the exact tested prompt in `POLICY_ONLY_PROMPT.txt`. All inference and evaluation artifacts remain on scratch.']
(OUT/'DIAGNOSIS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(result,indent=2))
