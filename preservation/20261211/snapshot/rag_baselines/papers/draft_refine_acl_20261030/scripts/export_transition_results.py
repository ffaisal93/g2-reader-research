"""Exact before/after answer-quality accounting; no new QA generation or policy fitting."""
from pathlib import Path
from collections import Counter
import json,hashlib,statistics
P=Path(__file__).resolve().parents[1];R=P.parents[1];D=P/'data/answer_transitions';H=R/'experiments/b360_answer_transition_audit'
F=['q3','q35','q35_4b','gemma4_e4b','q3vl_32b'];NAMES=['Qwen3-VL-2B','Qwen3.5-2B','Qwen3.5-4B','Gemma-4-E4B','Qwen3-VL-32B'];STAGES=['DR-V','Check-and-Refine','Adaptive-Refine'];KEYS=['correct','factually_correct','complete']
ts=[json.loads(l) for l in (D/'transitions.jsonl').read_text().splitlines()];labels=json.loads((D/'existing_labels.json').read_text())
for path in (H/'teacher/primary').glob('*.json'):labels[path.stem]=json.loads(path.read_text())
needed={t[k] for t in ts for k in ['before_uid','after_uid']};missing=needed-set(labels)
if missing:raise RuntimeError(f'Awaiting {len(missing)} exact-answer judge labels; no partial transition claims exported.')
for uid in needed:assert all(type(labels[uid]['judge'].get(k)) is bool for k in KEYS)
ledger=json.loads((P/'data/main_comparison_verified.json').read_text())['models'];result={};methodkeys=['dr_v','check_refine','adaptive_refine']
for stage,m in zip(STAGES,methodkeys):
 result[stage]={}
 for f in F:
  rows=[t for t in ts if t['stage']==stage and t['family']==f];assert len(rows)==2271
  counts=Counter();before=[0]*3;after=[0]*3
  for t in rows:
   b=labels[t['before_uid']]['judge'];a=labels[t['after_uid']]['judge'];changed=t['changed']
   counts['gate']+=t['gate'];counts['selected_revision']+=t.get('selected_revision',False);counts['changed']+=changed;counts['initial_correct']+=b['correct'];counts['initial_wrong']+=not b['correct'];counts['same_execution_control']+=t.get('same_execution_control',True)
   name=('correct' if b['correct'] else 'wrong')+'_to_'+('correct' if a['correct'] else 'wrong');counts[name]+=1
   if changed:counts['changed_'+name]+=1
   for k,key in enumerate(KEYS):before[k]+=b[key];after[k]+=a[key]
  assert counts['changed']==sum(counts['changed_'+x] for x in ['wrong_to_correct','correct_to_wrong','correct_to_correct','wrong_to_wrong'])
  assert counts['wrong_to_correct']-counts['correct_to_wrong']==after[0]-before[0]
  assert all(abs(100*n/2271-v)<1e-8 for n,v in zip(after,ledger[f][m]['percentages'])),(f,m)
  result[stage][f]=dict(n=2271,counts=dict(counts),before_counts=before,after_counts=after,gate_percent=100*counts['gate']/2271,changed_percent=100*counts['changed']/2271,
   strict_delta_pp=100*(after[0]-before[0])/2271,avg3_delta_pp=100*(sum(after)-sum(before))/(3*2271),repair_rate_percent=100*counts['wrong_to_correct']/counts['initial_wrong'] if counts['initial_wrong'] else None,
   harm_rate_percent=100*counts['correct_to_wrong']/counts['initial_correct'] if counts['initial_correct'] else None)
lines=[r'\begin{table*}[t]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'Generator & \shortstack{Extra\\action (\%)} & \shortstack{Answers\\changed (\%)} & \shortstack{Wrong answers\\repaired (\%)} & \shortstack{Correct answers\\harmed (\%)} & \shortstack{Strict accuracy\\before$\to$after (\%)} & \shortstack{$\Delta$ strict\\(pp)} & \shortstack{$\Delta$ Avg3\\(pp)}\\']
for stage in STAGES:
 lines += [r'\midrule',r'\multicolumn{8}{l}{\textbf{'+stage+r'}}\\']
 for f,name in zip(F,NAMES):
  v=result[stage][f];c=v['counts'];before=100*v['before_counts'][0]/v['n'];after=100*v['after_counts'][0]/v['n']
  lines.append(name+f" & {v['gate_percent']:.2f} & {v['changed_percent']:.2f} & {v['repair_rate_percent']:.2f} & {v['harm_rate_percent']:.2f} & {before:.2f}"+r'$\to$'+f"{after:.2f} & {v['strict_delta_pp']:+.2f} & {v['avg3_delta_pp']:+.2f}"+r'\\')
lines += [r'\bottomrule\end{tabular}',r'\caption{Paired answer changes on all 2,271 questions per generator. Extra-action and changed-answer percentages use all questions. Repair rate is the percentage of initially wrong answers made correct (higher is better); harm rate is the percentage of initially correct answers made wrong (lower is better). These two rates have different denominators; net accuracy uses all questions. ``Wrong'' means failing strict correctness, including incomplete answers. The controls are DR-V\textquotesingle s own visual draft, Check-and-Refine\textquotesingle s selected initial joint/textual draft and Adaptive-Refine\textquotesingle s checked answer. Their different starting accuracies are shown explicitly; the panels are not a controlled comparison starting from identical drafts. Extra action means refinement in the first two panels and alternative-route selection in the third. Changes are string differences and may include wording-only edits. For the 18 Qwen3.5 routing cases that bypass checking, the control is the separate Check-and-Refine run; Gemma uses same-execution controls. Accuracy and Avg3 gains are percentage points, not relative percentages. Raw counts appear in Appendix~\ref{app:transition-details}.}',r'\label{tab:answer-transitions}',r'\end{table*}']
(P/'tables/answer_transitions.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table*}[p]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{llrrrrrr}',r'\toprule',r'Stage & Generator & Initial correct & Wrong$\to$correct & Correct$\to$wrong & Correct$\to$correct & Wrong$\to$wrong & Repair / harm (\%)\\',r'\midrule']
for stage in STAGES:
 for f,name in zip(F,NAMES):
  v=result[stage][f];c=v['counts'];lines.append(stage+' & '+name+f" & {c['initial_correct']} & {c.get('wrong_to_correct',0)} & {c.get('correct_to_wrong',0)} & {c.get('correct_to_correct',0)} & {c.get('wrong_to_wrong',0)} & {v['repair_rate_percent']:.2f} / {v['harm_rate_percent']:.2f}"+r'\\')
lines += [r'\bottomrule\end{tabular}',r'\caption{Full strict-correctness transition counts for Table~\ref{tab:answer-transitions}. Repair rate divides wrong-to-correct transitions by initially wrong answers; harm rate divides correct-to-wrong transitions by initially correct answers. These rates describe delivered answers, not checker classification accuracy or evidence-selection precision.}',r'\label{tab:transition-details}',r'\end{table*}']
(P/'tables/transition_details.tex').write_text('\n'.join(lines)+'\n')
(D/'RESULTS.json').write_text(json.dumps(dict(models=result,n_questions=2271,fully_labelled=True,new_labels=len(list((H/'teacher/primary').glob('*.json'))),all_final_scores_match_main_table=True),indent=2)+'\n')
for stage in STAGES:
 print(stage)
 for f in F:
  v=result[stage][f];c=v['counts'];print(f,'gate',round(v['gate_percent'],2),'changed',c['changed'],'repairs/harms',c.get('wrong_to_correct',0),c.get('correct_to_wrong',0),'strict/avg',round(v['strict_delta_pp'],3),round(v['avg3_delta_pp'],3))
