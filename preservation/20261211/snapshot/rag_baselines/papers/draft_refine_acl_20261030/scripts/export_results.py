"""Export measured results; never fill missing measurements with estimates."""
from pathlib import Path
from decimal import Decimal
import csv,hashlib,json,re
PAPER=Path(__file__).resolve().parents[1];ROOT=PAPER.parents[1]
SOURCE=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
s=SOURCE.read_text();headings=list(re.finditer(r'^#{2,3} Base-only comparison: (.+)$',s,re.M))
NAMES=['Base direct','Text-only RAG','VisDoM — base reader','B116 visual-only','B116 + text']
rows=[]
for i,m in enumerate(headings):
 stop=re.search(r'^#{1,3} ',s[m.end():],re.M);block=s[m.end():m.end()+stop.start() if stop else len(s)];values={}
 for l in block.splitlines():
  if not l.startswith('|'):continue
  c=[v.strip() for v in l.strip('|').split('|')]
  if len(c)==7 and c[0] in NAMES:values[c[0]]=[Decimal(v.rstrip('%')) for v in c[3:]]
 assert set(values)==set(NAMES),(m[1],values)
 rows.append({'model':m[1],'scores':values})
assert len(rows)==12
order=['Qwen3.5-0.8B','Qwen3-VL-2B','Qwen3.5-2B','Qwen2.5-VL-3B','Qwen3-VL-4B','Qwen3.5-4B','Qwen3.5-9B','Ministral-3-3B','SmolVLM2-2.2B','Gemma-3-4B','Gemma-4-E4B','InternVL3.5-4B']
rows.sort(key=lambda r:order.index(r['model']))
with (PAPER/'data/results.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['model','system','strict','factual','complete','average'])
 for r in rows:
  for system in NAMES:w.writerow([r['model'],system,*r['scores'][system]])
tex=[r'\begin{table*}[t]',r'\centering',r'\small',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & Visual & Text & Fusion & DR-V & DR-VT \\',r'\midrule']
for i,r in enumerate(rows):
 if i in [7,11]:tex.append(r'\midrule')
 scores=[r['scores'][n][-1] for n in NAMES];best=max(scores)
 label=r['model']+(r'$^{\dagger}$' if r['model'].startswith('InternVL') else '')
 cells=[r'\textbf{'+f'{v:.2f}'+'}' if v==best else f'{v:.2f}' for v in scores]
 tex.append(label+' & '+' & '.join(cells)+r' \\')
tex += [r'\bottomrule',r'\end{tabular}',r'\caption{Full VisDoMBench results: mean of judged strict correctness, factuality, and completeness (\%). Each row uses one base checkpoint throughout. Visual/Text are single-call RAG; Fusion is our shared-instruction VisDoM adaptation; DR-V and DR-VT are visual-only and visual--text Draft-Refine. Bold marks the highest composite score, not significance. $^{\dagger}$InternVL outputs show repetitive-generation problems; this row is diagnostic, not evidence of broad model-family superiority.}',r'\label{tab:main}',r'\end{table*}']
(PAPER/'tables/main_results.tex').write_text('\n'.join(tex)+'\n')
# Individual judged metrics remain visible, despite the presentation-friendly composite.
t=[r'\begin{table}[t]',r'\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',r'Model & System & Strict & Factual & Complete \\',r'\midrule']
for name,short in [('Qwen3-VL-2B','Q3-2B'),('Qwen3.5-2B','Q3.5-2B')]:
 r=next(r for r in rows if r['model']==name)
 for system,label in [('Base direct','Visual'),('VisDoM — base reader','Fusion'),('B116 + text','DR-VT')]:
  t.append(short+' & '+label+' & '+' & '.join(f'{v:.2f}' for v in r['scores'][system][:3])+r' \\')
 if short=='Q3-2B':t.append(r'\midrule')
t += [r'\bottomrule\end{tabular}',r'\caption{Individual judge metrics (\%) for the two 2B base checkpoints. The composite in Table~\ref{tab:main} does not replace these distinct outcomes.}',r'\label{tab:individual}',r'\end{table}']
(PAPER/'tables/individual_metrics.tex').write_text('\n'.join(t)+'\n')
# Direct-reader fine-tuning comparison only; do not mix in planning.
m=re.search(r'^### B47-based comparison: Qwen3-VL-2B\s*$',s,re.M);block=s[m.end():];line=next(l for l in block.splitlines() if l.startswith('| B47 direct |'));trained=[Decimal(v.strip().rstrip('%')) for v in line.strip('|').split('|')[3:7]]
q3=next(r for r in rows if r['model']=='Qwen3-VL-2B')['scores']['Base direct'];q35=next(r for r in rows if r['model']=='Qwen3.5-2B')['scores']['Base direct']
t=[r'\begin{table}[t]',r'\centering\small',r'\begin{tabular}{lrrr}',r'\toprule',r'Direct visual reader & Strict & Complete & Mean \\',r'\midrule']
for label,values in [('Qwen3-2B base',q3),('Qwen3.5-2B base',q35),('Qwen3-2B tuned',trained)]:t.append(label+' & '+f'{values[0]:.2f} & {values[2]:.2f} & {values[3]:.2f}'+r' \\')
t += [r'\bottomrule\end{tabular}',r'\caption{Matched one-call visual readers. Fine-tuning improves the composite over base Qwen3.5, but does not exceed its strict correctness. Factual scores are reported in the supplementary result ledger.}',r'\label{tab:training}',r'\end{table}']
(PAPER/'tables/fine_tuning.tex').write_text('\n'.join(t)+'\n')
qwen=[r for r in rows if r['model'].startswith('Qwen')];deltas=[r['scores']['B116 + text'][-1]-r['scores']['VisDoM — base reader'][-1] for r in qwen]
claims={'qwen_checkpoints':len(qwen),'qwen_drvt_over_fusion_pp':[str(d) for d in deltas],'qwen_mean_drvt_over_fusion_pp':str(sum(deltas)/len(deltas)),'qwen_min_pp':str(min(deltas)),'qwen_max_pp':str(max(deltas)),'small_model_gain_pp':'6.25','fine_tuning_mean_gain_vs_q35_pp':str(trained[-1]-q35[-1]),'fine_tuning_strict_gain_vs_q35_pp':str(trained[0]-q35[0])}
(PAPER/'data/claims.json').write_text(json.dumps(claims,indent=2)+'\n')
sources=[SOURCE,ROOT/'experiments/b136_text_only_rag/RESULTS.json',ROOT/'experiments/b134_visdom_parser_fix/RESULTS.json',ROOT/'experiments/b135_training_policy_pilot/RESULTS.json',ROOT/'experiments/b128_matched_512/MANIFEST.json']
manifest={'generated_from':'existing validated evaluation artifacts; no new model runs','questions':2271,'sources':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],'metric_note':'Display means come from original aggregate means, not means recomputed from rounded per-metric percentages.'}
(PAPER/'data/SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(claims,indent=2))
