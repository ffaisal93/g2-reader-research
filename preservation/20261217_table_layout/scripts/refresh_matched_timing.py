"""Publish only complete, audited matched timing; keep full-run graph timing separate."""
from pathlib import Path
import json,hashlib,re,csv,datetime,shutil,subprocess,os
P=Path(__file__).resolve().parents[1];R=P.parents[1];H=R/'experiments/b361_matched_all_method_timing'
LEDGER=P/'data/main_comparison_verified.json';d=json.loads(LEDGER.read_text());models=d['models'];families=list(models);methods=list(models[families[0]])
newpath=H/'RESULTS.json';auditpath=H/'FINAL_AUDIT.json';ready=False;timing=None
if newpath.exists() and auditpath.exists():
 timing=json.loads(newpath.read_text());ready=timing.get('complete') and json.loads(auditpath.read_text()).get('complete')
if ready:
 for f,mm in models.items():
  for m,c in mm.items():
   v=timing['models'][f][m];assert v['n']==64
   c.setdefault('previous_timing',dict(mean_seconds=c['mean_seconds'],timing_n=c['timing_n']))
   c.update(mean_seconds=v['mean_seconds'],timing_n=64,timing_source='b361_matched_all_method_timing',timing_boundary='warm_answering_after_initial_evidence_retrieval')
 d['notes']=[n for n in d.get('notes',[]) if 'Warm timing panel and G2 full-run timings differ' not in n]
 d['notes'].append('Primary timings are audited B361 warm answer-stage measurements on the same64 questions for all45 model-method cells; old graph full-run means are kept separately.')
 d['matched_timing']=dict(source='b361_matched_all_method_timing',complete=True,results_sha256=hashlib.sha256(newpath.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(auditpath.read_bytes()).hexdigest())
 LEDGER.write_text(json.dumps(d,indent=2)+'\n')
 quality_path=H/'QUALITY_BEFORE_TIMING.json'
 if quality_path.exists():
  original_quality=json.loads(quality_path.read_text())
  assert all(c[k]==models[f][m][k] for f,mm in original_quality.items() for m,c in mm.items() for k in c),'Timing update changed original quality results'
  (H/'QUALITY_PRESERVATION_AUDIT.json').write_text(json.dumps(dict(complete=True,all_45_original_quality_cells_unchanged=True),indent=2)+'\n')
lines=[r'\begin{table*}[p]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'Method & PaperTab & FeTaTab & SciGraphQA & SPIQA & SlideVQA & Overall & Warm s (64)\\']
for f,mm in models.items():
 lines += [r'\midrule',r'\multicolumn{8}{l}{\textbf{'+mm['joint']['model']+r'}}\\']
 subsets=list(mm['joint']['subsets']);best=[max(c['subsets'][ds] for c in mm.values()) for ds in subsets]+[max(c['avg3'] for c in mm.values())]
 for m,c in mm.items():
  vals=[c['subsets'][ds] for ds in subsets]+[c['avg3']];formatted=[r'\textbf{'+f'{v:.2f}'+'}' if abs(v-b)<1e-8 else f'{v:.2f}' for v,b in zip(vals,best)]
  seconds=f"{c['mean_seconds']:.2f}" if ready or m!='g2_reader' else ''
  lines.append(c['method']+' & '+' & '.join(formatted)+' & '+seconds+r'\\')
caption=(r'Avg3 (\%) on all 2,271 questions, by subset and pooled overall; bold marks the highest value within each generator and quality column. '
 r'Overall scores weight questions, not subsets equally. ')
if ready:
 caption+=(r'Warm answer-stage seconds are measured fresh for all nine methods on the same fixed 64-question panel, on the same workers, after explicit per-method warmup and with randomized method order. Initial evidence retrieval and model/index loading are excluded for every method; G$^2$-Reader\textquotesingle s initial graph evidence is prepared before the clock. All additional retrieval, planning, checking, generation and executed fallback work are included. These are answering-stage latencies, not end-to-end RAG times. Offline graph construction, indexing, training and judging are excluded. ')
else:
 caption+=(r'Existing non-graph seconds use the fixed 64-question warm panel. G$^2$-Reader\textquotesingle s timing cell is blank pending matched measurements; its old full-run means are excluded from this comparison. A fresh nine-method timing panel is in progress. ')
caption+=r'Quality scores retain the selected original full-benchmark runs; new timing calls do not replace those scores. Constant-keep policies share the Check-and-Refine rule but are measured independently.'
lines += [r'\bottomrule\end{tabular}',r'\caption{'+caption+'}',r'\label{tab:dataset-comparison}',r'\end{table*}'];(P/'tables/dataset_comparison.tex').write_text('\n'.join(lines)+'\n')
# Keep the main paper compact; retain dataset scores and timings in the appendix.
import runpy
runpy.run_path(str(P/'scripts/render_comparison_tables.py'),run_name='__main__')
# Preserve unmatched graph telemetry, explicitly outside the matched comparison.
old=json.loads((R/'experiments/b339_complete_model_suite/RESULTS.json').read_text())
graph_exp=dict(q3='b341_global_qwen3_2b',q35='b342_global_qwen35_2b',q35_4b='b358_global_qwen35_4b',gemma4_e4b='b343_global_gemma4_e4b',q3vl_32b='b340_global_content_graph')
raw=['Unmatched historical G2 full-run online timing (descriptive only; not used in the main matched comparison).','Model,N,Mean seconds']
for f,ex in graph_exp.items():
 v=json.loads((R/'experiments'/ex/'RESULTS.json').read_text())['models']['q35' if f=='q35_4b' else f];raw.append(f"{f},{v['n']},{v['mean_seconds']}")
(P/'data/G2_UNMATCHED_FULL_RUN_TIMES.txt').write_text('\n'.join(raw)+'\n')
# Correct the active Results text without changing quality numbers or other sections.
p=P/'main.tex';s=p.read_text();a=s.index(r'\section{Results and Findings}');b=s.index(r'\section{Ablation Studies}',a);part=s[a:b]
part=part.replace('Non-graph timings use the matched 64-question warm panel; graph timings are full-run means with additional retrieval work, as marked in the table.','All methods are being measured on the same fixed 64-question warm panel; graph timing cells remain blank until the matched run is complete.')
part=re.sub(r'G\$\^2\$-Reader has the longest recorded mean online time for every model:.*?Offline graph construction is excluded\.', 'The earlier graph and non-graph timings used different protocols and do not establish a matched speed comparison. The new timing panel uses the same questions and a common answering-stage clock.',part,flags=re.S)
if ready:
 part=part.replace('It reports overall Avg3 for each model. Dataset-level scores and available answering times appear in Appendix~\\ref{app:dataset-breakdown}', 'Block (a) reports overall Avg3 on the full benchmark, while block (b) reports mean answering time on the matched 64-question panel. Dataset-level scores appear in Appendix~\\ref{app:dataset-breakdown}')
 part=part.replace('All methods are being measured on the same fixed 64-question warm panel; graph timing cells remain blank until the matched run is complete.','All timing entries use fresh measurements on the same fixed 64-question panel, with explicit method warmup and a common clock after initial evidence retrieval. Additional retrieval and checker work remain included.')
 g=[models[f]['g2_reader']['mean_seconds'] for f in families];fu=[models[f]['visdom']['mean_seconds'] for f in families]
 ratios=[x/y for x,y in zip(g,fu)]
 replacement=f"On the matched panel, G$^2$-Reader takes {min(ratios):.2f}--{max(ratios):.2f} times as long as fusion, with mean answering times of {min(g):.2f}--{max(g):.2f} seconds across generators. These measurements exclude initial retrieval for both methods and include any further retrieval and reasoning requested during answering."
 part=part.replace('The earlier graph and non-graph timings used different protocols and do not establish a matched speed comparison. The new timing panel uses the same questions and a common answering-stage clock.',replacement)
 count=sum(models[f]['check_refine']['mean_seconds']<models[f]['dr_vt']['mean_seconds'] for f in families)
 part=re.sub(r'Its mean warm-panel time is below.*?seconds\.',f"On the matched panel, checking is faster than DR-VT for {count} of the five generators; both times include checker and conditional-generation work where applicable.",part)
 gm=models['gemma4_e4b'];replacement=f"Gemma takes {gm['check_refine']['mean_seconds']:.2f} seconds for Check-and-Refine, {gm['adaptive_refine']['mean_seconds']:.2f} for Adaptive-Refine and {gm['visdom']['mean_seconds']:.2f} for fusion."
 part=re.sub(r'Its mean time rises from .*?seconds\.',replacement,part)
 savings=[100*(1-models[f]['adaptive_refine']['mean_seconds']/models[f]['visdom']['mean_seconds']) for f in families]
 if min(savings)>0:part=re.sub(r'reduces warm-panel mean time by [\d.]+--[\d.]+\\%',lambda _: f'reduces matched warm-panel mean time by {min(savings):.2f}--{max(savings):.2f}'+r'\%',part)
 else:part=re.sub(r'and reduces warm-panel mean time by [\d.]+--[\d.]+\\%',lambda _:r'with matched answer-stage time reported separately in Table~\ref{tab:dataset-comparison}',part)
new=s[:a]+part+s[b:]
if ready:
 new=new.replace("Online timing includes graph loading on each worker's first question, pool filtering, query embedding, retrieval, planning, checking and answer generation. Offline graph construction, server startup and judging are excluded.", 'Matched answering-stage timing starts after model and graph loading, document-pool filtering and initial evidence retrieval. It includes all subsequent planning, retrieval, checking, answer generation and executed fallback work. Every method is warmed before measurement on the same 64 questions. Offline graph construction, server startup and judging are excluded.')
if new!=s:
 backup=P/'backups'/('main_before_matched_timing_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.tex');shutil.copy2(p,backup);p.write_text(new)
if ready:
 # The CSV remains explicit about its64-question timing cohort.
 flat=[]
 for f,mm in models.items():
  for m,c in mm.items():flat.append(dict(family=f,method=m,**c['subsets'],strict=c['percentages'][0],factual=c['percentages'][1],complete=c['percentages'][2],avg3=c['avg3'],mean_seconds=c['mean_seconds'],timing_n=64,source=c['source'],empty_delivered=c['empty_delivered']))
 with (P/'data/current_comparison.csv').open('w') as out:
  w=csv.DictWriter(out,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 print('Published complete audited matched64 timing for all45 cells.')
else:print('Withheld unmatched graph timing from main table while matched runs are pending.')

# Compile standalone Results/Ablations previews; the full paper still depends on its diagram asset.
source=(P/'main.tex').read_text();a=source.index(r'\section{Results and Findings}');b=source.index(r'\section{Discussion}',a)
part=source[a:b].replace(r'Appendix~\ref{app:main-rubric}',r'the supplementary rubric table').replace(r'Section~\ref{sec:g2}',r'the implementation details')
app=source[source.index(r'\section{Paired Answer-Transition Accounting}'):source.index(r'\section{Answer-Route Features and Calibration Controls}')]
preview=source[:source.index(r'\begin{document}')]+r'\begin{document}'+'\n'+part+r'\clearpage\appendix\section{Dataset Breakdown and Answering Time}\label{app:dataset-breakdown}\input{tables/dataset_comparison}\clearpage'+'\n'+app+r'\clearpage\section{Individual Quality Scores}\input{tables/main_rubric_scores}\clearpage\end{document}'+'\n'
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(R.parent/'cache'),TECTONIC_CACHE_DIR=str(R.parent/'cache/tectonic'))
for name in ['results_and_ablations_review','results_review']:
 (P/(name+'.tex')).write_text(preview)
 with (P/'build'/(name+'_compile.log')).open('w') as log:
  subprocess.run([str(R.parent/'tools/tectonic-0.17.0/tectonic'),'--keep-logs','--outdir','build',name+'.tex'],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

compact=['# Main comparison: original full-benchmark quality and matched answering-time panel','',
 'Each cell is Avg3 (%) / warm answer-stage seconds. Quality uses all2271 questions. Timings use the fixed64-question panel; graph timing is blank until the common-protocol run passes audit.','',
 '| Method | '+' | '.join(models[f]['joint']['model'] for f in families)+' |','|---|'+'---:|'*len(families)]
for m in methods:
 cells=[]
 for f in families:
  c=models[f][m];sec=f"{c['mean_seconds']:.2f}" if ready or m!='g2_reader' else 'pending'
  cells.append(f"{c['avg3']:.2f} / "+sec)
 compact.append('| '+models[families[0]][m]['method'].replace('G$^2$-Reader','G²-Reader')+' | '+' | '.join(cells)+' |')
(P/'data/MAIN_RESULTS_REVIEW.txt').write_text('\n'.join(compact)+'\n')
