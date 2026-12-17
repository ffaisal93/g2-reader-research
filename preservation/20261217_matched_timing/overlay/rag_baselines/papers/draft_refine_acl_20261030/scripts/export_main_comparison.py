"""Read-only export of the selected original five-model results and trace diagnostics."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json, hashlib, csv, statistics
P=Path(__file__).resolve().parents[1];R=P.parents[1];E=R/'experiments'
FAMILIES=['q3','q35','q35_4b','gemma4_e4b','q3vl_32b']
NAMES=dict(zip(FAMILIES,['Qwen3-VL-2B','Qwen3.5-2B','Qwen3.5-4B','Gemma-4-E4B','Qwen3-VL-32B']))
G2=dict(zip(FAMILIES,['b341_global_qwen3_2b','b342_global_qwen35_2b','b358_global_qwen35_4b','b343_global_gemma4_e4b','b340_global_content_graph']))
METHODS=['visual_rag','text_rag','joint','visdom','g2_reader','dr_v','dr_vt','check_refine','adaptive_refine']
LABELS=dict(zip(METHODS,['Visual RAG','Textual RAG','Joint RAG','Modality fusion','G$^2$-Reader','DR-V','DR-VT','Check-and-Refine','Adaptive-Refine']))
DATASETS=['paper_tab','feta_tab','scigraphqa','spiqa','slidevqa'];DNAMES=['PaperTab','FeTaTab','SciGraphQA','SPIQA','SlideVQA'];KEYS=['correct','factually_correct','complete']
SOURCES={}
def read(p,track=False):
 raw=p.read_bytes()
 if track:SOURCES[str(p.relative_to(R))]=hashlib.sha256(raw).hexdigest()
 return json.loads(raw)
def key(qid,answer):return 'cand_'+hashlib.sha256(json.dumps([qid,answer.strip()],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
manifest=read(E/'b339_complete_model_suite/MANIFEST.json',True)
suite=read(E/'b339_complete_model_suite/RESULTS.json',True)['models']
warm=read(E/'b346_matched_warm_timing/RESULTS.json',True)['models']
joint=read(E/'b355_joint_draft_baseline/RESULTS.json',True)['models']
rows=[json.loads(l) for l in (E/'b339_complete_model_suite/INPUTS.jsonl').read_text().splitlines()];ids={r['id']:r for r in rows};assert len(ids)==2271
assert dict(Counter(r['dataset'] for r in rows))==dict(zip(DATASETS,[377,350,407,586,551]))
cache={};maps={};ledger={};diagnostics={}
def records(ex,f,sub='full'):
 k=(ex,f,sub)
 if k not in cache:
  files=list((E/ex/sub/f).glob('*.json'))
  with ThreadPoolExecutor(max_workers=12) as pool:cache[k]={v['id']:v for v in pool.map(read,files)}
 return cache[k]
def cell(f,m):
 if m=='g2_reader':ex=G2[f];actual=m;sub='full';expected=read(E/ex/'RESULTS.json',True)['models']['q35' if f=='q35_4b' else f]
 elif m=='joint':ex='b355_joint_draft_baseline';actual=m;sub='benchmark';expected=joint[f]
 else:
  previous=manifest['completed'][f].get(m);ex=previous['experiment'] if previous else 'b339_complete_model_suite';actual='compiled' if m=='adaptive_refine' and ex=='b334_bge7' else m;sub='full';expected=suite[f][m]
 recs=records(ex,'q35' if m=='g2_reader' and f=='q35_4b' else f,sub);assert set(recs)==set(ids),(f,m,ex,len(recs))
 if ex not in maps:
  p=E/ex/'teacher/PRIMARY_MAP.json';maps[ex]=read(p,True) if p.exists() else None
 label_paths={}
 for qid in ids:
  v=recs[qid] if m=='joint' else recs[qid]['modes'][actual]
  source_family='q35' if m=='g2_reader' and f=='q35_4b' else f
  uid=maps[ex][source_family+'::'+actual+'::'+qid] if maps[ex] is not None else key(qid,v['answer'])
  label_paths[qid]=(uid,E/ex/'teacher/primary'/(uid+'.json'))
 with ThreadPoolExecutor(max_workers=16) as pool:
  labels=dict(zip(ids,pool.map(read,[v[1] for v in label_paths.values()])))
 outcomes=[];diag=Counter();failures=Counter();routecounts=Counter();bodyhash=hashlib.sha256();sourcehash=hashlib.sha256();empty=0
 for qid,row in ids.items():
  rec=recs[qid];v=rec if m=='joint' else rec['modes'][actual];answer=v['answer'];empty+=not answer.strip()
  uid=label_paths[qid][0]
  label=labels[qid]['judge'];assert all(type(label[k]) is bool for k in KEYS)
  scores=[int(label[k]) for k in KEYS];outcomes.append((row['dataset'],scores))
  bodyhash.update(json.dumps([qid,answer],ensure_ascii=False).encode());sourcehash.update(json.dumps([qid,uid,scores]).encode())
  if m=='g2_reader':
   failure=v.get('model_format_failure');diag['questions']+=1;diag['calls']+=len(v['trace'])
   if failure:failures[str(failure)]+=1;diag['failed_questions']+=1
   for t in v['trace']:
    role={216:'checker',2048:'reasoner',1000:'planner'}.get(t.get('max_tokens'),'other');diag[role+'_calls']+=1
    if t.get('finish_reason')=='length':diag[role+'_at_limit']+=1
  elif m in ['check_refine','adaptive_refine']:
   if 'refinement_executed' in v:diag['refinement_observed_questions']+=1;diag['refined_questions']+=bool(v['refinement_executed'])
   routecounts[str(v.get('action','none'))]+=1
 stats={d:100*sum(sum(sc) for ds,sc in outcomes if ds==d)/(3*sum(ds==d for ds,sc in outcomes)) for d in DATASETS}
 percentages=[100*sum(sc[k] for ds,sc in outcomes)/2271 for k in range(3)];avg=statistics.mean(percentages)
 assert abs(avg-expected['avg3'])<1e-8,(f,m,avg,expected['avg3'])
 assert all(abs(a-b)<1e-8 for a,b in zip(percentages,expected['percentages']))
 seconds=expected['mean_seconds'] if m=='g2_reader' else joint[f]['mean_online_seconds'] if m=='joint' else warm[f][m]['mean_seconds']
 result=dict(model=NAMES[f],method=LABELS[m],n=2271,subsets=stats,percentages=percentages,avg3=avg,mean_seconds=seconds,timing_n=2271 if m=='g2_reader' else 64,
  source=ex,source_method=actual,empty_delivered=empty,answer_sha256=bodyhash.hexdigest(),labels_sha256=sourcehash.hexdigest(),execution_counts=dict(diag),route_counts=dict(routecounts))
 if m=='g2_reader':diagnostics[f]=dict(counts=dict(diag),failures=dict(failures),mean_calls=diag['calls']/2271,checker_limit_percent=100*diag['checker_at_limit']/diag['checker_calls'] if diag['checker_calls'] else None,reasoner_limit_percent=100*diag['reasoner_at_limit']/diag['reasoner_calls'] if diag['reasoner_calls'] else None)
 return result
for f in FAMILIES:
 ledger[f]={}
 for m in METHODS:ledger[f][m]=cell(f,m)
 print('Verified',NAMES[f],flush=True)
 cache.clear()
policies={}
for f in FAMILIES:
 if f in ['q3','q35','gemma4_e4b']:path=E/'b328_compiled_source_policy/frozen'/(f+'_policy.json')
 else:path=E/'b339_complete_model_suite/frozen'/(f+'_policy.json')
 if not path.exists():
  candidates=list((E/'b339_complete_model_suite').rglob(f+'_policy.json'));assert len(candidates)==1,candidates;path=candidates[0]
 policies[f]=read(path,True)
# Detailed appendix table; the timing refresh publishes the compact main table below.
lines=[r'\begin{table*}[p]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{5pt}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'Method & PaperTab & FeTaTab & SciGraphQA & SPIQA & SlideVQA & Overall & Mean s\\']
for f in FAMILIES:
 lines += [r'\midrule',r'\multicolumn{8}{l}{\textbf{'+NAMES[f]+r'}}\\']
 best=[max(ledger[f][m]['subsets'][d] for m in METHODS) for d in DATASETS]+[max(ledger[f][m]['avg3'] for m in METHODS)]
 for m in METHODS:
  c=ledger[f][m];vals=[c['subsets'][d] for d in DATASETS]+[c['avg3']];formatted=[(r'\textbf{'+f'{v:.2f}'+'}') if abs(v-b)<1e-8 else f'{v:.2f}' for v,b in zip(vals,best)]
  lines.append(LABELS[m]+' & '+' & '.join(formatted)+f" & {c['mean_seconds']:.2f}"+(r'$^{\dagger}$' if m=='g2_reader' else '')+r'\\')
lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Avg3 (\%) on all 2,271 questions, by subset and pooled overall; bold marks the highest value within each generator and quality column. Overall scores weight questions, not subsets equally. Mean online seconds use a separate matched 64-question warm panel for the non-graph methods; joint answering uses fresh calls on the same panel. $^{\dagger}$G$^2$-Reader times are full-run means over 2,271 questions and additionally include pool filtering, query embedding, graph retrieval and initial worker graph loading. Offline indexing, graph construction, training and judging are excluded. Direct methods use precomputed retrieval; DR-VT includes request-based text retrieval. Checker work and executed fallback calls are included in measured online time. Constant-keep policies share the Check-and-Refine rule but were generated independently. Scores retain the selected original runs.}',r'\label{tab:dataset-comparison}',r'\end{table*}']
(P/'tables/dataset_comparison.tex').write_text('\n'.join(lines)+'\n')
# Supplement all three original rubric scores rather than discard them.
lines=[r'\begin{table*}[p]',r'\centering\scriptsize',r'\begin{tabular}{llrrrr}',r'\toprule',r'Generator & Method & Strict & Factual & Complete & Avg3\\',r'\midrule']
for f in FAMILIES:
 for m in METHODS:
  c=ledger[f][m];lines.append(NAMES[f]+' & '+LABELS[m]+' & '+' & '.join(f'{v:.2f}' for v in c['percentages']+[c['avg3']])+r'\\')
 if f!=FAMILIES[-1]:lines.append(r'\midrule')
lines += [r'\bottomrule\end{tabular}',r'\caption{Full-benchmark strict correctness, judged factuality, completeness and their mean, using the same selected runs as Table~\ref{tab:current}.}',r'\label{tab:main-rubric}',r'\end{table*}']
(P/'tables/main_rubric_scores.tex').write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table*}[t]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{lrrrrr}',r'\toprule',r'Generator & \shortstack{Plan\\failures} & \shortstack{Checker at\\cap (\%)} & \shortstack{Reasoner at\\cap (\%)} & \shortstack{Calls/\\question} & \shortstack{Empty\\answers}\\',r'\midrule']
for f in FAMILIES:
 d=diagnostics[f];lines.append(NAMES[f]+f" & {d['counts'].get('failed_questions',0)} & {d['checker_limit_percent']:.2f} & {d['reasoner_limit_percent']:.2f} & {d['mean_calls']:.2f} & {ledger[f]['g2_reader']['empty_delivered']}"+r'\\')
lines += [r'\bottomrule\end{tabular}',r'\caption{Deterministic diagnostics from the full-benchmark G$^2$-Reader runs supplying the quality scores in Table~\ref{tab:current}. Plan failures count questions with a recorded planning-format or topology exception; cap rates count calls ending with the recorded output-limit stop reason, divided by all calls in that role. Checker and reasoner caps are 216 and 2,048 tokens. These are execution indicators, not semantic-error labels. All 2,271 questions remain in each model\textquotesingle s denominator.}',r'\label{tab:g2-step-diagnostics}',r'\end{table*}']
(P/'tables/g2_step_diagnostics.tex').write_text('\n'.join(lines)+'\n')
result=dict(models=ledger,g2_diagnostics=diagnostics,policies=policies,aggregate_sources_sha256=SOURCES,
 notes=['Original Check-and-Refine and Adaptive-Refine selected; newer retrained/matched variants excluded.','Warm timing panel and G2 full-run timings differ; no matched G2 speedup claim.','Frozen historical quality not rewritten after empty-Edit fallback patch.'])
(P/'data/main_comparison_verified.json').write_text(json.dumps(result,indent=2)+'\n')
flat=[]
for f in FAMILIES:
 for m,c in ledger[f].items():flat.append(dict(family=f,method=m,**c['subsets'],strict=c['percentages'][0],factual=c['percentages'][1],complete=c['percentages'][2],avg3=c['avg3'],mean_seconds=c['mean_seconds'],timing_n=c['timing_n'],source=c['source'],empty_delivered=c['empty_delivered']))
with (P/'data/current_comparison.csv').open('w') as stream:
 w=csv.DictWriter(stream,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
print('Exported 45 verified model-method cells.',flush=True)

# Publish only comparable timings in the main table.
import runpy
runpy.run_path(str(P/"scripts/refresh_matched_timing.py"),run_name="__main__")
