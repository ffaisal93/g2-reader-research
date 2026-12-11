"""Export the revised paper's evidence from frozen experiment reports; no inference."""
from pathlib import Path
import ast, csv, hashlib, json, statistics, re
P=Path(__file__).resolve().parents[1]; R=P.parents[1]
sources={}
def read(path):
 p=R/path; raw=p.read_bytes(); sources[path]=hashlib.sha256(raw).hexdigest(); return json.loads(raw)
bge=read('experiments/b334_bge7/RESULTS.json')['models']
visual=read('experiments/b331_matched_baselines/RESULTS.json')['models']
g2=read('experiments/b333_g2_reader/RESULTS.json')['models']
diag=read('experiments/b333_g2_reader/DIAGNOSTICS.json')['models']
read('experiments/b333_g2_reader/COMPARABILITY_AUDIT.json')
read('experiments/b333_g2_reader/FINAL_AUDIT.json')
read('experiments/b333_g2_reader/GRAPH_AUDIT.json')
read('experiments/b334_bge7/RETRIEVAL_AUDIT.json')
component=read('experiments/b121_b116_component_matrix/RESULTS.json')['arms']
read('experiments/b121_b116_component_matrix/MANIFEST.json')
read('experiments/b328_compiled_source_policy/TRAINING_LINEAGE.json')
read('experiments/b309_all_expert_source_critic/PROTOCOL.json')
read('experiments/b327_full_information_policy/PROTOCOL.json')
read('experiments/b328_compiled_source_policy/fresh/RESULTS.json')
read('training_packets/qwen35_b40_b47_optimized_20261022/DEPLOYMENT.json')
read('training_packets/qwen35_b40_b47_replication_20261022/MANIFEST.json')
# Supporting diagnostics are kept in their original protocols.
for path in [
 'experiments/b85_b82_qwen3_qwen35_comparison/RESULTS.json',
 'experiments/b135_training_policy_pilot/RESULTS.json',
 'experiments/b134_visdom_parser_fix/RESULTS.json',
 'experiments/b328_compiled_source_policy/target_cost_replication/RESULTS.json',
 'experiments/b328_compiled_source_policy/target_cost/RESULTS.json',
 'experiments/b334_bge7/PROTOCOL.json',
 'experiments/b331_matched_baselines/PROTOCOL.json',
 'experiments/b328_compiled_source_policy/benchmark/RESULTS.json',
 'experiments/b132_gemma_solver_diagnosis/RESULTS.json']:
 if (R/path).is_file(): read(path)
names={'q3':'Qwen3-VL-2B','q35':'Qwen3.5-2B','gemma4_e4b':'Gemma-4-E4B'}
methods=[('visual_rag','Visual RAG'),('text_rag','Text RAG'),('visdom','Modality fusion'),('dr_v','DR-V'),('dr_vt','DR-VT'),('compiled','Adaptive-Refine')]
print('BGE method keys:',{k:list(v) for k,v in bge.items()})
# Use the method key actually present in the frozen B334 report.
scope_key=next(k for k in bge['q3'] if k not in ['text_rag','visdom','dr_vt'])
methods[-1]=(scope_key,'Adaptive-Refine')
current_methods=methods[:3]+[('g2','G$^2$-Reader (adapted)')]+methods[3:-1]+[('check_refine','Check-and-Refine (E3)')]+methods[-1:]
current={}; flat=[]
for family in names:
 current[family]={}
 for key,label in current_methods:
  if key=='check_refine':
   current[family][label]=None
   flat.append(dict(reader=names[family],method=label,strict='',factual='',complete='',avg3='',mean_seconds=''))
   continue
  d=g2[family] if key=='g2' else (visual if key in ['visual_rag','dr_v'] else bge)[family][key]
  assert d['n']==2271
  assert abs(sum(d['percentages'])/3-d['avg3'])<1e-8
  current[family][label]={k:d[k] for k in ['n','percentages','avg3','mean_seconds']}
  flat.append(dict(reader=names[family],method=label,strict=d['percentages'][0],factual=d['percentages'][1],complete=d['percentages'][2],avg3=d['avg3'],mean_seconds=d['mean_seconds']))
with (P/'data/current_comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
def table(file,cols,header,rows,caption,label,wide=True):
 env='table*' if wide else 'table'
 text=['\\begin{'+env+'}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+cols+'}',r'\toprule',header+r'\\',r'\midrule']
 text += [row+r'\\' for row in rows]
 text += [r'\bottomrule\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{'+env+'}']
 (P/'tables'/file).write_text('\n'.join(text)+'\n')
rows=[]
for fam in names:
 for key,label in current_methods:
  d=current[fam][label]
  if d is None:
   rows.append(names[fam]+' & '+label+' & & & & & ')
   continue
  scores=d['percentages'];best=max(x['avg3'] for x in current[fam].values() if x is not None)
  avg=f"{d['avg3']:.2f}"; avg=r'\textbf{'+avg+'}' if d['avg3']==best else avg
  rows.append(names[fam]+' & '+label+' & '+' & '.join(f'{x:.2f}' for x in scores)+' & '+avg+f" & {d['mean_seconds']:.2f}")
table('current_comparison.tex','llrrrrr','Generator & Method & Strict & Factual & Complete & Avg3 & Mean s',rows,'Comparison on all 2,271 questions using the same generators and allowed document pools. Scores are percentages; bold marks the highest measured Avg3 per generator. Blank cells indicate matched full-benchmark results not yet available. G$^2$-Reader is our constrained adaptation (Section~\\ref{sec:g2}). Mean online seconds exclude loading and warmup. Initial precomputed retrieval is excluded for page/chunk baselines; DR-VT includes request-based retrieval and G$^2$-Reader includes graph loading and retrieval. Offline graph construction is excluded. Adaptive-Refine includes trained checking and route selection. Training, memory and computation budgets differ.','tab:current')
rows=[]
for f in names:
 d=g2[f];a=diag[f]
 rows.append(names[f]+' & '+' & '.join(f'{x:.2f}' for x in d['percentages'])+f" & {d['avg3']:.2f} & {d['mean_seconds']:.2f} & {d['online_model_format_failures']}")
table('g2_adaptation.tex','lrrrrrr','Reader & Strict & Factual & Complete & Avg3 & Mean s & Empty',rows,'Constrained local-reader G$^2$-Reader adaptation, reported separately because method fidelity remains provisional. Each reader builds its own graphs. All 2,271 outputs are graded, including empty outputs. Online time includes graph loading and retrieval; offline graph construction and model loading are excluded. The context and retrieval restrictions in Section~\\ref{sec:g2} prevent interpreting these as a reproduction of the published method.','tab:g2')
rows=[]
for f in names:
 d=diag[f];a=d['stages'];last=d['final_answer_diagnostics']
 rows.append(names[f]+f" & {d['mean_calls']:.2f} & {d['mean_generated_tokens']:.0f} & {a['Checker216']['percent_length']:.2f} & {a['Reasoner2048']['percent_length']:.2f} & {last['final_length']}/{last['final_calls']}")
table('g2_diagnostics.tex','lrrrrl','Reader & Calls & Output tokens & Checker cap (\\%) & Reasoner cap (\\%) & Final at cap',rows,'Recorded online G$^2$ adaptation diagnostics. Calls and output tokens are per-question means. Cap rates are fractions of calls of that role; final-at-cap counts use the available final calls, excluding earlier DAG failures. Reaching a cap is a diagnostic, not proof that an answer is wrong. The checker/reasoner output caps of 216/2,048 tokens also occur in the released implementation.','tab:g2-diag')
rows=[]
for f in ['q3','q35']:
 for draft in ['base','b47']:
  for later in ['base','trained']:
   key=f'{f}_direct_{draft}_b82_{later}';d=component[key];a=d['scopes']['full2271']; n=a['n']; ps=[100*a[m]['count']/n for m in ['correct','factually_correct','complete']];delta=d['vs_same_family_base_base']['correct']
   rows.append(names[f]+' & '+('Base' if draft=='base' else 'Tuned')+' & '+('Base' if later=='base' else 'Trained')+' & '+' & '.join(f'{x:.2f}' for x in ps)+f" & {sum(ps)/3:.2f} & {delta['repairs']} & {delta['harms']}")
table('tuning_components.tex','lllrrrrrr','Reader & Draft & Later stages & Strict & Factual & Complete & Avg3 & Repairs & Harms',rows,'Matched historical visual-only component experiment on 2,271 questions. All arms use the same preserving solver instruction and 192-token final cap, with no text retrieval. Later stages are SEARCH/LOCATE/GROUND/SOLVE; trained stages use their recorded role checkpoints. Repairs and harms count strict-correctness changes against the all-base arm of the same reader. This is a separate protocol from Table~\\ref{tab:current}; direct tuning and later-stage tuning are distinct interventions.','tab:tuning-components')
rows=[]
for f in names:
 for key,label in methods:
  if key in ['visual_rag','dr_v']:continue
  d=bge[f][key];old=d['old']
  rows.append(names[f]+' & '+label+f" & {old['avg3']:.2f} & {d['avg3']:.2f} & {d['avg3']-old['avg3']:+.2f}")
table('retriever_sensitivity.tex','llrrr','Reader & Method & BM25@5 & BGE@7 & Change (pp)',rows,'Question-pool BM25 top five versus BGE top seven, with weights, policies, prompts, source chunks and visual pages fixed. Both the retriever and chunk count change; this is not an isolated embedding ablation. Each score covers 2,271 questions.','tab:retriever')
datasets={'paper_tab':'paper_tab/paper_tab.csv','feta_tab':'feta_tab/feta_tab.csv','scigraphqa':'scigraphvqa/scigraphqa.csv','spiqa':'spiqa/spiqa.csv','slidevqa':'slidevqa/slidevqa.csv'}
pools={}
for dataset,rel in datasets.items():
 p=R/'benchmarks/VisDoM_official'/rel;raw=p.read_bytes();sources[str(p.relative_to(R))]=hashlib.sha256(raw).hexdigest()
 with p.open() as f:
  lengths=[len(set(Path(d).stem for d in ast.literal_eval(r['documents']))) for r in csv.DictReader(f)]
 pools[dataset]=dict(n=len(lengths),minimum=min(lengths),maximum=max(lengths),mean=statistics.mean(lengths))
assert sum(v['n'] for v in pools.values())==2271
# Preserve exact source compositions and a complete direct-reader table.
training_stages={}
for stage in ['b39','b40','b47']:
 from collections import Counter
 rel='training_packets/qwen35_b40_b47_replication_20261022/data/'+stage+'/train.jsonl'
 p=R/rel;raw=p.read_bytes();sources[rel]=hashlib.sha256(raw).hexdigest()
 records=[json.loads(line) for line in raw.decode().splitlines()]
 training_stages[stage]={'records':len(records),'datasets':dict(Counter(r['dataset'] for r in records)),'tasks':dict(Counter(r.get('task','unspecified') for r in records))}
old_path='training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
p=R/old_path;raw=p.read_bytes();sources[old_path]=hashlib.sha256(raw).hexdigest();old_text=raw.decode()
with (P/'data/results.csv').open() as f:
 old_rows=list(csv.DictReader(f))
rows=[]
for model in ['Qwen3-VL-2B','Qwen3.5-2B']:
 base=next(x for x in old_rows if x['model']==model and x['system']=='Base direct')
 vals=[float(base[k]) for k in ['strict','factual','complete','average']]
 rows.append(model+' base & '+' & '.join(f'{v:.2f}' for v in vals))
 block=old_text.split('### B47-based comparison: '+model,1)[1].split('\n### ',1)[0]
 line=next(l for l in block.splitlines() if l.startswith('| B47 direct |'))
 vals=[float(x.strip().rstrip('%')) for x in line.strip('|').split('|')[3:7]]
 rows.append(model+' tuned & '+' & '.join(f'{v:.2f}' for v in vals))
table('fine_tuning.tex','lrrrr','Direct visual reader & Strict & Factual & Complete & Avg3',rows,'Historical matched one-call visual comparisons on 2,271 questions. Tuned denotes the recorded B47 reader of that family. These direct-answer results are separate from the role-composition matrix and current BGE@7 comparison.','tab:training',wide=True)
summary={'current':current,'g2':g2,'g2_diagnostics':diag,'component_matrix':component,'training_stages':training_stages,'pool_statistics':pools,'sources':sources,'interpretation':{'primary_protocol':'B334 BGE@7 with B331 visual controls','g2_method_comparability':'provisional; constrained local-reader adaptation','historical_protocols':'separate; not merged into current rows','new_model_inference':False}}
(P/'data/study_evidence.json').write_text(json.dumps(summary,indent=2)+'\n')
(P/'data/STUDY_SOURCE_MANIFEST.json').write_text(json.dumps({'sources':sources,'generated_tables':['current_comparison','g2_adaptation','g2_diagnostics','tuning_components','retriever_sensitivity','fine_tuning'],'notes':'Raw experiments unchanged. Source snapshots are identified by SHA-256. Historical result ledger and current comparison are separate.'},indent=2)+'\n')
print('Exported',len(flat),'primary rows and supporting evidence; pool stats:',pools)

# Separate reader groups visually without changing their rows.
p=P/'tables/current_comparison.tex'
s=p.read_text()
for label in ['Qwen3.5-2B','Gemma-4-E4B']:
 s=s.replace(label+' & Visual RAG',r'\midrule'+'\n'+label+' & Visual RAG')
p.write_text(s)
