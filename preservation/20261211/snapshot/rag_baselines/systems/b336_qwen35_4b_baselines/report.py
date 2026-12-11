import json,statistics,time
from systems.b336_qwen35_4b_baselines.run import HERE,FAMILIES,METHODS,atomic
LABELS=dict(visual_rag='Visual RAG',text_rag='Text RAG',visdom='Modality fusion',dr_v='DR-V',dr_vt='DR-VT')
def main(state):
 graded=all((HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(8));mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text()) if graded else {};records=[json.loads(p.read_text()) for p in (HERE/'full/q35_4b').glob('*.json')];n=len(records);result={};lines=['# Matched Qwen3.5-4B fixed baselines','', 'Phase: **'+state['phase']+'**', '',f'Complete: {n}/2,271 questions; each provides all five fixed methods.','', '| Method | Strict | Factual | Complete | Avg3 | Mean online s |','|---|---:|---:|---:|---:|---:|']
 for method in METHODS:
  values=[r['modes'][method] for r in records];d=dict(n=n)
  if n:d['mean_seconds']=statistics.mean(v['wall_seconds'] for v in values)
  quality=['pending']*4
  if n==2271 and graded:
   labels=[json.loads((HERE/'teacher/primary'/(mapping['q35_4b::'+method+'::'+r['id']]+'.json')).read_text())['judge'] for r in records];d['percentages']=[100*sum(v[k] for v in labels)/n for k in ['correct','factually_correct','complete']];d['avg3']=statistics.mean(d['percentages']);quality=[f'{v:.2f}' for v in d['percentages']+[d['avg3']]]
  result[method]=d;lines.append('| '+LABELS[method]+' | '+' | '.join(quality)+' | '+(f"{d['mean_seconds']:.3f}" if n else 'pending')+' |')
 lines+=['','Same B334 question-specific pools, BGE@7 text, fixed five page images, role prompts, caps and decoding; original-query retrieval is precomputed and excluded from timing, while DR-VT includes Search-query retrieval. Eight one-GPU readers run per node; comparisons are separate allocations. No model-specific checker or route policy is borrowed from a 2B model. Those learned methods remain pending separate 4B training.']
 atomic(HERE/'RESULTS.json',dict(models={'q35_4b':result},all_quality_graded=graded,unix=time.time()));(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
