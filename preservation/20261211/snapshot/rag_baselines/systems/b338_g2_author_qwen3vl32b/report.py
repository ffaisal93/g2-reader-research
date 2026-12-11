import json,statistics,time,subprocess
from systems.b338_g2_author_qwen3vl32b.worker import ROOT,HERE,FAMILY,METHODS,read,atomic

def main(state):
 graded=all((HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(8));mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text()) if graded else {};records=[json.loads(p.read_text()) for p in (HERE/'full'/FAMILY).glob('*.json')];n=len(records);result={};lines=['# Original-author-code Qwen3-VL-32B-Instruct run','', 'Phase: **'+state['phase']+'**','',f'Question memories: {len(list((HERE/"graph_ready").glob("*.json")))}/2,271. QA: {n}/2,271, one measured run each. Saved first-run answers: {len(list((HERE/"online_parts").glob("*/g2_author_run1.json")))}/2,271.','', '| Run | Strict | Factual | Complete | Avg3 | Mean online s |','|---|---:|---:|---:|---:|---:|']
 for method in METHODS:
  values=[r['modes'][method] for r in records];d=dict(n=n)
  if n:d['mean_seconds']=statistics.mean(v['wall_seconds'] for v in values);d['native_failures']=sum(bool(v['native_failure']) for v in values);d['output_parse_failures']=sum(bool(v.get('output_parse_failed')) for v in values)
  quality=['pending']*4
  if graded and n==2271:
   labels=[json.loads((HERE/'teacher/primary'/(mapping[FAMILY+'::'+method+'::'+r['id']]+'.json')).read_text())['judge'] for r in records];d['percentages']=[100*sum(v[k] for v in labels)/n for k in ['correct','factually_correct','complete']];d['avg3']=statistics.mean(d['percentages']);quality=[f'{v:.2f}' for v in d['percentages']+[d['avg3']]]
  result[method]=d;lines.append('| '+method+' | '+' | '.join(quality)+' | '+(f"{d['mean_seconds']:.3f}" if n else 'pending')+' |')
 if graded and n==2271:
  scores=[result[m]['avg3'] for m in METHODS];times=[result[m]['mean_seconds'] for m in METHODS]
  aggregate=dict(avg3_mean=statistics.mean(scores),avg3_sample_std=statistics.stdev(scores) if len(scores)>1 else None,mean_seconds=statistics.mean(times),repetitions=len(METHODS))
  lines+=['',f"Single measured run: Avg3 {aggregate['avg3_mean']:.2f}; mean online {aggregate['mean_seconds']:.3f} s/question."]
 else:aggregate=None
 clean=not bool(subprocess.check_output(['git','-C',str(HERE/'upstream'),'status','--porcelain'],text=True).strip())
 lines+=['','The author checkout remains unmodified: '+str(clean)+'. Runtime configuration supplies local endpoints, paths and shared question IDs. The wrapper initializes the embedding client missing from the release and points tokenization to the verified local cache; upstream algorithm functions remain unchanged. Per explicit user choice, only the first measured run is evaluated; prior extra repetitions are archived and excluded. The run uses the same 2,271 questions, local BGE and local Qwen3.5-27B judge as our comparison; this is not an exact reproduction of published OpenAI-embedding/GPT-4 scores. Native graph building, five-document CSV selection, keyword retrieval, prompt truncation/tokenizer, XML plan parsing, DAG validation, decoding, refinement stopping and output extraction are preserved. The released evolution signature mismatch is also preserved and logged rather than silently repaired. Native runtime exceptions are retained as empty scored answers.']
 atomic(HERE/'RESULTS.json',dict(models={FAMILY:result},aggregate=aggregate,all_quality_graded=graded,upstream_core_unmodified=clean,user_selected_shared_evaluation=True,unix=time.time()));(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main(json.loads((HERE/'STATE.json').read_text()))
