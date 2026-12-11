"""Progress and reference-conditioned final quality, without changing prior results."""
import json,statistics,time
from systems.b337_g2_qwen3vl32b.workflow import HERE,FAMILY,GRADE_SHARDS,atomic

def main(state=None):
 state=state or json.loads((HERE/'STATE.json').read_text());graded=all((HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(GRADE_SHARDS))
 paths=list((HERE/'full'/FAMILY).glob('*.json'));records=[json.loads(p.read_text()) for p in paths];records=[r for r in records if r.get('complete')];values=[r['modes']['g2_reader'] for r in records];n=len(values)
 value=dict(n=n,graphs=len(list((HERE/'graphs'/FAMILY).glob('*.json'))))
 if values:value.update(mean_seconds=statistics.mean(v['wall_seconds'] for v in values),mean_calls=statistics.mean(len(v['trace']) for v in values),mean_generated_tokens=statistics.mean(sum(t['completion_tokens'] for t in v['trace']) for v in values),online_model_format_failures=sum(bool(v['model_format_failure']) for v in values))
 if graded and n==2271:
  mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());labels=[json.loads((HERE/'teacher/primary'/(mapping[FAMILY+'::g2_reader::'+r['id']]+'.json')).read_text())['judge'] for r in records]
  value['percentages']=[100*sum(j[k] for j in labels)/n for k in ['correct','factually_correct','complete']];value['avg3']=statistics.mean(value['percentages'])
 atomic(HERE/'RESULTS.json',dict(models={FAMILY:value},all_quality_graded=graded,unix=time.time()))
 lines=['# Qwen3-VL-32B-Instruct: constrained G²-Reader adaptation','', 'Phase: **'+state.get('phase','prepared')+'**','',f"Graphs: {value['graphs']}/1,277. Completed QA: {n}/2,271.",'', 'The same source pools, 3 offline graph-evolution iterations, BGE-base-en-v1.5 embeddings, 5 graph candidates/query, first/last 2,048 online prompt tokens and initial plan plus up to 2 refinement rounds are used as in B333. Graphs are newly constructed with Qwen3-VL-32B-Instruct; only original source parses are shared. The online generator receives no reference answers and uses no teacher.', '', 'Offline grading uses the unchanged anonymous Qwen3.5-27B correctness/factuality/completeness rubric. Scores stay pending until full generation and grading finish.', '', '| Generator | Strict | Factual | Complete | Avg3 | Mean online s |','|---|---:|---:|---:|---:|---:|']
 quality=[f'{v:.2f}' for v in value['percentages']+[value['avg3']]] if 'avg3' in value else ['pending']*4
 lines.append('| Qwen3-VL-32B-Instruct | '+' | '.join(quality)+' | '+(f"{value['mean_seconds']:.3f}" if n else 'pending')+' |')
 lines+=['','Mean online time includes graph loading, query embedding, retrieval, planning/checking and generation. It excludes offline graph building, model startup and warmup. Partial-run means are progress indicators, not final results. This is a constrained adaptation, not reproduction of the published larger-model score.','', 'Smoke record: `SMOKE_PASS.json`. Protocol: `RUN_PROTOCOL.json`. Submissions: `STATE.json`.']
 if state.get('error'):lines+=['','Repair needed: '+state['error']]
 (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
