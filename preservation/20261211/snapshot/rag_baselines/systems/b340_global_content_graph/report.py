"""Comparable source-pool results with explicit graph-construction differences."""
import csv,json,statistics,time
import numpy as np
from systems.b340_global_content_graph.common import *

def model_scores(folder):
    path=folder/'RESULTS.json'
    if not path.exists():return None
    data=json.loads(path.read_text());value=data.get('models',{}).get(FAMILY)
    return value if value and data.get('all_quality_graded') else None

def main(state=None):
    state=state or json.loads((HERE/'STATE.json').read_text())
    paths=list((HERE/'full'/FAMILY).glob('*.json'));records=[json.loads(p.read_text()) for p in paths];values=[r['modes']['g2_reader'] for r in records]
    value=dict(n=len(values),graphs=int((HERE/'GRAPH_READY.json').exists()))
    if values:
        durations=[v['wall_seconds'] for v in values]
        value.update(mean_seconds=statistics.mean(durations),median_seconds=statistics.median(durations),
            p95_seconds=float(np.percentile(durations,95)),summed_question_seconds=sum(durations))
        columns=['id','dataset','online_seconds','global_index_load_seconds','pool_filter_seconds','planning_and_answering_seconds','retrieval_seconds','generation_request_seconds','loaded_global_index_this_question']
        with (HERE/'ONLINE_TIMES.csv.tmp').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for r,v in zip(records,values):writer.writerow(dict(id=r['id'],dataset=r['dataset'],online_seconds=v['wall_seconds'],**v.get('timing',{})))
        (HERE/'ONLINE_TIMES.csv.tmp').replace(HERE/'ONLINE_TIMES.csv')
    graded=all((HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(8))
    if graded and len(values)==2271:
        mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text())
        labels=[json.loads((HERE/'teacher/primary'/(mapping[FAMILY+'::g2_reader::'+r['id']]+'.json')).read_text())['judge'] for r in records]
        value['percentages']=[100*sum(l[k] for l in labels)/2271 for k in ['correct','factually_correct','complete']]
        value['avg3']=statistics.mean(value['percentages'])
    ingestion=None
    if (HERE/'INGESTION_TIMING.json').exists():ingestion=json.loads((HERE/'INGESTION_TIMING.json').read_text())
    atomic(HERE/'RESULTS.json',dict(models={FAMILY:value},all_quality_graded=graded,ingestion=ingestion,unix=time.time()))
    def cells(v):
        if not v or 'avg3' not in v:return ' | '.join(['']*5)
        return ' | '.join([*(f'{x:.2f}' for x in v['percentages']),f"{v['avg3']:.2f}",f"{v['mean_seconds']:.2f}"])
    lines=['# One reusable corpus Content Graph: Qwen3-VL-32B-Instruct','',
        'Phase: **'+state.get('phase','prepared')+'**. Completed answers: '+str(len(values))+'/2,271. One measured run per question.','',
        'The old author-code evaluation is paused at the user’s request. Completed artifacts are preserved. This experiment takes priority over the 12 missing model–method evaluations.','',
        'One graph is built offline from all 1,277 documents. Graph construction receives no question or reference. For each online question, both similarity search and graph links are restricted to its existing allowed document pool. The generator receives only raw content from those permitted documents.','',
        '| Offline graph setup | Graphs | Strict % | Factual % | Complete % | Avg3 % | Mean online s | Recorded worker h |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
        '| Author-code question pools (up to 5 documents; paused) | 2,271 planned |  |  |  |  |  |  |',
        '| Adapted per-document graphs (B337) | 1,277 | '+cells(model_scores(ORIGINAL))+' |  |',
        '| Single corpus graph with matched online pools (B340) | 1 | '+cells(value)+' | '+(f"{ingestion['aggregate_worker_hours']:.2f}" if ingestion else '')+' |','',
        'Recorded worker hours sum journaled processing attempts and merges, excluding server startup. Hard-killed attempts may lack a journal, so this is a lower bound. INGESTION_TIMING.json separately reports queue-inclusive elapsed graph-build time and Slurm-allocated GPU hours, including startup, idle time and interrupted jobs. Shared PDF parsing, smoke tests, QA and grading are excluded from graph-build measurements. Request latency and allocated GPU hours are not GPU busy time. Historical ingestion cells remain blank until accounting is verified.','',
        'This is a configuration comparison, not an isolated graph-size ablation. B340 uses the B337 adapted online planner and limits, but distributed offline evolution reads a frozen snapshot per pass. B338 uses the author-code planner and different retrieval/context settings. Global offline descriptions and embeddings can incorporate cross-document context, including documents outside an online question’s pool. Raw online evidence remains pool-filtered.','',
        'Online timing: each question includes permitted-pool filtering, query embedding, retrieval, planning, evidence checking and answer generation. The first question in each worker also includes loading the shared index; later questions reuse it. Server startup, synthetic warmup, offline construction and grading are excluded. ONLINE_TIMES.csv preserves individual measurements; RESULTS.json reports mean, median and 95th percentile. Retrieval and generation components are nested in total online time and must not be added to it.', '', 'Artifacts: `MANIFEST.json`, `GRAPH_READY.json`, `INGESTION_TIMING.json`, `INGESTION_SLURM_ACCOUNTING.txt`, `ONLINE_TIMES.csv`, `STATE.json`, `FINAL_AUDIT.json`. Missing results stay blank.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
