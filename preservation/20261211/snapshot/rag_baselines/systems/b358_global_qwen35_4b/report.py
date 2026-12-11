"""One-model progress, complete quality and separate ingestion/online timing."""
import statistics
import numpy as np
from systems.b358_global_qwen35_4b.common import *

def main(state=None):
    state=state or json.loads((HERE/'STATE.json').read_text())
    state=dict(state)
    iteration=int(state.get('iteration',0))
    state['completed_nodes']=len(list((HERE/'node_parts'/str(iteration)).glob('*.json')))
    rows=read(HERE/'INPUTS.jsonl');paths=list((HERE/'full'/FAMILY).glob('*.json'))
    values=[json.loads(p.read_text())['modes']['g2_reader'] for p in paths]
    result=dict(n=len(values),graphs=int((HERE/'GRAPH_READY.json').exists()))
    if values:
        durations=[v['wall_seconds'] for v in values]
        result.update(mean_seconds=statistics.mean(durations),median_seconds=statistics.median(durations),p95_seconds=float(np.percentile(durations,95)))
        import csv
        with (HERE/'ONLINE_TIMES.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['id','online_seconds']);writer.writeheader()
            for p,v in zip(paths,values):writer.writerow(dict(id=json.loads(p.read_text())['id'],online_seconds=v['wall_seconds']))
    labels=[];mapping=HERE/'teacher/PRIMARY_MAP.json'
    if mapping.exists():
        mapping=json.loads(mapping.read_text())
        for row in rows:
            p=HERE/'teacher/primary'/(mapping[FAMILY+'::g2_reader::'+row['id']]+'.json')
            if p.exists():
                value=json.loads(p.read_text())
                if all(type(value.get('judge',{}).get(k)) is bool for k in ['correct','factually_correct','complete']):labels.append([int(value['judge'][k]) for k in ['correct','factually_correct','complete']])
    if len(labels)==2271:
        result.update(percentages=[100*sum(v[j] for v in labels)/2271 for j in range(3)])
        result['avg3']=sum(result['percentages'])/3
    ingestion=HERE/'INGESTION_TIMING.json';ingestion=json.loads(ingestion.read_text()) if ingestion.exists() else None
    atomic(HERE/'RESULTS.json',dict(models={FAMILY:result},model='Qwen3.5-4B',all_quality_graded=len(labels)==2271,ingestion=ingestion,unix=time.time()))
    lines=['# G²-Reader: Qwen3.5-4B','',f"Phase: **{state['phase']}**. Answers: **{len(values)}/2,271**. Graded: **{len(labels)}/2,271**.",'',
        'The model builds its own graph over 1,277 documents (43,325 raw nodes), followed by three synchronous evolution passes. Only raw parses are reused. Similarity retrieval and graph-neighbor expansion are restricted to each question’s allowed documents. The model, BGE encoder, prompts, context limits and graph/QA procedure match the existing Qwen3.5-2B shared-graph experiment, apart from the generator size. Each question runs once.','',
        '| Strict % | Factual % | Complete % | Avg3 % | Mean online s |','|---:|---:|---:|---:|---:|',
        '| '+' | '.join(f'{v:.2f}' for v in result['percentages']+[result['avg3']])+f" | {result['mean_seconds']:.2f} |" if len(labels)==2271 else '| | | | | |','',
        'Graph-build time is recorded separately in INGESTION_TIMING.json. Online time includes graph loading on the worker’s first question, pool filtering, query embedding, retrieval, planning, checking and answer generation. It excludes offline graph construction, server startup and grading. Global graph descriptions may incorporate cross-document context even though raw online evidence is pool-filtered.','',
        f"Current graph coverage: {state.get('completed_nodes',0):,}/43,325 nodes in pass {state.get('iteration',0)}. Missing quality cells remain blank."]
    if ingestion:lines+=['',f"Graph build: {ingestion['elapsed_hours_including_queue']:.2f} hours elapsed including queue; {ingestion['allocated_gpu_hours']:.2f} allocated GPU hours."]
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
