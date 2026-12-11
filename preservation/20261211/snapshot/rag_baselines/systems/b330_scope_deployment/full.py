"""Full frozen deployment acquisition, enabled only by the balanced quality/cost gate."""
import argparse
import json
import os
import random
import socket
import time
from systems.b330_scope_deployment.audit import HERE,ROOT,FAMILIES,read,atomic,sha
from systems.b330_scope_deployment.collect import make_pair,clean,stem


def prepare():
    assert json.loads((HERE/'balanced/RESULTS.json').read_text())['full_expansion_gate_passed']
    rows=read(ROOT/'experiments/b322_scope_fullbenchmark/INPUTS.jsonl')
    rows=[{k:r[k] for k in ['id','dataset','question','candidate_pages','policy_chunks']} for r in rows]
    assert len(rows)==2271 and len({r['id'] for r in rows})==2271
    p=HERE/'FULL_INPUTS.jsonl'
    if p.exists():assert read(p)==rows
    else:p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    atomic(HERE/'full/PROTOCOL.json',dict(n_per_model=2271,families=FAMILIES,input_sha256=sha(p),serving_sha256=sha(HERE/'FROZEN_SERVING.json'),
        n_shards=192,questions_per_worker='11 or12',modes=['compiled','fusion'],native_full_quality_reference='Original frozen B328 outputs, separately labelled; no spliced latency.',
        warmup='Both methods on first assigned input, then distinct cache salt for measurement; warmup output excluded.',
        offline_grading_only=True,no_training_or_threshold_or_prompt_updates=True))


def collect(a):
    protocol=json.loads((HERE/'full/PROTOCOL.json').read_text())
    assert sha(HERE/'FULL_INPUTS.jsonl')==protocol['input_sha256']
    frozen=json.loads((HERE/'FROZEN_SERVING.json').read_text())
    assert sha(HERE/'FROZEN_SERVING.json')==protocol['serving_sha256']
    for path,checksum in frozen['code_sha256'].items():assert sha(ROOT/path)==checksum,path
    family=FAMILIES[a.task%3];shard=4*(a.task//3)+a.worker
    rows=read(HERE/'FULL_INPUTS.jsonl')[shard::protocol['n_shards']]
    missing=[r for r in rows if not (HERE/'full/records'/family/stem(r)).exists()]
    if not missing:return
    pair=make_pair(family,a.model,'split',a.endpoint)
    def execute(row,mode,label):
        pair.cache_salt='330full:'+label+':'+family+':'+row['id']+':'+mode
        return clean(pair.execute_policy(row) if mode=='compiled' else pair.fusion(row))
    for mode in ['compiled','fusion']:execute(missing[0],mode,'warm')
    for row in missing:
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-240:break
        order=['compiled','fusion'];random.Random('330full:'+family+':'+row['id']).shuffle(order)
        modes={mode:execute(row,mode,'measured') for mode in order}
        atomic(HERE/'full/records'/family/stem(row),dict(id=row['id'],dataset=row['dataset'],family=family,complete=True,
            modes=modes,order=order,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),no_online_reference_or_teacher=True,
            frozen_serving_sha256=protocol['serving_sha256'],cold_loading_and_explicit_warmup_excluded=True))
        print(json.dumps(dict(family=family,id=row['id'],complete=True)),flush=True)
    pair.pool.shutdown();pair.cache_pool.shutdown()


def report():
    import numpy as np
    results={};dest=HERE/'full/teacher'
    graded=all((dest/('COMPLETE_'+str(i)+'.json')).exists() for i in range(16))
    mapping=json.loads((dest/'PRIMARY_MAP.json').read_text()) if graded else {}
    cached=json.loads((ROOT/'experiments/b328_compiled_source_policy/benchmark/RESULTS.json').read_text())
    lines=['# Full frozen split SCOPE-C deployment','',
        'Actual vLLM generation plus unchanged native source critic; fixed B328 policy, prompts and output caps. The full suite was historically inspected and is not an untouched test set.',
        '', '| Model | Cases | System | Strict | Factual | Complete | Avg3 | Mean s | Median s | p95 s | Mean generated tokens |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        rows=[json.loads(p.read_text()) for p in (HERE/'full/records'/family).glob('*.json')]
        rows=[r for r in rows if r.get('complete')];n=len(rows)
        if not n:continue
        stats={}
        for mode in ['compiled','fusion']:
            vals=[r['modes'][mode] for r in rows];times=[v['wall_seconds'] for v in vals]
            v=dict(n=n,mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),p95_seconds=float(np.percentile(times,95)),
                mean_generated_tokens=float(np.mean([sum(t.get('output_tokens',0) for t in x['trace']) for x in vals])))
            if graded:
                labels=[json.loads((dest/'primary'/(mapping['split::'+family+'::'+mode+'::'+r['id']]+'.json')).read_text())['judge'] for r in rows]
                v['percentages']=[100*sum(r[k] for r in labels)/n for k in ['correct','factually_correct','complete']]
                v['avg3']=sum(v['percentages'])/3
            quality=[f'{x:.2f}' for x in v['percentages']+[v['avg3']]] if graded else ['pending']*4
            lines.append('| '+family+' | '+str(n)+' | '+mode+' | '+' | '.join(quality+[f'{v[k]:.3f}' for k in ['mean_seconds','median_seconds','p95_seconds','mean_generated_tokens']])+' |')
            stats[mode]=v
        results[family]=dict(n=n,split=stats,cached_native_quality_reference=cached['models'][family]['quality'],native_latency_not_replayed=True)
        if graded and n==2271:
            native=cached['models'][family]['quality']['compiled']
            lines.append('| '+family+' | 2271 | Native SCOPE-C (cached quality) | '+' | '.join(f'{x:.2f}' for x in native['percentages']+[native['avg3']])+' | — | — | — | — |')
            results[family]['split_scope_c_minus_same_backend_fusion_avg3_pp']=stats['compiled']['avg3']-stats['fusion']['avg3']
            results[family]['split_scope_c_minus_cached_native_scope_c_avg3_pp']=stats['compiled']['avg3']-native['avg3']
    atomic(HERE/'full/RESULTS.json',dict(models=results,all_quality_graded=graded,scope_policy_unchanged=True))
    lines+=['','Cached native quality is retained in RESULTS.json as a separately labelled reference. No cached latency is presented as a new native measurement. Request wall time is not GPU busy time, energy, or a concurrent throughput result. SCOPE-C uses one generator GPU plus one critic GPU. Fusion only needs one generator GPU; the idle resident critic must not be charged as a standalone fusion requirement.']
    (HERE/'full/REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect','report']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--model');p.add_argument('--endpoint');a=p.parse_args()
    prepare() if a.phase=='prepare' else report() if a.phase=='report' else collect(a)
