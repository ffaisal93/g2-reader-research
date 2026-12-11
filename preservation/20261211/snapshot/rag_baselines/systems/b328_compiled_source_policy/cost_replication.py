"""One fixed80-question independent Gemma cost replication; policy unchanged."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import time
from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, sha
from systems.b323_drvt_completion.run import read, atomic

HERE=POLICY/'target_cost_replication'


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    source=ROOT/'experiments/b322_scope_fullbenchmark'
    old={r['id'] for r in read(POLICY/'target_cost/INPUTS.jsonl')}
    ids=[qid for qid in json.loads((source/'COST_PANEL.json').read_text())['ids'] if qid not in old]
    assert len(ids)==80
    data={r['id']:r for r in read(source/'INPUTS.jsonl')}
    HERE.mkdir(parents=True,exist_ok=True)
    (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(data[qid])+'\n' for qid in ids))
    base=json.loads((POLICY/'target_cost/COLLECTION_PROTOCOL.json').read_text())
    atomic(HERE/'PROTOCOL.json',dict(unix=time.time(),n=80,model='gemma4_e4b',
        selection='All80 remaining questions in the ORIGINAL frozen B322100 cost panel, excluding the entire initial20. No filters on quality, actions or measured costs.',
        reason='Initial20 Gemma mean GPU work saving was positive, but both question and host intervals included zero.',
        fixed_single_replication=True,no_further_data_dependent_extension=True,no_policy_or_quality_feedback_to_fitting=True,
        cost_only=True,reference_answers_not_loaded=True,modes=['compiled','fusion'],
        warmup='Both algorithms once on this exact input, separately recorded; no weight updates.',
        measured='Both algorithms freshly execute, counterbalanced on same host and two resident replicas; include all attempted critic/cache/fallback calls.',
        excluded='Cold load and recorded warmup; CUDA intervals are not energy, provisioned node-hours or throughput.',
        original20_not_pooled_into_confirmatory_interval=True,
        frozen_policy_sha256=sha(POLICY/'FROZEN.json'),inputs_sha256=sha(HERE/'INPUTS.jsonl'),
        code_sha256=dict(base['code_sha256'],**{str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))})))
    print(json.dumps(dict(replication_cases=80,nodes=20)))


def collect(a):
    from systems.b328_compiled_source_policy.serve import Pair
    protocol=json.loads((HERE/'PROTOCOL.json').read_text())
    assert sha(POLICY/'FROZEN.json')==protocol['frozen_policy_sha256']
    assert sha(HERE/'INPUTS.jsonl')==protocol['inputs_sha256']
    for p,digest in protocol['code_sha256'].items():assert sha(ROOT/p)==digest,p
    row=read(HERE/'INPUTS.jsonl')[4*a.task+a.worker]
    dest=HERE/'records'/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
    previous=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],complete=False,modes={})
    if previous['complete']:return
    if previous.get('modes'):previous.setdefault('interrupted_windows',[]).append(dict(modes=previous['modes'],host=previous.get('host'),warmup=previous.get('warmup')))
    previous.update(modes={},host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'))
    pair=Pair('gemma4_e4b',a.model)
    online={k:row[k] for k in ['question','candidate_pages','policy_chunks']}
    def run(mode):return pair.execute_policy(online,compiled=True) if mode=='compiled' else pair.fusion(online)
    def clean(v):
        for t in v['trace']:t.pop('hidden',None)
        return v
    try:
        warm={mode:clean(run(mode)) for mode in ['compiled','fusion']}
        previous['warmup']={mode:dict(wall_seconds=v['wall_seconds'],gpu_seconds=v['gpu_seconds'],answer_sha256=hashlib.sha256(v['answer'].encode()).hexdigest()) for mode,v in warm.items()}
        order=['compiled','fusion'];random.Random('328-gemma-cost-replication::'+row['id']).shuffle(order);previous['order']=order
        for mode in order:
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:raise TimeoutError('Repeat incomplete paired window on resumption.')
            previous['modes'][mode]=clean(run(mode));atomic(dest,previous)
        cached=json.loads((POLICY/'benchmark/records/gemma4_e4b'/dest.name).read_text())
        checks={mode+'_warmup_parity':previous['modes'][mode]['answer']==warm[mode]['answer'] for mode in order}
        checks.update({mode+'_frozen_full_quality_parity':previous['modes'][mode]['answer']==cached['answers'][mode] for mode in order})
        assert all(checks.values()),checks
        previous.update(checks=checks,complete=True,all_work_charged=True,no_online_teacher=True,no_reference_seen=True)
        atomic(dest,previous);print(json.dumps(dict(id=row['id'],complete=True)),flush=True)
    except TimeoutError as e:
        previous.update(complete=False,resumption_reason=str(e));atomic(dest,previous)
    finally:pair.pool.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--model');a=p.parse_args()
    prepare() if a.phase=='prepare' else collect(a)
