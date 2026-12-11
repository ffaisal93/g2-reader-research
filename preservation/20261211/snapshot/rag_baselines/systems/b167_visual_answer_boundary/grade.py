"""Blind primary-quality grading of a small FIT-only formatting ablation."""
import argparse,json,os
from types import SimpleNamespace
import numpy as np
from systems.b167_visual_answer_boundary.run import HERE,SOURCE,ROOT,reserve
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
KEYS=['correct','factually_correct','complete']

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};jobs={};mapping={}
    for family in ['q3','q35','gemma4_e4b']:
        files=list((HERE/'records'/family).glob('*.json'));assert len(files)==32
        for path in files:
            r=json.loads(path.read_text());g=gold[r['id']]
            for arm in ['baseline','answer_first','answer_boundary']:
                answer=r['arms'][arm]['answer'];uid=key(r['id'],answer)
                jobs[uid]=dict(uid=uid,id=r['id'],question=g['question'],draft=answer,reference=g['reference_answer'])
                mapping[family+'::'+arm+'::'+r['id']]=uid
    for uid in jobs:
        prior=ROOT/'experiments/b160_answer_first_pilot/teacher/primary'/(uid+'.json')
        if not prior.exists():prior=SOURCE/'teacher/primary'/(uid+'.json')
        dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if prior.exists() and not dest.exists():os.link(prior,dest)
    write(HERE/'teacher/primary_inputs.jsonl',sorted(jobs.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[])
    atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(fit_only=True,anonymous=True,unique_candidates=len(jobs),format_labels_hidden_from_judge=True))

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        records=[json.loads(p.read_text()) for p in sorted((HERE/'records'/family).glob('*.json'))];arms={}
        scores={}
        for arm in ['baseline','answer_first','answer_boundary']:
            vectors=[]
            for r in records:
                uid=mapping[family+'::'+arm+'::'+r['id']];j=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge']
                vectors.append([int(j[k]) if r['arms'][arm]['answer'].strip() else 0 for k in KEYS])
            scores[arm]=np.asarray(vectors);mean=100*scores[arm].mean(0)
            arms[arm]=dict(strict=float(mean[0]),factual=float(mean[1]),complete=float(mean[2]),average=float(mean.mean()),
                nonempty_answers=sum(bool(r['arms'][arm]['answer'].strip()) for r in records),
                hit_token_cap=sum(r['arms'][arm]['generation']['output_tokens']>=512 for r in records),
                mean_output_tokens=float(np.mean([r['arms'][arm]['generation']['output_tokens'] for r in records])))
        delta=scores['answer_boundary']-scores['baseline']
        costs={}
        for arm in ['baseline','answer_first','answer_boundary']:
            costs[arm]=dict(gpu_seconds=float(np.mean([r['arms'][arm]['generation']['generation_gpu_seconds'] for r in records])),response_seconds=float(np.mean([r['arms'][arm]['response_seconds'] for r in records])))
        stopped_delta=scores['answer_boundary']-scores['answer_first']
        out[family]=dict(n=32,arms=arms,costs=costs,boundary_answer_identity=sum(r['answer_boundary_preserves_full_answer'] for r in records),quality_delta_pp=(100*delta.mean(0)).tolist(),gains=(delta>0).sum(0).tolist(),harms=(delta<0).sum(0).tolist(),
            boundary_vs_completed_metric_gains=(stopped_delta>0).sum(0).tolist(),boundary_vs_completed_metric_harms=(stopped_delta<0).sum(0).tolist(),
            boundary_preserves_completed_per_case_metric_vectors=bool((stopped_delta==0).all()),
            all_matched_warmup_answer_parity=all(all(r['warmup_answer_parity'].values()) for r in records))
    atomic(HERE/'RESULTS.json',dict(models=out,fit_only=True,confirmation_used=False,efficiency_success_demonstrated=False,
        limitation='Small training-only pilot with matched actual GPU intervals. Boundary answers need not equal completed answers; primary grades evaluate each exact answer. This does not establish quality/cost success on the full system or untouched questions.'))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='report':print(json.dumps(report(),indent=2))
    else:
        import systems.b156_native_source_clean_policy.teacher as original
        original.HERE=HERE;original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=a.shard_index,num_shards=a.num_shards,input_tag='',span_preflight=False))
