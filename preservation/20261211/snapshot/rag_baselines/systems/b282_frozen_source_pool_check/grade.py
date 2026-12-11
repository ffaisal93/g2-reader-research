"""Frozen reference-only grader; exact answer reuse, no policy fitting."""
import argparse,hashlib,importlib.util,json,os
from types import SimpleNamespace
import numpy as np
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
HERE=ROOT/'experiments/b282_frozen_source_pool_check'
BANK=ROOT/'experiments/b194_joint_reuse_value'
FAMILIES=['q3','q35','gemma4_e4b']
from systems.b138_state_aware_cascade.canonical import key
from systems.b156_native_source_clean_policy.native import read,write,atomic

def prepare():
    gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={}
    for family in FAMILIES:
        values=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];assert len(values)==128 and all(v['complete'] for v in values)
        for value in values:
            r=gold[value['id']];texts=dict(joint=value['stages']['joint']['answer'],text=value['stages']['text']['answer'],priority=value['priority_answer'],full=value['full_answer'],policy=value['policy_answer'])
            for arm,text in texts.items():
                uid=key(r['question_id'],text);mapping[family+'::'+arm+'::'+r['question_id']]=uid;requests[uid]=dict(uid=uid,id=r['question_id'],question=r['question'],draft=text,reference=r['reference_answer'])
    spec=importlib.util.spec_from_file_location('cache_identity_judge282',HERE.parents[1]/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');judge_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(judge_module)
    reuse=0;metadata_mismatch=0
    for uid in requests:
        old=BANK/'teacher/primary'/(uid+'.json');dest=HERE/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if old.exists() and not dest.exists():
            r=requests[uid];v=json.loads(old.read_text());prompt='Candidate type: final_answer\nQuestion: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate:\n'+r['draft'];expected=hashlib.sha256((judge_module.SYSTEM+prompt).encode()).hexdigest()
            if v.get('prompt_sha256')==expected or not r['draft'].strip() and v.get('deterministic_empty'):os.link(old,dest);reuse+=1
            else:metadata_mismatch+=1
    write(HERE/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'teacher/support_inputs.jsonl',[]);atomic(HERE/'teacher/MAP.json',mapping);atomic(HERE/'teacher/PREPARATION.json',dict(unique=len(requests),exact_prior_answer_reuse=reuse,cache_metadata_mismatches_not_reused=metadata_mismatch,same_primary_rubric=True,no_threshold_or_weight_updates=True))

def judge(args):
    import systems.b156_native_source_clean_policy.teacher as original
    original.HERE=HERE;original.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=args.shard_index,num_shards=args.num_shards,input_tag='',span_preflight=False))
    # Separate TRAIN annotations after this shard's policy grades are complete.
    # A stateless frozen judge is shared; no calibration label enters TRAIN data.
    from systems.b283_human_chart_expert_rollouts.grade import stream_warm
    stream_warm(args)

def report():
    mapping=json.loads((HERE/'teacher/MAP.json').read_text());rows=read(HERE/'INPUTS.jsonl');result={};keys=['correct','factually_correct','complete']
    for family in FAMILIES:
        arrays={arm:np.asarray([[int(json.loads((HERE/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in keys] for r in rows]) for arm in ['joint','text','priority','full','policy']};policy=arrays['policy'];result[family]=dict(n=128,percent={a:(100*v.mean(0)).tolist() for a,v in arrays.items()},avg3={a:float(100*v.mean()) for a,v in arrays.items()},repairs_vs_full=((policy-arrays['full'])>0).sum(0).tolist(),harms_vs_full=((policy-arrays['full'])<0).sum(0).tolist(),by_stratum={s:{a:(100*v[np.asarray([r['stratum']==s for r in rows])].mean(0)).tolist() for a,v in arrays.items()} for s in sorted({r['stratum'] for r in rows})},policy_config=json.loads((HERE/'deployment'/(family+'.json')).read_text()))
    atomic(HERE/'RESULTS.json',dict(models=result,previously_reused_calibration_source_pool=True,policy_frozen_before_new_reader_outputs=True,no_new_weights_or_thresholds_fit=True,no_actual_serving_or_fresh_confirmation_claim=True,original_primary_metric_labels_unchanged=True))
    lines=['# Frozen controller: larger source-pool development check','','128 native calibration questions per checkpoint, with source documents disjoint from fitting, including retrieved distractors. This pool has prior development studies and is not fresh confirmation. The controller and readouts were frozen before these new reader outputs. No parameters or thresholds were fitted here. Cold/control-collection times do not establish serving savings.','']
    for f,r in result.items():
        lines+=['## '+f,'','| System | Strict correctness | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
        for a in sorted(r['percent'],key=lambda a:r['avg3'][a]):lines.append('| '+a+' | '+' | '.join(f'{x:.2f}%' for x in r['percent'][a])+f" | {r['avg3'][a]:.2f}% |")
        lines.append('')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);args=p.parse_args();judge(args) if args.phase=='judge' else globals()[args.phase]()
