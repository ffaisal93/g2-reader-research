"""Actual frozen-reader outcomes on auxiliary human TRAIN charts.

Correct/incorrect candidate contrasts alone do not reveal each reader's real
failure distribution. Generate its actual visual, text and joint answers. This
known-chart curriculum is not a retrieval benchmark or a fresh evaluation.
"""
import argparse,hashlib,json,os,random,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
SOURCE=ROOT/'experiments/b270_human_chart_training'
HERE=ROOT/'experiments/b283_human_chart_expert_rollouts'
FAMILIES=['q3','q35','gemma4_e4b']

def prepare():
    rows=read(SOURCE/'splits/fit/generation.jsonl');assert len(rows)==128 and all(len(r['candidate_pages'])==1 for r in rows);write(HERE/'INPUTS.jsonl',rows);write(HERE/'DIAGNOSTIC.jsonl',read(SOURCE/'splits/fit/diagnostic.jsonl'))
    atomic(HERE/'PROTOCOL.json',dict(questions=128,official_human_train_only=True,models=FAMILIES,arms=['visual','text','joint'],same_base_instruction=True,cap512=True,thinking=False,known_source_chart_no_retrieval=True,actual_ocr_text_only_no_underlying_csv_or_reference_in_model_inputs=True,purpose='Expand actual expert-outcome coverage on real human chart questions. Existing counterfactual scalar contrasts do not by themselves teach which deployed reader fails.',no_weight_updates_during_rollout=True,not_an_evaluation_or_quality_win_claim=True,prior_image_overlap_audit=str(SOURCE/'PIXEL_OVERLAP_AUDIT.json')))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    assigned=read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards];pending=[]
    for r in assigned:
        p=HERE/'records'/args.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if not p.exists() or not json.loads(p.read_text()).get('complete'):pending.append(r)
    if not pending:return
    reader=Reader(args.family,args.model)
    for r in pending:
        path=HERE/'records'/args.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');value=json.loads(path.read_text()) if path.exists() else dict(id=r['id'],family=args.family,source_group_id=r['source_group_id'],arms={},complete=False)
        order=['visual','text','joint'];random.Random('chart-experts283'+r['id']).shuffle(order)
        for arm in order:
            if arm in value['arms']:continue
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-20:return
            user='Question: '+r['question']
            if arm!='visual':user+='\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
            value['arms'][arm]=reader.generate(BASE,user,None if arm=='text' else r['candidate_pages'],cap=512)[0];atomic(path,value)
        value.update(complete=True,arm_order=order,no_reference_seen=True,no_underlying_table_seen=True,not_a_warm_cost_benchmark=True);atomic(path,value);print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();collect(args) if args.phase=='collect' else prepare()
