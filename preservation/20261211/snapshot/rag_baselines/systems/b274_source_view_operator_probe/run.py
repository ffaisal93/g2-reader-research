"""FIT-only ablation: priority instruction, then image input, one change at a time."""
import argparse, hashlib, json, time
from systems.b269_teacher_correction_coverage.run import HERE as COHORT
from systems.b156_native_source_clean_policy.native import ROOT, read, write, atomic
HERE=ROOT/'experiments/b274_source_view_operator_probe'
FAMILIES=['q3','q35','gemma4_e4b']

def prepare():
    rows=read(COHORT/'INPUTS.jsonl');assert len(rows)==64
    write(HERE/'INPUTS.jsonl',rows)
    atomic(HERE/'PROTOCOL.json',dict(questions=64,source='Same64 FIT questions from B269;32 human prose and32 public synthetic figure/table questions,64 source papers.',selection_bias='At least one Qwen joint draft fails a FIT metric. This is a complementary-action diagnostic, not an unbiased model benchmark.',models=FAMILIES,arms=dict(joint_visual_priority='Existing joint image/text reader with visual-priority suffix.',joint_neutral='Identical images, text and base instruction; remove visual-priority suffix only.',text_neutral='Same base instruction and same textual passages as joint_neutral; remove images only.'),same_sources_and_cap512=True,thinking=False,no_reference_or_gold_metadata_in_reader_prompts=True,no_student_weight_updates=True,no_evaluation_records=True,question='Do alternative source views provide actual complementary correct answers? Measure this before fitting a router over them.',primary='Unchanged reference-based three-metric grader; exact canonical answer reuse only.',no_serving_cost_or_policy_success_claim=True))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE, VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    reader=Reader(args.family,args.model)
    for r in read(HERE/'INPUTS.jsonl')[args.shard_index::args.num_shards]:
        if time.time()>float(__import__('os').environ.get('SLURM_JOB_END_TIME','inf'))-80:return
        for arm in ['joint_visual_priority','joint_neutral','text_neutral']:
            if arm=='joint_visual_priority' and args.family!='gemma4_e4b':continue
            dest=HERE/'records'/args.family/arm/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
            if dest.exists():continue
            system=VISUAL_PRIORITY if arm=='joint_visual_priority' else BASE
            pages=None if arm=='text_neutral' else r['candidate_pages']
            user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
            value=reader.generate(system,user,pages,cap=512)[0]
            atomic(dest,dict(id=r['id'],family=args.family,arm=arm,generation=value,fit_only=True,reference_used=False,same_raw_text_chunks=True,cold_generation_time_not_serving_benchmark=True));print(json.dumps(dict(id=r['id'],family=args.family,arm=arm,complete=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();collect(args) if args.phase=='collect' else prepare()
