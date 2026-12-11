"""Stronger cheap controls: direct visual and one-call visual+text reading."""
import argparse,hashlib,json,random,time
from systems.b160_answer_first_pilot.run import ROOT,SOURCE,reserve
from systems.b139_shared_prefix_controller.run import context
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b188_q3_single_call_calibration'
BASE='Answer the question completely using the supplied retrieved document evidence. Include every requested item and preserve names, values, units, and conditions. Do not invent missing information. Return only the concise final answer.'
VISUAL_PRIORITY=BASE+' For chart and table values or row/column/legend bindings, prioritize precise visible evidence. Text may supplement missing prose facts and must not override a clear visual binding.'
BALANCED=BASE+' Use visual and textual evidence as complementary sources. Resolve conflicts using the clearest explicit support for the requested entity and conditions; check chart and table bindings against the image.'
ARMS=['direct_visual_512','joint_global_visual_priority','joint_aligned_visual_priority','joint_global_balanced']


def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args()
    reader=None
    from systems.b156_native_source_clean_policy.native import read
    import os
    for row in read(SOURCE/'splits/calibration/generation.jsonl')[a.shard_index::a.num_shards]:
        if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        order=list(ARMS);random.Random('joint-cheap183'+row['id']).shuffle(order);warm={};values={}
        for phase in ['warm','measured']:
            for arm in order:
                user='Question: '+row['question'];system=VISUAL_PRIORITY
                if arm!='direct_visual_512':
                    chunks=row['policy_chunks'] if arm=='joint_aligned_visual_priority' else row['original_chunks']
                    user+='\n\nRetrieved supporting text chunks:\n'+context(chunks)
                    if arm=='joint_global_balanced':system=BALANCED
                value=reader.generate(system,user,row['candidate_pages'],cap=512)[0]
                (warm if phase=='warm' else values)[arm]=value
        assert all(warm[k]['answer']==v['answer'] for k,v in values.items())
        atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],arms=values,order=order,
            fit_only=False,calibration_only=True,all_warmup_answer_parity=True,all_same_five_retrieved_bitmaps=True,
            max_output_tokens=512,aligned_chunks_use_only_retrieved_visual_document_IDs=True,
            no_gold_document_ID_used=True,confirmation_used=False,scope='Single-call cheap-control development run. Global and visual-source-filtered text are separate input conditions, not interchangeable baselines.'))
        print(json.dumps(dict(family=a.family,id=row['id'],done=True)),flush=True)


if __name__=='__main__':main()
