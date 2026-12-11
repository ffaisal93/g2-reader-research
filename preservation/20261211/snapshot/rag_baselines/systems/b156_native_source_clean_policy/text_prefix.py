"""Collect the unchanged fusion graph's text-reader answer, not an extra solver."""
import argparse,hashlib,json,time,os
from systems.b156_native_source_clean_policy.reserve import HERE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b138_state_aware_cascade.runner import Reader
from systems.b139_shared_prefix_controller.run import context
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['q3','gemma4_e4b']);p.add_argument('--model')
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args()
    pending={split:[r for r in read(HERE/'splits'/split/'generation.jsonl')[a.shard_index::a.num_shards]
                    if not (HERE/'prefix_text'/split/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
             for split in ['fit','calibration']}
    deadline=float(os.environ.get('PREFIX_DEADLINE_UNIX','inf'))
    if not any(pending.values()) or time.time()>=deadline:return
    reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    for split in ['fit','calibration']:
        rows=pending[split]
        out=HERE/'prefix_text'/split/a.family
        for r in rows:
            if time.time()>=deadline:return
            dest=out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
            if dest.exists():continue
            value,_,_=reader.generate('',reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(r['original_chunks'])),None,512,False)
            draft=extract_sections(value['answer'])['Answer']
            atomic(dest,dict(id=r['id'],family=a.family,question=r['question'],source_group_id=r['source_group_id'],
                cascade_split=split,draft=draft,prefix='text',profile='fusion',stratum=r['stratum'],dataset=r['dataset'],
                raw_prefix=value['answer'],generation=value,policy_chunks=r['policy_chunks'],candidate_pages=r['candidate_pages'],
                reference_answers_in_generation=False,future_full_answer_in_generation=False,features_enabled=False,
                existing_reference_graph_text_reader=True))
            print(json.dumps(dict(id=r['id'],family=a.family,split=split,output_tokens=value['output_tokens'],draft_present=bool(draft.strip()))),flush=True)

if __name__=='__main__':main()
