"""Scores only; answers selected from the unchanged actually generated bank."""
import argparse, hashlib
from peft import PeftModel
from systems.b271_cached_refinement_gain_gate.data import HERE
from systems.b271_cached_refinement_gain_gate.core import score
from systems.b262_cached_visual_selector.smoke import capture
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=64);args=p.parse_args();reader=Reader(args.family,args.model);model=PeftModel.from_pretrained(reader.model,str(HERE/'training'/args.family/'adapter'),is_trainable=False);model.eval()
    for row in [r for r in read(HERE/'data'/(args.family+'.jsonl')) if r['split']=='calibration'][args.shard_index::args.num_shards]:
        paths={mode:HERE/'calibration'/args.family/mode/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json') for mode in ['public','trained']}
        if all(path.exists() for path in paths.values()):continue
        with model.disable_adapter():value,state=capture(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
        assert value['answer']==row['draft'],('Original draft changed',row['id'])
        for mode,path in paths.items():
            if path.exists():continue
            if mode=='public':
                with model.disable_adapter():result=score(reader,state,row['question'],row['ground'])
            else:result=score(reader,state,row['question'],row['ground'])
            atomic(path,dict(result,id=row['id'],family=args.family,mode=mode,base_draft_exact=True,root_generation=value,not_actual_full_serving_cost=True));print(str(dict(id=row['id'],family=args.family,mode=mode,complete=True)),flush=True)
        del state

if __name__=='__main__':main()
