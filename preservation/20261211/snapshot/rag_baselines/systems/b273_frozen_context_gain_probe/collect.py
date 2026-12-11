"""Frozen contextual query features: original sources + actual draft + GROUND."""
import argparse, hashlib, json, os, time
import numpy as np
from systems.b271_cached_refinement_gain_gate.data import HERE as DATA
from systems.b271_cached_refinement_gain_gate.core import score
from systems.b262_cached_visual_selector.smoke import capture
from systems.b156_native_source_clean_policy.native import ROOT, read, atomic
HERE=ROOT/'experiments/b273_frozen_context_gain_probe'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=64);args=p.parse_args();reader=Reader(args.family,args.model)
    for row in read(DATA/'data'/(args.family+'.jsonl'))[args.shard_index::args.num_shards]:
        path=HERE/'features'/row['split']/args.family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json');feature=path.with_suffix('.npz')
        if path.exists():assert feature.exists();continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:return
        value,state=capture(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages']);assert value['answer']==row['draft'],('Frozen source draft changed',row['id'])
        hidden={}
        def hook(module,inputs,output):
            hidden['vector']=output[0,-1].detach().float().cpu().numpy().copy()
        handle=reader.norm.register_forward_hook(hook)
        try:result=score(reader,state,row['question'],row['ground'])
        finally:handle.remove()
        vector=hidden['vector'];assert vector.ndim==1 and np.isfinite(vector).all();path.parent.mkdir(parents=True,exist_ok=True);temp=feature.with_suffix('.tmp')
        with temp.open('wb') as stream:np.savez(stream,hidden=vector)
        temp.replace(feature);atomic(path,dict(result,id=row['id'],family=args.family,split=row['split'],source_group_id=row['source_group_id'],root_generation=value,base_draft_exact=True,student_weight_updates=0,query_hidden_size=int(vector.size),feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest(),future_solver_answer_observed=False,feature_transfer_in_gate_timing=True));del state
        print(json.dumps(dict(id=row['id'],family=args.family,split=row['split'],feature_ready=True)),flush=True)

if __name__=='__main__':main()
