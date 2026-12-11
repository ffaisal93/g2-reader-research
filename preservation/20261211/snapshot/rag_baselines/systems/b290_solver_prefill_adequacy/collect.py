"""Inspect an already-required solver prefill; no extra critique prompt/call.

Initial native Qwen mechanics/representation pilot only. Same frozen solver
instruction and inputs. Current draft adequacy, not unseen correction gain.
"""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b290_solver_prefill_adequacy'
BANK=ROOT/'experiments/b194_joint_reuse_value'

def prepare():
    splits={r['id']:r['split'] for r in read(ROOT/'experiments/b287_adequacy_cascade/SPLIT.jsonl')};rows=[dict(r,head_split=splits[r['id']]) for r in read(ROOT/'experiments/b286_representative_training_actors/INPUTS.jsonl') if r['curriculum']=='native_fit' and splits[r['id']]!='purged_source_overlap'];write(HERE/'INPUTS.jsonl',rows);atomic(HERE/'PROTOCOL.json',dict(train=sum(r['head_split']=='fit' for r in rows),validation=sum(r['head_split']=='validation' for r in rows),no_eval_records=True,same_frozen_solver_prompt=True,no_future_solver_output_in_features=True,target='Observed original joint draft already correct, factual and complete; primary labels only in this initial screen. Source audits required.',online_hypothesis='At the first forward of the already-required preserving solver, use its prefill hidden state to decide whether to return the existing draft or continue ordinary solver decoding. No additional critique generation or image encoding. Actual stopping and cost still unverified.',mechanics='For8 metadata-selected cases per reader, compare cap1 prefill vector to the first prefill of unchanged512-token generation and assert full answer byte identity against cached reference.'))

def collect(args):
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b139_shared_prefix_controller.run import BASE_SYSTEM
    rows=read(HERE/'INPUTS.jsonl');technical=set(r['id'] for r in sorted(rows,key=lambda r:hashlib.sha256(('prefill290'+r['id']).encode()).hexdigest())[:8]);reader=None
    for r in rows[args.shard_index::args.num_shards]:
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-45:return
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/args.family/name
        if dest.exists():continue
        v=json.loads((BANK/'states/fit'/args.family/name).read_text());user='Original question:\n'+r['question']+'\n\nDirect answer draft from images and supporting text:\n'+v['joint_answer']+'\n\nGrounded visual evidence note:\n'+v['stages']['ground']['answer']
        if reader is None:reader=Reader(args.family,args.model)
        def call(cap):
            state={}
            def hook(module,inputs,output):
                if not state:state['hidden']=output[0,-1].detach().float().cpu().numpy().copy()
            handle=reader.norm.register_forward_hook(hook)
            try:g=reader.generate(BASE_SYSTEM,user,cap=cap)[0]
            finally:handle.remove()
            return g,state['hidden']
        g,h=call(1);check=None
        if r['id'] in technical:
            full,hfull=call(512);assert np.array_equal(h,hfull),'Solver cap changed its prefill representation';assert full['answer']==v['stages']['solve']['answer'],'Unchanged solver output differs from cache';check=dict(first_prefill_bit_exact=True,full_solver_answer_byte_exact=True)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,hidden=h)
        dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'));atomic(dest,dict(id=r['id'],family=args.family,split=r['head_split'],prefill_generation=g,technical=check,hidden_size=int(h.size),same_solver_inputs=True,no_new_qa_answer_used_by_head=True));print(json.dumps(dict(family=args.family,id=r['id'],ready=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
