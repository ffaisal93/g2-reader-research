"""Read-only source features for cheap last-layer repair and fair ablations.

No QA generations, weight changes, online references or actor-origin labels.
The base source prefix is reused for each distinct actually observed proposal.
"""
import argparse,hashlib,json,os,time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC
from systems.b292_trained_source_critic.core import score
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context
HERE=ROOT/'experiments/b297_expert_readout_repair'
ACTUAL=ROOT/'experiments/b296_actual_expert_training'
FUSION=ROOT/'experiments/b294_matched_fusion_control'
CONTROL=ROOT/'experiments/b288_full_reference_controls'

def prepare():
    counts={}
    for family in ['q3','q35','gemma4_e4b']:
        out=[]
        for row in read(CRITIC/'data'/(family+'.jsonl')):
            stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
            if row['split']=='fit':
                p=ACTUAL/'records'/family/stem
                if not p.exists():continue
                v=json.loads(p.read_text())
                if not v.get('complete'):continue
                answers=v['answers'];assert answers['joint']==row['answers']['joint'] and answers['text']==row['answers']['text']
            else:
                p=FUSION/'records'/family/stem
                if not p.exists():continue
                v=json.loads(p.read_text())
                if not v.get('complete'):continue
                r=json.loads((CONTROL/'records'/family/stem).read_text());answers=dict(row['answers'],refined=r['answer'],fusion=v['answer'])
            out.append(dict(id=row['id'],question=row['question'],split=row['split'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],answers=answers,curriculum=row['curriculum'],stratum=row['stratum'],source_group_id=row['source_group_id']))
        write(HERE/'inputs'/(family+'.jsonl'),out);counts[family]={s:sum(r['split']==s for r in out) for s in ['fit','validation']}
    atomic(HERE/'INPUT_STATUS.json',dict(ready=counts,expected_fit=235,expected_validation=128,no_refs_or_quality_targets_in_feature_inputs=True,no_qa_or_weight_updates=True));print(json.dumps(counts))

def collect(a):
    from systems.b138_state_aware_cascade.runner import Reader
    rows=read(HERE/'inputs'/(a.family+'.jsonl'))
    assert len(rows)==363 and sum(r['split']=='fit' for r in rows)==235 and sum(r['split']=='validation' for r in rows)==128, 'Freeze the complete expert-input manifest before GPU collection; do not shift shard ownership as new answers arrive.'
    rows=rows[a.shard_index::a.num_shards]
    folder=CRITIC/'training'/a.family;head_sha=hashlib.sha256((folder/'quality_head.pt').read_bytes()).hexdigest();adapter_sha=hashlib.sha256((folder/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    reader=None
    for row in rows:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'features'/a.family/(stem+'.json')
        identity=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
        if dest.exists():
            old=json.loads(dest.read_text());assert old['input_sha256']==identity and old['adapter_sha256']==adapter_sha and old['head_sha256']==head_sha;continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        if reader is None:
            reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();model.requires_grad_(False);head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.eval().requires_grad_(False)
        with model.disable_adapter():_,state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
        texts=[];indices={}
        for arm in ['joint','text','refined','fusion']:
            text=row['answers'][arm]
            if text not in texts:texts.append(text)
            indices[arm]=texts.index(text)
        hidden={};adapted=[];frozen=[];probabilities=[];base_probs=[]
        def hook(module,inputs):hidden['value']=inputs[0].detach().float().cpu().numpy().copy()
        handle=head.register_forward_pre_hook(hook)
        try:
            for text in texts:
                v=score(reader,head,state,row['question'],text);adapted.append(hidden['value']);probabilities.append(v['quality_probabilities'])
                with model.disable_adapter():v=score(reader,head,state,row['question'],text)
                frozen.append(hidden['value']);base_probs.append(v['quality_probabilities'])
        finally:handle.remove();del state
        # This copy is offline feature collection, not a serving-cost result.
        adapted=np.asarray(adapted);frozen=np.asarray(frozen);assert adapted.ndim==2 and frozen.shape==adapted.shape and np.isfinite(adapted).all() and np.isfinite(frozen).all()
        checks={}
        if row['split']=='validation':
            old=json.loads((CRITIC/'evaluation'/a.family/(stem+'.json')).read_text())
            for arm in ['joint','text','refined']:
                i=indices[arm]
                checks[arm+'_adapted']=max(abs(x-y) for x,y in zip(probabilities[i],old['scores'][arm]['quality_probabilities']))<1e-5
                checks[arm+'_base']=max(abs(x-y) for x,y in zip(base_probs[i],old['trained_head_without_adapter_ablation'][arm]['quality_probabilities']))<1e-5
            assert all(checks.values()),checks
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,adapted=adapted,frozen=frozen)
        dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'))
        atomic(dest,dict(id=row['id'],family=a.family,split=row['split'],input_sha256=identity,adapter_sha256=adapter_sha,head_sha256=head_sha,unique_answers=texts,arm_indices=indices,old_probabilities=probabilities,old_head_without_adapter_probabilities=base_probs,checks=checks,feature_file_sha256=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest(),all_weights_frozen=True,no_new_qa_generation=True,not_serving_cost=True));print(json.dumps(dict(id=row['id'],family=a.family,features=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
