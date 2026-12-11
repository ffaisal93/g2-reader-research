"""One cheap, source-checked fusion option, calibrated on training/dev only."""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b320_cheap_fusion_option'
SYSTEM='Answer the original question using the retrieved source passages and the two provisional answers. Neither provisional answer has automatic priority. Keep supported information, resolve disagreements against the sources, and cover every requested part. Do not invent a missing fact or an unresolved disputed value. Return only the final answer, without commentary about the candidates.'
def prepare():
    split=json.loads((ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json').read_text());gold={r['question_id']:r for folder in ['b286_representative_training_actors','b298_expanded_source_calibration'] for r in read(ROOT/'experiments'/folder/'DIAGNOSTIC.jsonl')};ids=None
    for f in ['q3','q35','gemma4_e4b']:
        rows=[r for r in read(ROOT/'experiments/b297_expert_readout_repair/inputs'/(f+'.jsonl')) if r['id'] in split['selection_ids']]+read(ROOT/'experiments/b298_expanded_source_calibration/inputs'/(f+'.jsonl'));assert len(rows)==134 and not {r['id'] for r in rows}&set(split['check_ids']);assert all(gold[r['id']]['question']==r['question'] for r in rows);write(HERE/'inputs'/(f+'.jsonl'),rows)
        current={r['id'] for r in rows}
        if ids is None:ids=current
        else:assert current==ids
    write(HERE/'DIAGNOSTIC.jsonl',[gold[q] for q in sorted(ids)])
    atomic(HERE/'PROTOCOL.json',dict(questions=134,public_train_dev_calibration_only=True,old_check_and_B318_not_generated_or_fitted=True,one_change='After J/T, optionally generate one balanced text-only final answer from the actual J/T proposals plus the same raw retrieved chunks. Source-score it with the existing frozen verifier before optionally planning.',same_source_adapter_ranker_absolute_head_as_B313=True,no_new_weights=True,no_teacher_online=True,generation_cap=512,system=SYSTEM,predeclared_policy='Two adequacy thresholds: if current J/T adequacy < tau_f, generate cheap fusion and source-rank observed answers; if selected answer adequacy < tau_r, execute SEARCH/LOCATE/GROUND/SOLVE and source-rank observed answers. Tau_f=0 disables the new option.',selection='CAL only: preserve each of the three B313 CAL counts, reach strongest fixed strict correctness and Avg3 (including the new fixed cheap-fusion actor), and generated tokens <= always planning. Then maximize strict, then Avg3, then minimize tokens. No CHECK or B318 choice.',not_a_new_clean_test=True,no_full_collection_until_calibration_signal=True))
    print('Prepared134 CAL questions per family, no evaluation outputs requested.')
def collect(a):
    import torch
    from peft import PeftModel
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b278_pointwise_source_choice.run import prefix_only
    from systems.b292_trained_source_critic.core import forward
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    rows=read(HERE/'inputs'/(a.family+'.jsonl'))[a.shard_index::a.num_shards];reader=None
    for r in rows:
        stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json');identity=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();v=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,input_sha256=identity,complete=False)
        assert v['input_sha256']==identity
        if v['complete']:continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        if reader is None:
            config=json.loads((ROOT/'experiments/b317_shared_adaptive_serving/frozen'/(a.family+'.json')).read_text());assert config['feature']=='adapted';reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,config['adapter'],is_trainable=False).eval();model.requires_grad_(False);weights=torch.load(config['absolute_head'],map_location='cuda',weights_only=True);head=torch.nn.Linear(weights['weight'].shape[1],3,device='cuda',dtype=weights['weight'].dtype);head.load_state_dict(weights);head.eval().requires_grad_(False)
            for key,sha,tail in [('adapter','adapter_sha256','adapter_model.safetensors'),('absolute_head','absolute_sha256',None),('ranking_head','ranking_sha256',None)]:
                from pathlib import Path
                p=Path(config[key]);p=p/tail if tail else p;assert hashlib.sha256(p.read_bytes()).hexdigest()==config[sha]
        if 'generation' not in v:
            user='Original question:\n'+r['question']+'\n\nProvisional joint image/text answer:\n'+r['answers']['joint']+'\n\nProvisional textual answer:\n'+r['answers']['text']+'\n\nRetrieved source passages:\n'+context(r['policy_chunks'])
            with model.disable_adapter():v['generation']=reader.generate(SYSTEM,user,cap=512)[0]
            atomic(dest,v)
        oldmeta=json.loads((ROOT/'experiments/b309_all_expert_source_critic/features'/a.family/(stem+'.json')).read_text());old=np.load(ROOT/'experiments/b309_all_expert_source_critic/features'/a.family/(stem+'.npz'))['adapted'];proposal=v['generation']['answer'];captured={}
        def hook(module,args):captured['h']=args[0].detach().float().cpu().numpy().copy()
        handle=head.register_forward_pre_hook(hook)
        try:
            with model.disable_adapter():_,state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages'])
            with torch.inference_mode():forward(reader,head,state,r['question'],r['answers']['joint'])
            assert np.array_equal(captured['h'],old[oldmeta['arm_indices']['joint']]),'Source-prefix/query parity failed'
            if proposal in oldmeta['unique_answers']:h=old[oldmeta['unique_answers'].index(proposal)];v['exact_existing_answer_feature_reused']=True
            else:
                with torch.inference_mode():forward(reader,head,state,r['question'],proposal)
                h=captured['h']
        finally:handle.remove();del state
        assert np.isfinite(h).all();dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,hidden=h)
        dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'));v.update(answer=proposal,complete=True,base_source_feature_parity=True,feature_sha256=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest(),frozen_config=config,no_reference_seen_by_generation=True,no_new_weights=True);atomic(dest,v);print(json.dumps(dict(id=r['id'],family=a.family,complete=True)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
