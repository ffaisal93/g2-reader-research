"""Frozen, source-conditioned candidate representations in both orders."""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b279_order_balanced_source_selector.data import HERE as DATA
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b276_unanchored_cached_choice.run import score,HERE as CONTROL
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b280_antisymmetric_source_probe'

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();reader=Reader(args.family,args.model);layers=reader.model.model.language_model.layers;modules={'middle':layers[len(layers)//2-1],'late':layers[3*len(layers)//4-1],'final':reader.norm}
    for r in read(DATA/'data'/(args.family+'.jsonl'))[args.shard_index::args.num_shards]:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/args.family/name;feature=dest.with_suffix('.npz')
        if dest.exists():assert feature.exists();continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-30:return
        _,prefix=prefix_only(reader,BASE,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages']);hidden={};handles=[]
        def hook(tag):
            def capture(module,inputs,output):
                value=output[0] if isinstance(output,tuple) else output;assert value.ndim==3;hidden[tag]=value[0,-1].detach().float().cpu().numpy().copy()
            return capture
        for tag,module in modules.items():handles.append(module.register_forward_hook(hook(tag)))
        vectors={k:[] for k in modules};scores={}
        try:
            for order,first,second in [('joint_first','joint','text'),('text_first','text','joint')]:
                scores[order]=score(reader,prefix,r['question'],r['answers'][first],r['answers'][second])
                for tag in modules:vectors[tag].append(hidden[tag])
        finally:
            for handle in handles:handle.remove()
        if r['native']:
            old=json.loads((CONTROL/'records'/args.family/name).read_text());assert scores['joint_first']['ab_logits']==old['decisions']['source_only']['joint_first']['ab_logits'],'Frozen query features changed original AB logits'
        arrays={k:np.stack(v) for k,v in vectors.items()};assert all(np.isfinite(v).all() for v in arrays.values());dest.parent.mkdir(parents=True,exist_ok=True);temp=feature.with_suffix('.tmp')
        with temp.open('wb') as stream:np.savez(stream,**arrays)
        temp.replace(feature);atomic(dest,dict(id=r['id'],family=args.family,split=r['split'],native=r['native'],scores=scores,feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest(),dimensions={k:int(v.shape[1]) for k,v in arrays.items()},native_control_exact=r['native'],no_new_answers_or_weight_updates=True,query_timing_includes_hidden_transfer=True));del prefix
        print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':main()
