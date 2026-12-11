"""Stop or continue the normal solver generate call after its first token.

No logits are altered. Rejection continues the existing generation/cache;
acceptance returns the already available draft after charging this prefill.
"""
import functools,hashlib,json,time
import numpy as np
from systems.b164_cheap_first_native.train import predict


def gated_generate(reader,system,user,cap,candidate,metadata,bundle,head):
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    kind=head['feature_set'];state={};handles=[]
    if kind=='state':
        def norm_pool(module,args,output):
            if 'hidden' in state:return
            v=(output[0] if isinstance(output,tuple) else output).detach().float()
            state['hidden']=torch.cat([v[:,-1,:],v.mean(1),v[:,-min(256,v.shape[1]):,:].mean(1)],dim=-1).squeeze(0)
        handles.append(reader.norm.register_forward_hook(norm_pool))
    if kind!='metadata':
        def raw_logits(module,args,output):
            if 'entropy' in state:return
            logits=output.logits[0,-1].float()
            state['entropy']=torch.special.entr(torch.log_softmax(logits,dim=-1).exp()).sum()
        handles.append(reader.model.register_forward_hook(raw_logits))
    original=reader.model.generate
    @functools.wraps(original)
    def generate(*args,**kwargs):
        length=kwargs['input_ids'].shape[-1]
        class Decide(StoppingCriteria):
            def __call__(self,input_ids,scores,**extra):
                if 'stop' in state:return state['stop']
                tick=time.perf_counter();meta=np.asarray(list(metadata)+[length],dtype=np.float32)
                parts=[meta]
                if kind!='metadata':parts.insert(0,np.asarray([float(state['entropy'].cpu())],dtype=np.float32))
                if kind=='state':parts.insert(0,state['hidden'].cpu().numpy())
                vector=np.concatenate(parts).astype(np.float64)
                assert np.isfinite(vector).all()
                probability=float(predict(bundle,vector[None])[0])
                accept=bool(candidate.strip() and probability<head['threshold'])
                state.update(probability_continue=probability,accepted=accept,metadata=meta.tolist(),
                    feature_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),gate_cpu_seconds=time.perf_counter()-tick,
                    stop=torch.full((input_ids.shape[0],),accept,dtype=torch.bool,device=input_ids.device))
                return state['stop']
        kwargs['stopping_criteria']=StoppingCriteriaList(list(kwargs.get('stopping_criteria',[]))+[Decide()])
        return original(*args,**kwargs)
    reader.model.generate=generate
    try:value=reader.generate(system,user,cap=cap,features=False)[0]
    finally:
        reader.model.generate=original
        for handle in handles:handle.remove()
    assert 'accepted' in state,'Solver did not execute the gate'
    first_token_or_full=value['answer']
    if state['accepted']:value['answer']=candidate.strip()
    value.update(late_accepted=state['accepted'],probability_continue=state['probability_continue'],
        gate_metadata=state['metadata'],gate_feature_sha256=state['feature_sha256'],gate_cpu_seconds=state['gate_cpu_seconds'],
        solver_input_sha256=hashlib.sha256(json.dumps([system,user],ensure_ascii=False).encode()).hexdigest(),
        feature_set=kind,no_additional_model_forward=True,no_logits_modification=True,
        rejected_prefill_reused=True,first_token_or_full=first_token_or_full,online_teacher=False)
    return value
