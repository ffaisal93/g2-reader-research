"""Same cheap-reader/value-head/optional-continuation procedure for both families."""
import hashlib,time
import numpy as np
from systems.b191_joint_first_value.runtime import Pair
from systems.b191_joint_first_value.collect import metadata
from systems.b201_decision_value.train import predict
from systems.b190_budget512_confirmation.runtime import execute as legacy
from systems.b194_joint_reuse_value.runtime import refine,parallel_full
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context

def execute(pair,row,index,mode):
    tick=time.perf_counter();backend=pair.config['backend']
    if mode=='always_full' and backend=='legacy':return legacy(pair,dict(profile=pair.config['full_profile']),row,index,'always_reference')
    from systems.b156_native_source_clean_policy.native import retrieve_chunks
    chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']})
    assert chunks==row['original_chunks'] and scoped==row['policy_chunks']
    observed=dict(row,original_chunks=chunks,policy_chunks=scoped);trace=[]
    user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(scoped)
    full=None;go=mode=='always_full';score=None;digest=None;head_seconds=0.
    if mode=='always_full':joint,full=parallel_full(pair,row,user,trace)
    else:
        pair.send(0,VISUAL_PRIORITY,user,row['candidate_pages'],512,features=mode=='adaptive');joint,h,u=pair.recv(0,'joint',trace)
    if mode=='adaptive':
        start=time.perf_counter();m=metadata(observed,joint,trace[-1]);kind=pair.config['kind'];x=np.concatenate([np.asarray(u,dtype=np.float32),m[:10] if kind=='uncertainty' else m]).astype(float)
        score=float(predict(pair.bundle,x[None])[0].mean());digest=hashlib.sha256(x.tobytes()).hexdigest();go=not joint.strip() or score>pair.config['threshold'];head_seconds=time.perf_counter()-start
        if go:
            if backend=='reuse':full=refine(pair,row,joint,trace)
            else:
                v=legacy(pair,dict(profile=pair.config['full_profile']),row,index,'always_reference');full=v['answer'];trace.extend(v['trace'])
    elif mode not in ['always_full','always_joint']:raise ValueError(mode)
    selected=full if full and full.strip() else joint
    return dict(answer=selected.strip(),joint_answer=joint,full_answer=full,continued=go,value_score=score,feature_sha256=digest,
        gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),response_seconds=time.perf_counter()-tick,
        trace=trace,calls_started=len(trace),classification_model_forwards=0,head_cpu_seconds=head_seconds,
        full_empty_guard=bool(go and not full),online_teacher=False,two_resident_replicas_for_all_methods=True,
        live_scoped_and_global_retrieval_included=True,all_max_new_tokens_at_most512=True,backend=backend,
        full_profile_selected_on_calibration_only=True,unconditional_reuse_control_keeps_parallel_work=mode=='always_full' and backend=='reuse')
