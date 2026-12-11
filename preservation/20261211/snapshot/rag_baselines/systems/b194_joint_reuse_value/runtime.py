"""Actual joint draft reused on continuation; no duplicated reader branches."""
import hashlib,time
import numpy as np
from multiprocessing.connection import wait
from systems.b191_joint_first_value.runtime import Pair
from systems.b191_joint_first_value.collect import metadata
from systems.b194_joint_reuse_value.train import predict
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer

def refine(pair,row,draft,trace):
    q=row['question']
    pair.send(1,PROMPTS['search'],'Original question: '+q,cap=160);search=pair.recv(1,'reuse_search',trace)[0]
    pair.send(1,PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+search,row['candidate_pages'],192);locate=pair.recv(1,'reuse_locate',trace)[0]
    ids=parse_page_ids(locate,[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
    pair.send(1,PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);ground=pair.recv(1,'reuse_ground',trace)[0]
    pair.send(0,BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+ground,cap=512)
    raw=pair.recv(0,'reuse_solve',trace)[0];return answer(raw)

def parallel_full(pair,row,user,trace):
    """The strong unconditional control overlaps all independent work."""
    q=row['question'];done={};running={0:'joint',1:'reuse_search'}
    pair.send(0,VISUAL_PRIORITY,user,row['candidate_pages'],512)
    pair.send(1,PROMPTS['search'],'Original question: '+q,cap=160)
    while 'joint' not in done or 'reuse_ground' not in done:
        ready=wait([pair.conns[a] for a in running])
        for actor in list(running):
            if pair.conns[actor] not in ready:continue
            stage=running.pop(actor);done[stage]=pair.recv(actor,stage,trace)[0]
            if stage=='reuse_search':
                pair.send(1,PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+done[stage],row['candidate_pages'],192);running[1]='reuse_locate'
            elif stage=='reuse_locate':
                ids=parse_page_ids(done[stage],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
                pair.send(1,PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);running[1]='reuse_ground'
    pair.send(0,BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+done['joint']+'\n\nGrounded visual evidence note:\n'+done['reuse_ground'],cap=512)
    raw=pair.recv(0,'reuse_solve',trace)[0];return done['joint'],answer(raw)

def execute(pair,row,index,mode):
    from systems.b156_native_source_clean_policy.native import retrieve_chunks
    tick=time.perf_counter();chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']})
    assert chunks==row['original_chunks'] and scoped==row['policy_chunks']
    observed=dict(row,original_chunks=chunks,policy_chunks=scoped);trace=[]
    user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(scoped)
    go=mode=='always_full';score=None;digest=None;head_seconds=0.;refined=None
    if mode=='always_full':joint,refined=parallel_full(pair,row,user,trace)
    else:
        pair.send(0,VISUAL_PRIORITY,user,row['candidate_pages'],512,features=mode=='adaptive')
        joint,h,u=pair.recv(0,'joint',trace)
    if mode=='adaptive':
        start=time.perf_counter();meta=metadata(observed,joint,trace[-1]);kind=pair.config['kind'];tail=np.concatenate([np.asarray(u,dtype=np.float32),meta[:10] if kind=='uncertainty' else meta]);x=np.concatenate([h,tail]) if kind=='state' else tail;x=x.astype(float)
        score=float(predict(pair.bundle,x[None])[0].mean());digest=hashlib.sha256(x.tobytes()).hexdigest();go=not joint.strip() or score>pair.config['threshold'];head_seconds=time.perf_counter()-start
    elif mode not in ['always_joint','always_full']:raise ValueError(mode)
    if go and mode!='always_full':refined=refine(pair,row,joint,trace)
    selected=refined if refined and refined.strip() else joint
    return dict(answer=selected.strip(),joint_answer=joint,full_answer=refined,continued=go,value_score=score,feature_sha256=digest,
        gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),response_seconds=time.perf_counter()-tick,
        trace=trace,calls_started=len(trace),classification_model_forwards=0,head_cpu_seconds=head_seconds,full_empty_guard=bool(go and not refined),
        online_teacher=False,two_resident_replicas_for_all_methods=True,live_scoped_and_global_retrieval_included=True,all_max_new_tokens_at_most512=True,
        draft_reused_without_another_direct_or_textual_reader=True,refinement_roles='SEARCH -> LOCATE -> visual GROUND -> preserving SOLVE',unconditional_reference_preserves_parallel_draft_and_planning=mode=='always_full')
