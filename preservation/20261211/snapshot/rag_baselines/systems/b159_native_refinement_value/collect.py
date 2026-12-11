"""Native FIT counterfactuals; reuse cached roots, never read references."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from systems.b156_native_source_clean_policy.reserve import ROOT,HERE as SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b138_state_aware_cascade.runner import Reader
from systems.b156_native_source_clean_policy.train import encoded,probability
from systems.b139_shared_prefix_controller.run import (bm,context,PROMPTS,TEXT_SYSTEM,SOLVER,parse_page_ids,
    extract_sections,combine_prompt,final_answer,answer)

HERE=ROOT/'experiments/b159_native_refinement_value'
FORMAT='frozen_reader_source_state_plus_observable_retrieval_v1'

def observable_tail(row,prefix,generation,draft,probe):
    visual=[p['document_id'] for p in row['candidate_pages']];text=[c['document_id'] for c in row['original_chunks']]
    vs,ts=set(visual),set(text)
    return np.asarray([probe['logit_margin'],probe['AB_mass'],probe['input_tokens'],
        generation['input_tokens'],generation['output_tokens'],generation['max_tokens'],len(draft),
        *[float(prefix==p) for p in ['direct','visual','text']],len(vs),len(ts),
        len(vs&ts)/max(1,len(vs|ts)),float(visual[0]==text[0])],dtype=np.float32)

def vector_forward(reader,row,root,generation,draft):
    """Identical source-state computation for offline fitting and online checks."""
    uid=root+'::'+row['id'];chunks=row['original_chunks'] if root=='text' else row['policy_chunks']
    state={}
    def hook(module,args,output):
        value=output[0] if isinstance(output,tuple) else output
        state['last']=value[:,-1,:].detach().float().cpu().numpy().reshape(-1)
    h=reader.norm.register_forward_hook(hook)
    actual=dict(id=uid,question=row['question'],draft=draft,policy_chunks=chunks)
    try:probe=probability(reader,encoded(reader,actual))
    finally:h.remove()
    vector=np.concatenate([state['last'],observable_tail(row,root,generation,draft,probe)])
    assert np.isfinite(vector).all()
    return vector,probe,hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()

def feature(reader,row,old,split):
    root=old['prefix'];uid=root+'::'+row['id'];stem=hashlib.sha256(uid.encode()).hexdigest()
    folder=HERE/'features'/split/old['family'];dest=folder/(stem+'.json')
    if dest.exists():return
    meta=dict(id=uid,question_id=row['id'],family=old['family'],prefix=root,source_group_id=row['source_group_id'],
        split=split,format=FORMAT,eligible=bool(old['draft'].strip()),no_reference_or_continuation_in_forward=True)
    if not old['draft'].strip():atomic(dest,meta);return
    vector,probe,input_sha=vector_forward(reader,row,root,old['generation'],old['draft'])
    folder.mkdir(parents=True,exist_ok=True);tmp=folder/(stem+'.npz.tmp')
    with tmp.open('wb') as stream:np.savez_compressed(stream,x=vector)
    os.replace(tmp,folder/(stem+'.npz'))
    atomic(dest,dict(meta,probe=probe,dimension=len(vector),input_sha256=input_sha))

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);a=p.parse_args()
    deadline=float(os.environ.get('COLLECT_DEADLINE_UNIX','inf'));reader=None
    for split in ['calibration','fit']:
        rows=read(SOURCE/'splits'/split/'generation.jsonl');assert len(rows)==(128 if split=='calibration' else 512)
        preferred=rows[a.shard_index::a.num_shards];own={r['id'] for r in preferred};rows=preferred+[r for r in rows if r['id'] not in own]
        bm.CHUNKS=SOURCE/'splits'/split/'corpus';index=bm.BM25('all')
        for row in rows:
            if time.time()>=deadline:return
            qid=row['id'];stem=hashlib.sha256(qid.encode()).hexdigest();banks=['prefix']+(['prefix_text'] if a.family!='q35' else [])
            olds=[json.loads((SOURCE/bank/split/a.family/(stem+'.json')).read_text()) for bank in banks]
            features_done=all((HERE/'features'/split/a.family/(hashlib.sha256((o['prefix']+'::'+qid).encode()).hexdigest()+'.json')).exists() for o in olds)
            target=HERE/'reference'/a.family/(stem+'.json')
            if features_done and (split=='calibration' or target.exists()):continue
            claim=HERE/'claims'/split/a.family/stem;claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                atomic(claim/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID'),array=os.environ.get('SLURM_ARRAY_JOB_ID'),task=os.environ.get('SLURM_ARRAY_TASK_ID'),id=qid))
                if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
                for old in olds:feature(reader,row,old,split)
                if split=='calibration' or target.exists():continue
                progress=HERE/'stages'/a.family/(stem+'.json');state=json.loads(progress.read_text()) if progress.exists() else dict(id=qid,stages={})
                def call(name,system,user,pages=None,cap=512):
                    if name not in state['stages']:
                        value,_,_=reader.generate(system,user,pages,cap,False);state['stages'][name]=value;atomic(progress,state)
                    return state['stages'][name]['answer']
                if a.family!='q35':
                    raw=call('solve','',combine_prompt(row['question'],extract_sections(olds[0]['raw_prefix']),extract_sections(olds[1]['raw_prefix'])),cap=1000)
                    final=final_answer(raw)
                else:
                    q=row['question'];search=call('search',PROMPTS['search'],'Original question: '+q,cap=160)
                    locate=call('locate',PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+search,row['candidate_pages'],192)
                    ids=parse_page_ids(locate,[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
                    ground=call('ground',PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320)
                    text=call('text',TEXT_SYSTEM,'Original question:\n'+q+'\n\nEvidence request generated by B82 SEARCH:\n'+search+'\n\nRetrieved chunks:\n'+context(index.retrieve(search)),cap=512)
                    raw=call('solve',SOLVER,'Original question:\n'+q+'\n\nDirect visual answer draft:\n'+olds[0]['draft']+'\n\nGrounded evidence note:\n'+ground+'\n\nTextual evidence note:\n'+text,cap=512)
                    final=answer(raw)
                atomic(target,dict(id=qid,family=a.family,answer=final,source_group_id=row['source_group_id'],
                    cached_roots_reused=True,fit_only=True,reference_used_by_generation=False,stages=state['stages']))
                print(json.dumps(dict(family=a.family,id=qid,fit_counterfactual_complete=True)),flush=True)
            finally:(claim/'owner.json').unlink(missing_ok=True);claim.rmdir()

if __name__=='__main__':main()
