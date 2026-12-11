"""Cheap text-first training states; frozen full counterfactuals already exist."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from systems.b159_native_refinement_value.collect import ROOT,SOURCE,observable_tail
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b160_answer_first_pilot.run import answer_first,reserve
from systems.b162_answer_boundary_pilot.run import boundary_call
from systems.b139_shared_prefix_controller.run import context,reader_prompt,GENERIC_QA_PROMPT,extract_sections
HERE=ROOT/'experiments/b164_cheap_first_native'
FORMAT='answer_boundary_same_pass_state_uncertainty_and_metadata_v1'

def candidate(reader,row,capture=True):
    prompt=answer_first(reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['original_chunks'])))
    value,h,u=boundary_call(reader,prompt,features=capture,return_features=True)
    answer=extract_sections(value['answer'])['Answer']
    h=np.asarray(h,dtype=np.float32) if capture else np.empty(0,dtype=np.float32)
    u=np.asarray(u,dtype=np.float32) if capture else np.empty(0,dtype=np.float32)
    assert h.ndim==1 and u.ndim==1 and np.isfinite(h).all() and np.isfinite(u).all(),'Nonfinite same-pass state or uncertainty'
    dummy=dict(logit_margin=0.,AB_mass=0.,input_tokens=0);metadata=observable_tail(row,'text',value,answer,dummy)[3:]
    return dict(generation=value,answer=answer,eligible=bool(answer.strip()),input_sha256=hashlib.sha256(prompt.encode()).hexdigest()),h,u,metadata

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    from systems.b138_state_aware_cascade.runner import Reader
    deadline=float(os.environ.get('COLLECT_DEADLINE_UNIX','inf'));reader=None
    for split,n in [('fit',512),('calibration',128)]:
        rows=read(SOURCE/'splits'/split/'generation.jsonl');assert len(rows)==n
        preferred=rows[a.shard_index::8];own={r['id'] for r in preferred};rows=preferred+[r for r in rows if r['id'] not in own]
        for row in rows:
            if time.time()>=deadline:return
            qid=row['id'];stem=hashlib.sha256(qid.encode()).hexdigest();folder=HERE/'candidates'/split/a.family;dest=folder/(stem+'.json')
            if dest.exists():assert dest.with_suffix('.npz').exists();continue
            claim=HERE/'claims'/split/a.family/stem;claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                atomic(claim/'owner.json',dict(job=os.environ.get('SLURM_JOB_ID'),array=os.environ.get('SLURM_ARRAY_JOB_ID'),shard=a.shard_index,id=qid))
                if reader is None:
                    reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
                    smoke=[];pool=reserve();checks=[]
                    for stratum in sorted({r['stratum'] for r in pool}):checks+=[r for r in pool if r['stratum']==stratum][:2]
                    for r in checks:
                        v,h,u,m=candidate(reader,r);old=json.loads((ROOT/'experiments/b162_answer_boundary_pilot/records'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())
                        matched=v['answer']==old['arms']['answer_boundary']['answer']
                        smoke.append(dict(id=r['id'],same_answer_with_same_pass_features=matched,hidden_dimensions=len(h),uncertainty_dimensions=len(u)))
                        assert matched,('Same-pass capture changed the candidate; inspect before broader collection',a.family,r['id'])
                    atomic(HERE/'preflight'/a.family/(str(os.environ.get('SLURM_JOB_ID','local'))+'_'+str(a.shard_index)+'.json'),dict(cases=smoke,fit_only=True,no_reference_used=True))
                value,h,u,metadata=candidate(reader,row);folder.mkdir(parents=True,exist_ok=True);temp=folder/(stem+'.npz.tmp')
                with temp.open('wb') as stream:np.savez_compressed(stream,hidden=h,uncertainty=u,metadata=metadata)
                os.replace(temp,folder/(stem+'.npz'))
                atomic(dest,dict(id=qid,family=a.family,split=split,source_group_id=row['source_group_id'],stratum=row['stratum'],format=FORMAT,
                    **value,question=row['question'],no_visual_reader_started=True,reference_or_full_answer_used_by_generation=False,
                    features_from_candidate_generation_only=True,no_second_feature_forward=True))
                print(json.dumps(dict(family=a.family,split=split,id=qid,cheap_candidate_complete=True)),flush=True)
            finally:(claim/'owner.json').unlink(missing_ok=True);claim.rmdir()

if __name__=='__main__':main()
