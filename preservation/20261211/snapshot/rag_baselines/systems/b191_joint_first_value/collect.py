"""Strong cheap joint-reader states and genuine full-pipeline counterfactuals."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from systems.b178_solver_prefill_value.data import ROOT,SOURCE,inputs
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context,final_answer
from systems.b176_retrieval_support_value.run import support
HERE=ROOT/'experiments/b191_joint_first_value'

def metadata(row,draft,generation):
    visual={p['document_id'] for p in row['candidate_pages']};globaldocs={c['document_id'] for c in row['original_chunks']};aligned={c['document_id'] for c in row['policy_chunks']}
    common=[len(row['question']),len(draft),generation['input_tokens'],generation['output_tokens'],generation['max_tokens'],len(visual),len(globaldocs),len(aligned),len(visual&globaldocs)/max(1,len(visual|globaldocs)),float(generation['output_tokens']<generation['max_tokens'])]
    def lexical(r):return support(r,draft) if len(r['original_chunks'])>=2 else np.zeros(24,dtype=np.float32)
    values=[*common,*lexical(row),*lexical(dict(row,original_chunks=row['policy_chunks']))]
    for chunks in [row['original_chunks'],row['policy_chunks']]:
        scores=np.asarray([c['score'] for c in chunks],dtype=float)
        values.extend([float(scores.std()/max(abs(scores.mean()),1e-9)),float((scores[0]-scores[-1])/max(abs(scores[0]),1e-9))] if len(scores) else [0.,0.])
    v=np.asarray(values,dtype=np.float32);assert np.isfinite(v).all();return v

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();reader=None
    for split in ['fit','calibration']:
        for row in read(SOURCE/'splits'/split/'generation.jsonl')[a.shard_index::a.num_shards]:
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
            name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'states'/split/a.family/name
            if dest.exists():continue
            if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
            user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
            value,h,u=reader.generate(VISUAL_PRIORITY,user,row['candidate_pages'],cap=512,features=True);draft=value['answer']
            if split=='calibration':
                exp='b188_q3_single_call_calibration' if a.family=='q3' else 'b187_single_call_calibration'
                old=json.loads((ROOT/'experiments'/exp/'records'/a.family/name).read_text())['arms']['joint_aligned_visual_priority']['answer'];assert draft==old,'Joint state capture changed the existing calibrated candidate'
            else:
                oldpath=ROOT/'experiments/b183_joint_cheap_control/records'/a.family/name
                if oldpath.exists():assert draft==json.loads(oldpath.read_text())['arms']['joint_aligned_visual_priority']['answer']
            bank=ROOT/'experiments'/('b159_native_refinement_value' if split=='fit' else 'b158_native_continuation_value')/'reference'/a.family/name
            old=json.loads(bank.read_text());old=old['reference'] if split=='calibration' else old
            ref=old['answer'];refgen=None
            stages=old['stages'] if split=='fit' else {v['stage']:v for v in old['trace']}
            if a.family=='q3' and stages['solve']['output_tokens']>512:
                system,prompt,_,_,_=inputs(a.family,row,split);refgen=reader.generate(system,prompt,cap=512)[0];ref=final_answer(refgen['answer'])
            meta=metadata(row,draft,value);poison=dict(row,document_id='NO_TARGET',reference_answer='NO_GOLD',source_group_id='NO_GROUP');assert np.array_equal(meta,metadata(poison,draft,value))
            dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.npz.tmp')
            with temp.open('wb') as out:np.savez_compressed(out,hidden=np.asarray(h,dtype=np.float32),uncertainty=np.asarray(u,dtype=np.float32),metadata=meta)
            os.replace(temp,dest.with_suffix('.npz'))
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],split=split,joint_answer=draft,reference_answer=ref,
                generation=value,reference_solver_recomputed512=refgen,eligible=bool(draft.strip()),all_generation_caps_at_most512=True,
                cached_joint_candidate_exact_parity=True,outer_gold_metadata_poison_invariance=True,confirmation_records_used=False,
                scope='FIT/CAL collection only. Relative-value labels come from actual joint/full answers, not teacher routing guesses. Cold collection times are not a serving cost claim.'))
            print(json.dumps(dict(family=a.family,split=split,id=row['id'],saved=True)),flush=True)
if __name__=='__main__':main()
