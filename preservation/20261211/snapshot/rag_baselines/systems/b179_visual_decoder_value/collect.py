"""Actual image-reader generation states, not textual entailment states."""
import argparse,functools,hashlib,json,os,time
import numpy as np
from systems.b178_solver_prefill_value.data import ROOT,SOURCE
from systems.b159_native_refinement_value.collect import observable_tail
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import DIRECT,reader_prompt,GENERIC_QA_PROMPT,extract_sections
HERE=ROOT/'experiments/b179_visual_decoder_value'


def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    reader=None
    for split in ['fit','calibration']:
        rows=read(SOURCE/'splits'/split/'generation.jsonl');preferred=rows[a.shard_index::48];own={r['id'] for r in preferred}
        rows=preferred+[r for r in rows if r['id'] not in own]
        for row in rows:
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-60:return
            stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'states'/split/a.family/(stem+'.json')
            if dest.exists():continue
            claim=HERE/'claims'/split/a.family/stem;claim.parent.mkdir(parents=True,exist_ok=True)
            try:claim.mkdir()
            except FileExistsError:continue
            try:
                atomic(claim/'owner.json',dict(id=row['id'],job=os.environ.get('SLURM_JOB_ID'),array=os.environ.get('SLURM_ARRAY_JOB_ID'),family=a.family))
                if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
                old=json.loads((SOURCE/'prefix'/split/a.family/(stem+'.json')).read_text())
                system=DIRECT if a.family=='q35' else ''
                user='Question: '+row['question'] if a.family=='q35' else reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual')
                from systems.b173_cached_policy_grad_smoke.run import GENERATION_ONLY,tail
                from systems.b175_cached_value_prompt.core import policy_inputs,soft_forward,ab_ids
                original=reader.model.generate;cache_state={}
                @functools.wraps(original)
                def capture(*args,**kwargs):
                    out=original(*args,**kwargs)
                    cache_state.update(sequence=out.sequences.detach(),cache=out.past_key_values,
                        inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY})
                    return out
                reader.model.generate=capture
                try:value,h,u=reader.generate(system,user,row['candidate_pages'],256 if a.family=='q35' else 512,True)
                finally:reader.model.generate=original
                draft=value['answer'] if a.family=='q35' else extract_sections(value['answer'])['Answer']
                raw_parity=value['answer']==old['raw_prefix'];parsed_parity=draft==old['draft']
                if not (raw_parity and parsed_parity):
                    atomic(HERE/'parity_failures'/a.family/(stem+'.json'),dict(id=row['id'],split=split,raw_parity=raw_parity,parsed_parity=parsed_parity,
                        expected=old['raw_prefix'],actual=value['answer'],same_visual_pages=row['candidate_pages']))
                    raise RuntimeError('Image-state capture raw-prefix parity failed; inspect before label reuse: '+a.family+' '+row['id'])
                # Optional additional observation: one short policy forward on
                # the retained image+draft cache. No image re-encoding or long
                # prefill. This arm is selected only through FIT group CV.
                import torch
                assert tail(reader,system,user,row['candidate_pages'])==tail(reader,'',user,None)
                torch.cuda.synchronize();event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True)
                tick=time.perf_counter();event0.record();policy_h=[]
                def policy_norm(module,args,output):
                    v=output[0] if isinstance(output,tuple) else output;policy_h.append(v[0,-1].detach().float())
                hook=reader.norm.register_forward_hook(policy_norm)
                try:
                    with torch.inference_mode():
                        pin=policy_inputs(reader,cache_state,user,train=False)
                        hidden_size=reader.model.get_input_embeddings().weight.shape[-1]
                        logits=soft_forward(reader,pin,torch.zeros((1,16,hidden_size),dtype=torch.float32))
                        ids=ab_ids(reader);prob=float(torch.softmax(logits[ids],dim=-1)[0].cpu())
                        margin=float((logits[ids[0]]-logits[ids[1]]).cpu());mass=float(torch.softmax(logits,dim=-1)[ids].sum().cpu())
                        assert len(policy_h)==1;policy_hidden=policy_h[0].cpu().numpy()
                finally:hook.remove()
                event1.record();torch.cuda.synchronize();policy_gpu=event0.elapsed_time(event1)/1000;policy_wall=time.perf_counter()-tick
                policy_uncertainty=np.asarray([prob,margin,mass],dtype=np.float32)
                del cache_state,pin,logits,policy_h
                dummy=dict(logit_margin=0.,AB_mass=0.,input_tokens=0)
                root='direct' if a.family=='q35' else 'visual'
                metadata=observable_tail(row,root,value,draft,dummy)[3:]
                h=np.asarray(h,dtype=np.float32);u=np.asarray(u,dtype=np.float32)
                assert np.isfinite(h).all() and np.isfinite(u).all() and np.isfinite(metadata).all()
                dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.npz.tmp')
                with temp.open('wb') as stream:np.savez_compressed(stream,hidden=h,uncertainty=u,metadata=metadata,
                    policy_hidden=policy_hidden,policy_uncertainty=policy_uncertainty)
                os.replace(temp,dest.with_suffix('.npz'))
                atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],split=split,eligible=bool(draft.strip()),
                    draft=draft,generation=value,raw_prefix_exact_parity=raw_parity,parsed_draft_exact_parity=parsed_parity,
                    hidden_dimensions=len(h),uncertainty_dimensions=len(u),actual_visual_decoder_features=True,
                    cached_policy_probability_continue=prob,cached_policy_gpu_seconds=policy_gpu,cached_policy_wall_seconds=policy_wall,
                    cached_policy_additional_image_encoding=False,
                    no_extra_feature_forward=True,reference_or_future_full_answer_used_by_generation=False,confirmation_used=False))
                print(json.dumps(dict(family=a.family,split=split,id=row['id'],raw_parity=True)),flush=True)
            finally:(claim/'owner.json').unlink(missing_ok=True);claim.rmdir()


if __name__=='__main__':main()
