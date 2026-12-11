"""Functional test: append a semantic confidence query to the existing cache."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from systems.b139_shared_prefix_controller.run import ROOT,Reader,DIRECT,reader_prompt,GENERIC_QA_PROMPT,atomic
EXP=ROOT/'experiments/b146_cached_confidence_probe'
CHECK=('Check the preceding answer against the original question and supplied document evidence. '
       'A means the answer is fully correct, includes every requested item, and makes no unsupported claim. '
       'B means it needs correction, further inspection, or completion. Reply with only A or B.')

def suffix(reader,out):
    marker='CACHED_CONFIDENCE_BOUNDARY_9f731d'
    messages=[{'role':'user','content':[{'type':'text','text':'Example question.'}]},
              {'role':'assistant','content':[{'type':'text','text':marker}]},
              {'role':'user','content':[{'type':'text','text':CHECK}]}]
    rendered=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert rendered.count(marker)==1
    tail=reader.processor.tokenizer.encode(rendered.split(marker,1)[1],add_special_tokens=False)
    seq=out.sequences[0].tolist();overlap=0
    for n in range(1,min(16,len(tail),len(seq))+1):
        if seq[-n:]==tail[:n]:overlap=n
    tail=tail[overlap:];return torch.tensor([tail],device='cuda',dtype=out.sequences.dtype),overlap

def choice_ids(tokenizer,letter):
    ids=[]
    for text in [letter,' '+letter]:
        encoded=tokenizer.encode(text,add_special_tokens=False)
        if len(encoded)==1:ids.append(encoded[0])
    assert ids,(letter,'No single-token option')
    return sorted(set(ids))

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--case-index',type=int,required=True);a=p.parse_args()
    rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];rows=sorted(rows,key=lambda r:hashlib.sha256(('cached-probe-functional-v1'+r['id']).encode()).hexdigest());r=rows[a.case_index];reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    visual=a.family!='q35';system='' if visual else DIRECT;user=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual') if visual else 'Question: '+r['question'];captured={};original=reader.model.generate
    def capture(*args,**kwargs):
        output=original(*args,**kwargs);captured.update(out=output,kwargs=kwargs);return output
    reader.model.generate=capture
    try:value,_,_=reader.generate(system,user,r['candidate_pages'],512 if visual else 256)
    finally:reader.model.generate=original
    out=captured['out'];assert out.past_key_values is not None
    tail,overlap=suffix(reader,out);full=torch.cat([out.sequences,tail],dim=1);attention=torch.ones_like(full);base_length=captured['kwargs']['input_ids'].shape[1]
    extra={}
    for k in ['token_type_ids','mm_token_type_ids']:
        if k in captured['kwargs']:
            old=captured['kwargs'][k];extra[k]=torch.cat([old,torch.zeros((old.shape[0],full.shape[1]-old.shape[1]),dtype=old.dtype,device=old.device)],dim=1)
    aid=choice_ids(reader.processor.tokenizer,'A');bid=choice_ids(reader.processor.tokenizer,'B')
    def generate(cached):
        states=[]
        def hook(module,args,output):
            x=output[0] if isinstance(output,tuple) else output;states.append(x[:,-1,:].detach().float().cpu().numpy())
        handle=reader.norm.register_forward_hook(hook);kwargs={k:v for k,v in captured['kwargs'].items() if k not in ['input_ids','attention_mask','max_new_tokens','return_dict_in_generate','output_logits','use_cache','do_sample','num_beams']}
        kwargs.update(input_ids=full,attention_mask=attention,max_new_tokens=1,return_dict_in_generate=True,output_logits=True,use_cache=True,do_sample=False,num_beams=1,**extra)
        if cached:
            for k in ['pixel_values','pixel_values_videos','image_grid_thw','video_grid_thw','pixel_attention_mask','pixel_position_ids']:
                kwargs.pop(k,None)
            kwargs['past_key_values']=out.past_key_values
        start=time.perf_counter();e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
        try:
            with torch.inference_mode():v=original(**kwargs)
        finally:handle.remove()
        e1.record();torch.cuda.synchronize();elapsed=time.perf_counter()-start;logits=v.logits[0][0].float();ab=torch.stack([torch.logsumexp(logits[aid],0),torch.logsumexp(logits[bid],0)]);pa=float(torch.softmax(ab,0)[0]);mass=float(torch.softmax(logits,0)[aid+bid].sum());result={'accept_probability_given_AB':pa,'AB_probability_mass':mass,'generated_token':reader.processor.tokenizer.decode(v.sequences[0,-1:]),'gpu_seconds':e0.elapsed_time(e1)/1000,'wall_seconds':elapsed,'processed_norm_positions':len(states)}
        return result,logits.detach().cpu().numpy(),states[-1].reshape(-1)
    cached,cl,ch=generate(True);uncached,ul,uh=generate(False)
    result={'id':r['id'],'family':a.family,'scope':'calibration-only functional check, no trained verifier and no evaluation claim','first_answer_raw':value['answer'],'original_prompt_tokens':base_length,'draft_tokens':value['output_tokens'],'verification_suffix_tokens':int(tail.shape[1]),'deduplicated_boundary_tokens':overlap,'cached':cached,'uncached':uncached,'AB_probability_difference':abs(cached['accept_probability_given_AB']-uncached['accept_probability_given_AB']),'max_logit_difference':float(np.max(np.abs(cl-ul))),'hidden_cosine':float(np.dot(ch,uh)/(np.linalg.norm(ch)*np.linalg.norm(uh))),'cached_does_not_receive_images':True,'student_weights_updated':False}
    dest=EXP/'smoke'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');atomic(dest,result);np.savez_compressed(dest.with_suffix('.npz'),cached_hidden=ch,uncached_hidden=uh,cached_logits=cl,uncached_logits=ul);print(json.dumps({k:v for k,v in result.items() if k!='first_answer_raw'}),flush=True)
if __name__=='__main__':main()
