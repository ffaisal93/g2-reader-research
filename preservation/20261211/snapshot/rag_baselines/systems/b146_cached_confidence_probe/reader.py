"""One cached verification step, explicitly about the exact return candidate."""
import time
import numpy as np
import torch
from systems.b138_state_aware_cascade.runner import Reader
from systems.b104_visdom_reader.run_visdom import extract_sections
from systems.b146_cached_confidence_probe.smoke import choice_ids

CHECK=('Evaluate only this candidate final answer, not the preceding reasoning: {candidate}\n'
       'Check it against the original question and the supplied document evidence. '
       'A means it is fully correct, explicitly answers every requested part, and makes no unsupported claim. '
       'B means it needs correction, further inspection, or completion. Reply with only A or B.')

class ProbeReader(Reader):
    def candidate(self,system,user,pages=None,cap=512,candidate_format='plain',reject_at_cap=False,abstention_marker=None):
        start=time.perf_counter();captured={};original=self.model.generate
        def capture(*args,**kwargs):
            out=original(*args,**kwargs);captured.update(out=out,kwargs=kwargs);return out
        self.model.generate=capture
        try:value,_,_=super().generate(system,user,pages,cap,False)
        finally:self.model.generate=original
        answer=extract_sections(value['answer'])['Answer'].strip() if candidate_format=='sections' else value['answer'].strip()
        size=int(self.norm.weight.numel())
        skip='empty candidate' if not answer else ('token-capped speculative draft' if reject_at_cap and value['output_tokens']>=cap else ('explicit speculative abstention' if abstention_marker and answer.strip().upper()==abstention_marker.upper() else None))
        if skip:
            value.update(candidate_answer=answer,probe_skipped=skip,probe_gpu_seconds=0.,probe_wall_seconds=0.,combined_wall_seconds=time.perf_counter()-start)
            return value,np.zeros(size,dtype=np.float32),np.zeros(7,dtype=np.float32)
        marker='CACHED_CONFIDENCE_BOUNDARY_9f731d';check=CHECK.format(candidate=answer)
        messages=[{'role':'user','content':[{'type':'text','text':'Example question.'}]},
                  {'role':'assistant','content':[{'type':'text','text':marker}]},
                  {'role':'user','content':[{'type':'text','text':check}]}]
        rendered=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);assert rendered.count(marker)==1
        tail=self.processor.tokenizer.encode(rendered.split(marker,1)[1],add_special_tokens=False);out=captured['out'];seq=out.sequences[0].tolist();overlap=0
        for n in range(1,min(16,len(tail),len(seq))+1):
            if seq[-n:]==tail[:n]:overlap=n
        tail=tail[overlap:];tail_tensor=torch.tensor([tail],device='cuda',dtype=out.sequences.dtype);full=torch.cat([out.sequences,tail_tensor],dim=1);old_inputs=captured['kwargs'];old_mask=old_inputs['attention_mask'];attention=torch.cat([old_mask,torch.ones((1,full.shape[1]-old_mask.shape[1]),dtype=old_mask.dtype,device=old_mask.device)],dim=1)
        kwargs={k:v for k,v in old_inputs.items() if k not in ['input_ids','attention_mask','max_new_tokens','return_dict_in_generate','output_logits','use_cache','do_sample','num_beams','pixel_values','pixel_values_videos','image_grid_thw','video_grid_thw','pixel_attention_mask','pixel_position_ids']}
        for k in ['token_type_ids','mm_token_type_ids']:
            if k in old_inputs:
                v=old_inputs[k];kwargs[k]=torch.cat([v,torch.zeros((v.shape[0],full.shape[1]-v.shape[1]),dtype=v.dtype,device=v.device)],dim=1)
        assert out.past_key_values is not None;cache_length=int(out.past_key_values.get_seq_length());expected_processed=int(full.shape[1]-cache_length)
        kwargs.update(input_ids=full,attention_mask=attention,past_key_values=out.past_key_values,max_new_tokens=1,return_dict_in_generate=True,output_logits=True,use_cache=True,do_sample=False,num_beams=1)
        states=[];positions=[]
        def hook(module,args,output):
            v=output[0] if isinstance(output,tuple) else output;positions.append(int(v.shape[1]));states.append(v[:,-1,:].detach().float().cpu().numpy())
        handle=self.norm.register_forward_hook(hook);tick=time.perf_counter();e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
        try:
            with torch.inference_mode():probe=original(**kwargs)
        finally:handle.remove()
        e1.record();torch.cuda.synchronize();gpu=e0.elapsed_time(e1)/1000;wall=time.perf_counter()-tick
        assert positions==[expected_processed],('Cache was not reused as expected',positions,expected_processed,cache_length,full.shape[1])
        aid=choice_ids(self.processor.tokenizer,'A');bid=choice_ids(self.processor.tokenizer,'B');logits=probe.logits[0][0].float();ab=torch.stack([torch.logsumexp(logits[aid],0),torch.logsumexp(logits[bid],0)]);p=torch.softmax(ab,0);mass=float(torch.softmax(logits,0)[aid+bid].sum());pa=float(p[0]);gap=float(ab[0]-ab[1]);entropy=float(-(p*torch.log(p.clamp_min(1e-12))).sum());n_candidate=len(self.processor.tokenizer.encode(answer,add_special_tokens=False));features=np.array([pa,mass,gap,entropy,value['output_tokens']/cap,n_candidate/cap,float(value['output_tokens']>=cap)],dtype=np.float32)
        value.update(candidate_answer=answer,probe_gpu_seconds=gpu,probe_wall_seconds=wall,probe_probability_A_given_AB=pa,probe_AB_probability_mass=mass,probe_generated_token=self.processor.tokenizer.decode(probe.sequences[0,-1:]),probe_prefill_tokens=expected_processed,probe_cache_tokens=cache_length,probe_vision_inputs=False,probe_decoder_steps=1,combined_wall_seconds=time.perf_counter()-start,confidence_protocol='quoted-candidate cached verification v1')
        return value,states[-1].reshape(-1),features
