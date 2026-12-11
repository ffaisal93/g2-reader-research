"""Collect decision score and EDIT branch from the same solver prefill."""
import argparse,contextlib,functools,hashlib,json,os,time
import torch
from transformers import LogitsProcessor,LogitsProcessorList
from peft import PeftModel
from systems.b244_supported_raw_text_editor.data import ROOT,HERE,SOURCE,BANK,SYSTEM,user
from systems.b156_native_source_clean_policy.native import read,atomic

class Decision(LogitsProcessor):
 def __init__(self,ids,force='B',threshold=0.):self.ids=ids;self.force=force;self.threshold=threshold;self.score=None;self.first=True;self.started=torch.cuda.Event(enable_timing=True);self.boundary=torch.cuda.Event(enable_timing=True);self.boundary_wall=None
 def __call__(self,input_ids,scores):
  if self.first:
   self.first=False;self.boundary.record();self.boundary_wall=time.perf_counter();self.score=float((scores[0,self.ids[1]]-scores[0,self.ids[0]]).float().detach().cpu());choice=(self.score>self.threshold) if self.force=='policy' else self.force=='B';scores[:]=-torch.inf;scores[:,self.ids[int(choice)]]=0.
  return scores

def decode_answer(raw,joint):
 value=raw.strip()
 if value.startswith('B'):value=value[1:].lstrip(' \n:')
 if value.lower().startswith('final_answer:'):value=value.split(':',1)[1].strip()
 return value or joint

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--variant',default='uniform');p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));torch.cuda.set_device(0);reader=Reader(a.family,a.model);reader.model=PeftModel.from_pretrained(reader.model,a.adapter).eval();reader.generate('','Reply OK.',cap=1);ids=[reader.processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
 for path in sorted((BANK/'states/calibration'/a.family).glob('*.json'))[rank::8]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:return
  dest=HERE/'calibration'/a.family/path.name
  if dest.exists():continue
  state=json.loads(path.read_text());out={}
  # Use the producer profile frozen from CAL before any fresh quality labels.
  exp,arm=('b209_calibrated_page_budget','selected') if a.family=='q3' else ('b223_identity_search_calibration','direct_locate')
  producer=json.loads((ROOT/'experiments'/exp/'records'/a.family/path.name).read_text());stage=producer['arms'][arm]
  if stage.get('grounding'):note=stage['grounding'][0]['answer']
  else:note=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/path.name).read_text())['stages']['ground']['answer']
  state['stages']['ground']['answer']=note
  for policy in ['public','adapter']:
   decision=Decision(ids);original=reader.model.generate
   def forced_generate(*args,**kwargs):
    decision.started.record()
    return original(*args,**kwargs,logits_processor=LogitsProcessorList([decision]))
   reader.model.generate=forced_generate;started=time.perf_counter()
   try:
    with (reader.model.disable_adapter() if policy=='public' else contextlib.nullcontext()):v=reader.generate(SYSTEM,user(source[state['id']],state),cap=512)[0]
   finally:reader.model.generate=original
   assert decision.score is not None
   out[policy]=dict(score=decision.score,edit_answer=decode_answer(v['answer'],state['joint_answer']),generation=v,schema_first_token_b=v['answer'].startswith('B'),prefill_gpu_seconds=decision.started.elapsed_time(decision.boundary)/1000,prefill_response_seconds=decision.boundary_wall-started)
  atomic(dest,dict(id=state['id'],family=a.family,policies=out,joint_answer=state['joint_answer'],future_refinement_not_in_input=True,online_teacher=False,cap_includes_decision_token=True,calibration_only=True,not_actual_end_to_end_cost=True))
 print(json.dumps(dict(family=a.family,rank=rank,finished=True)),flush=True)
if __name__=='__main__':main()
