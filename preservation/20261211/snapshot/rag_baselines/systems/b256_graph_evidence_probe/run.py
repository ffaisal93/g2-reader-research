"""Fixed-shape graph replay for the small evidence classifier; exact feature test."""
import argparse,hashlib,json,time
import numpy as np
import torch
from systems.b255_entailment_value.run import TriChecker,ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b256_graph_evidence_probe'

class GraphChecker(TriChecker):
 def __init__(self,model):
  super().__init__(model);self.graph_enabled=True;self.graph=None;self.static=None;self.out=None;self.relative=None
 def packed(self,docs,claims):
  n=len(docs);assert 0<n<=8
  x=self.tokenizer(docs+['A document.']*(8-n),claims+['A statement.']*(8-n),padding='max_length',max_length=512,truncation=False,return_tensors='pt');assert x['input_ids'].shape==(8,512)
  return x.to('cuda'),n
 def batch(self,docs,claims):
  x,n=self.packed(docs,claims)
  with torch.inference_mode():
   if not self.graph_enabled:return torch.softmax(self.model(**x).logits.float(),-1)[:n].cpu().numpy()
   if self.graph is None:
    self.static={k:v.clone() for k,v in x.items()};encoder=self.model.deberta.encoder;original_rel=encoder.get_rel_pos;dummy=torch.empty((8,512,self.model.config.hidden_size),device='cuda');relative=original_rel(dummy)
    # Captured kernels hold a raw pointer to this tensor created OUTSIDE capture.
    # Retain its storage for the entire graph lifetime, including intervening LLM calls.
    self.relative=relative
    def fixed_relative(hidden_states,query_states=None,relative_pos=None):
     assert hidden_states.shape[-2]==512 and (query_states is None or query_states.shape[-2]==512)
     return relative if relative_pos is None else relative_pos
    encoder.get_rel_pos=fixed_relative
    try:
     current=torch.cuda.current_stream();stream=torch.cuda.Stream();stream.wait_stream(current)
     with torch.cuda.stream(stream):
      for _ in range(3):torch.softmax(self.model(**self.static).logits.float(),-1)
     current.wait_stream(stream);g=torch.cuda.CUDAGraph()
     with torch.cuda.graph(g,stream=stream,capture_error_mode='thread_local'):self.out=torch.softmax(self.model(**self.static).logits.float(),-1)
     current.wait_stream(stream);self.graph=g
    finally:encoder.get_rel_pos=original_rel
   for k,v in x.items():self.static[k].copy_(v)
   self.graph.replay();return self.out[:n].cpu().numpy()

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--phase',choices=['micro','features'],default='micro');p.add_argument('--family');p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();checker=GraphChecker(a.model)
 doc="In 2019, Pine's revenue was 42 million dollars. Oak's revenue was 31 million dollars.";claims=["Pine's revenue in 2019 was 42 million dollars.","Pine's revenue in 2020 was 42 million dollars.","Pine's revenue in 2019 was 31 million dollars."];checker.graph_enabled=False;normal=checker.batch([doc]*3,claims);checker.graph_enabled=True;graph=checker.batch([doc]*3,claims);assert np.array_equal(normal,graph),'Graph changed fixed-shape preflight probabilities';assert graph.argmax(1).tolist()==[1,2,0],graph
 if a.phase=='micro':
  family=['q3','q35'][a.shard_index//4];rows=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('support-micro254'+r['id']).encode()).hexdigest())[:4];row=rows[a.shard_index%4];name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';old=json.loads((BANK/'states/fit'/family/name).read_text());values={};order=['normal','graph'] if a.shard_index%2==0 else ['graph','normal']
  for phase in ['warmup','measured']:
   for mode in order:
    checker.graph_enabled=mode=='graph';v=checker.feature(row,old['joint_answer'])
    if phase=='measured':values[mode]=v
  exact=values['normal']['features']==values['graph']['features'];atomic(HERE/'micro'/family/name,dict(id=row['id'],family=family,values=values,all_features_exact=exact,preflight_exact=True,fit_only=True));assert exact;print(json.dumps(dict(id=row['id'],exact=exact,normal_gpu=values['normal']['gpu_seconds'],graph_gpu=values['graph']['gpu_seconds'])),flush=True)
 else:
  rows=[(split,r) for split in ['fit','calibration'] for r in read(SOURCE/'splits'/split/'generation.jsonl')]
  for split,row in rows[a.shard_index::a.num_shards]:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
   if dest.exists():continue
   old=json.loads((BANK/'states'/split/a.family/name).read_text());v=checker.feature(row,old['joint_answer']);atomic(dest,dict(id=row['id'],family=a.family,split=split,measurement=v));print(json.dumps(dict(id=row['id'],split=split)),flush=True)
if __name__=='__main__':main()
