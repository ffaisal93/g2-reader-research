"""Sentence-grounding features from a frozen small fact checker, no QA labels."""
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from systems.b156_native_source_clean_policy.native import read,atomic
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b254_pretrained_support_features';SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value'

class Checker:
 def __init__(self,model):
  self.tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True);self.model=AutoModelForSequenceClassification.from_pretrained(model,local_files_only=True,dtype=torch.float32).to('cuda').eval();torch.set_num_threads(4)
 def batch(self,docs,claims):
  x=self.tokenizer(docs,claims,padding=True,truncation=False,return_tensors='pt');assert x['input_ids'].shape[1]<=1024
  with torch.inference_mode():return torch.softmax(self.model(**x.to('cuda')).logits.float(),-1)[:,1].cpu().numpy()
 def windows(self,text,cap,stride):
  ids=self.tokenizer.encode(text,add_special_tokens=False)
  if not ids:return ['']
  return [self.tokenizer.decode(ids[i:i+cap],skip_special_tokens=True) for i in range(0,len(ids),stride) if i==0 or len(ids)-i>cap-stride]
 def feature(self,row,draft):
  tick=time.perf_counter();docs=[part for c in row['policy_chunks'] for part in self.windows(c['text'],760,696)];sentences=[s.strip(' -*\t') for s in re.split(r'\n+|(?<=[.!?])\s+(?=[A-Z])',draft) if s.strip(' -*\t')];claims=[w for s in sentences for w in self.windows(s,250,218)] or [''];pairs=[(doc,claim) for claim in claims for doc in docs];torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();values=[]
  for i in range(0,len(pairs),4):
   batch=pairs[i:i+4];values.extend(self.batch([x[0] for x in batch],[x[1] for x in batch]).tolist())
  end.record();torch.cuda.synchronize();gpu=start.elapsed_time(end)/1000;matrix=np.asarray(values).reshape(len(claims),len(docs));maximum=matrix.max(1);sort=np.sort(matrix,axis=1);margin=sort[:,-1]-sort[:,-2] if len(docs)>1 else maximum
  numeric=lambda s:set(re.findall(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%)?',s));source_numbers=numeric('\n'.join(c['text'] for c in row['policy_chunks']));draft_numbers=numeric(draft);coverage=len(source_numbers&draft_numbers)/max(1,len(draft_numbers))
  features=[float(len(claims)),float(len(docs)),float(len(draft_numbers)),coverage,*np.quantile(maximum,[0,.1,.25,.5,.75,.9,1]).tolist(),float(maximum.mean()),float(maximum.std()),*[float((maximum>t).mean()) for t in [.5,.9,.99]],float(margin.mean()),float(margin.min()),float(len(row['question'])),float(len(draft)),float(' and ' in row['question'].lower()),float(bool(re.search(r'\b(both|all|list|which|compare|difference|how many)\b',row['question'],re.I)))];assert np.isfinite(features).all()
  return dict(features=features,maximum_support_per_claim=maximum.tolist(),claim_count=len(claims),source_windows=len(docs),pair_count=len(pairs),gpu_seconds=gpu,wall_seconds=time.perf_counter()-tick,all_text_windows_scored=True,reference_or_future_answer_in_input=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--phase',choices=['micro','features'],default='micro');p.add_argument('--family');p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();checker=Checker(a.model)
 doc="In 2019, Pine's revenue was 42 million dollars. Oak's revenue was 31 million dollars."
 tests=[('correct',doc,"Pine's revenue in 2019 was 42 million dollars.",True),('wrong_year',doc,"Pine's revenue in 2020 was 42 million dollars.",False),('wrong_binding',doc,"Pine's revenue in 2019 was 31 million dollars.",False)];prob=checker.batch([x[1] for x in tests],[x[2] for x in tests]);preflight={x[0]:dict(probability=float(v),expected_supported=x[3],passed=bool((v>=.5)==x[3])) for x,v in zip(tests,prob)}
 if a.phase=='micro':
  family=['q3','q35'][a.shard_index//4];rows=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('support-micro254'+r['id']).encode()).hexdigest())[:4];row=rows[a.shard_index%4];name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';old=json.loads((BANK/'states/fit'/family/name).read_text());checker.feature(row,old['joint_answer']);value=checker.feature(row,old['joint_answer']);atomic(HERE/'micro'/family/name,dict(id=row['id'],family=family,preflight=preflight,model_parameters=sum(p.numel() for p in checker.model.parameters()),measurement=value,fit_only=True));print(json.dumps(dict(family=family,id=row['id'],gpu_seconds=value['gpu_seconds'],wall_seconds=value['wall_seconds'],preflight=preflight)),flush=True)
 else:
  rows=[(split,row) for split in ['fit','calibration'] for row in read(SOURCE/'splits'/split/'generation.jsonl')]
  for split,row in rows[a.shard_index::a.num_shards]:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
   if dest.exists():continue
   old=json.loads((BANK/'states'/split/a.family/name).read_text());v=checker.feature(row,old['joint_answer']);atomic(dest,dict(id=row['id'],family=a.family,split=split,preflight=preflight,measurement=v));print(json.dumps(dict(id=row['id'],split=split,gpu_seconds=v['gpu_seconds'])),flush=True)
if __name__=='__main__':main()
