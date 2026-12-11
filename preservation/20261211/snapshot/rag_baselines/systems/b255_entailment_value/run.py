"""Distinguish supported, contradicted, and merely missing source information."""
import argparse,hashlib,json,re,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b254_pretrained_support_features.run import Checker,ROOT,SOURCE,BANK
HERE=ROOT/'experiments/b255_entailment_value'

class TriChecker(Checker):
 def batch(self,docs,claims):
  x=self.tokenizer(docs,claims,padding=True,truncation=False,return_tensors='pt');assert x['input_ids'].shape[1]<=512
  with torch.inference_mode():return torch.softmax(self.model(**x.to('cuda')).logits.float(),-1).cpu().numpy()
 def feature(self,row,draft):
  tick=time.perf_counter();docs=[part for c in row['policy_chunks'] for part in self.windows(c['text'],378,330)];sentences=[s.strip(' -*\t') for s in re.split(r'\n+|(?<=[.!?])\s+(?=[A-Z])',draft) if s.strip(' -*\t')];claims=[w for s in sentences for w in self.windows(s,122,96)] or [''];pairs=[(doc,claim) for claim in claims for doc in docs];torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();values=[]
  for i in range(0,len(pairs),8):
   batch=pairs[i:i+8];values.extend(self.batch([x[0] for x in batch],[x[1] for x in batch]).tolist())
  end.record();torch.cuda.synchronize();gpu=start.elapsed_time(end)/1000;matrix=np.asarray(values).reshape(len(claims),len(docs),3);entail=matrix[:,:,1].max(1);contradiction=matrix[:,:,0].max(1);nonnull=matrix[:,:,:2].sum(2);best=nonnull.argmax(1);chosen=matrix[np.arange(len(claims)),best];features=[float(len(claims)),float(len(docs)),float(len(draft)),float(len(row['question']))]
  for scores in [entail,contradiction,chosen[:,0],chosen[:,1],chosen[:,2]]:features.extend([*np.quantile(scores,[0,.25,.5,.75,1]).tolist(),float(scores.mean()),float(scores.std()),*[float((scores>t).mean()) for t in [.5,.9,.99]]])
  numeric=lambda s:set(re.findall(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%)?',s));source_numbers=numeric('\n'.join(c['text'] for c in row['policy_chunks']));draft_numbers=numeric(draft);features.extend([len(draft_numbers),len(source_numbers&draft_numbers)/max(1,len(draft_numbers)),float(' and ' in row['question'].lower()),float(bool(re.search(r'\b(both|all|list|which|compare|difference|how many)\b',row['question'],re.I)))])
  assert np.isfinite(features).all()
  return dict(features=features,claim_count=len(claims),source_windows=len(docs),pair_count=len(pairs),gpu_seconds=gpu,wall_seconds=time.perf_counter()-tick,all_windows_scored=True,reference_or_future_answer_in_input=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--phase',choices=['micro','features'],default='micro');p.add_argument('--family');p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();checker=TriChecker(a.model)
 doc="In 2019, Pine's revenue was 42 million dollars. Oak's revenue was 31 million dollars.";tests=[('entailment',doc,"Pine's revenue in 2019 was 42 million dollars.",1),('neutral',doc,"Pine's revenue in 2020 was 42 million dollars.",2),('contradiction',doc,"Pine's revenue in 2019 was 31 million dollars.",0)];scores=checker.batch([r[1] for r in tests],[r[2] for r in tests]);preflight={r[0]:dict(probability=v.tolist(),expected_class=r[3],passed=bool(v.argmax()==r[3])) for r,v in zip(tests,scores)}
 if a.phase=='micro':
  family=['q3','q35'][a.shard_index//4];rows=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('support-micro254'+r['id']).encode()).hexdigest())[:4];row=rows[a.shard_index%4];name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';old=json.loads((BANK/'states/fit'/family/name).read_text());checker.feature(row,old['joint_answer']);v=checker.feature(row,old['joint_answer']);atomic(HERE/'micro'/family/name,dict(id=row['id'],family=family,preflight=preflight,measurement=v,fit_only=True,model_parameters=sum(p.numel() for p in checker.model.parameters())));print(json.dumps(dict(id=row['id'],gpu_seconds=v['gpu_seconds'],preflight=preflight)),flush=True)
 else:
  rows=[(split,r) for split in ['fit','calibration'] for r in read(SOURCE/'splits'/split/'generation.jsonl')]
  for split,row in rows[a.shard_index::a.num_shards]:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
   if dest.exists():continue
   old=json.loads((BANK/'states'/split/a.family/name).read_text());v=checker.feature(row,old['joint_answer']);atomic(dest,dict(id=row['id'],family=a.family,split=split,measurement=v));print(json.dumps(dict(id=row['id'],split=split)),flush=True)
if __name__=='__main__':main()
