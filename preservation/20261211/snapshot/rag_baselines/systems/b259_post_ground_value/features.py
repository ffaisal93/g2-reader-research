"""Measure the information that grounding actually produced before SOLVE."""
import argparse,hashlib,json,re,time
import numpy as np
from systems.b256_graph_evidence_probe.run import GraphChecker,ROOT,SOURCE,BANK
from systems.b258_symmetric_adaptive_default.train import coverage
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b259_post_ground_value'

def clean(note):
 text=re.split(r'\n\s*reference\s*:',note,flags=re.I)[0];text=re.sub(r'^\s*evidence\s*:\s*','',text,flags=re.I)
 return '' if re.match(r'^\s*reference\s*:',text,re.I) else text.strip()
def summarize(v):
 x=v['features'];return np.asarray([x[i] for i in [0,1,4,9,12,18,19,22,29,39,49,54,55]],dtype=float)
def observations(checker,row,draft,ground,generation):
 tick=time.perf_counter();note=clean(ground);values={}
 for key,docs,claim in [('ground_source',row['policy_chunks'],note),('ground_by_draft',[dict(text=draft)],note),('draft_by_ground',[dict(text=note)],draft)]:values[key]=checker.feature(dict(row,policy_chunks=docs),claim)
 words=lambda s:set(re.findall(r'\w+',s.lower()));numbers=lambda s:set(re.findall(r'\b\d+(?:[.,]\d+)*\b',s));d,g=words(draft),words(note);dn,gn=numbers(draft),numbers(note);tn=numbers('\n'.join(c['text'] for c in row['policy_chunks']));cheap=np.r_[coverage(row['question'],draft),coverage(row['question'],note),len(g&d)/max(1,len(g)),len(g&d)/max(1,len(d)),len(gn-dn),len(dn-gn),len(gn&tn)/max(1,len(gn)),len(gn-tn),generation['output_tokens'],float(generation['output_tokens']>=generation['max_tokens']),float(bool(re.search(r'\b(not found|not provided|cannot determine|not visible|insufficient)\b',note,re.I)))]
 return dict(cheap=cheap.tolist(),evidence=np.concatenate([summarize(values[k]) for k in values]).tolist(),gpu_seconds=sum(v['gpu_seconds'] for v in values.values()),wall_seconds=time.perf_counter()-tick,pair_count=sum(v['pair_count'] for v in values.values()),ground_note=note,no_future_solver_answer_in_features=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--family',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();checker=GraphChecker(a.model)
 for i,(split,row) in enumerate([(s,r) for s in ['fit','calibration'] for r in read(SOURCE/'splits'/s/'generation.jsonl')]):
  if i%a.num_shards!=a.shard_index:continue
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
  if dest.exists():continue
  state=json.loads((BANK/'states'/split/a.family/name).read_text());ground=state['stages']['ground'];value=observations(checker,row,state['joint_answer'],ground['answer'],ground);atomic(dest,dict(id=row['id'],family=a.family,split=split,measurement=value));print(json.dumps(dict(id=row['id'],split=split,gpu_seconds=value['gpu_seconds'])),flush=True)
if __name__=='__main__':main()
