"""Training-bank consensus proposals to reduce expensive hybrid rejections."""
import collections,json,time
from pathlib import Path
from transformers import AutoTokenizer
import systems.b208_source_copy_decode.replay as base
ROOT=base.ROOT;HERE=ROOT/'experiments/b248_consensus_copy_decode'
ANCHORS=(12,8,6,4)
def consensus(texts,width=8):
 pool=collections.defaultdict(collections.Counter)
 for text in texts:
  for n in ANCHORS:
   for i in range(n,len(text)):pool[tuple(text[i-n:i])][tuple(text[i:i+width])]+=1
 out={}
 for key,tails in pool.items():
  total=sum(tails.values())
  if total<3:continue
  prefix=()
  for pos in range(width):
   options=collections.Counter()
   for tail,count in tails.items():
    if len(tail)>pos and tail[:pos]==prefix:options[tail[pos]]+=count
   if not options:break
   token,count=options.most_common(1)[0]
   if count/total<.95:break
   prefix+=token,
  if len(prefix)>=2:out[key]=prefix
 return out
def main():
 source={r['id']:r for r in base.read(base.SOURCE/'splits/calibration/generation.jsonl')};out={}
 for f,model in [('q3','Qwen-Qwen3-VL-2B-Instruct'),('q35','Qwen-Qwen3.5-2B')]:
  tok=AutoTokenizer.from_pretrained(ROOT.parent/'models'/model,local_files_only=True);enc=lambda x:tok.encode(x,add_special_tokens=False);fit=[json.loads(p.read_text()) for p in sorted((base.BANK/'states/fit'/f).glob('*.json'))];cal=[json.loads(p.read_text()) for p in sorted((base.BANK/'states/calibration'/f).glob('*.json'))];out[f]={}
  for strategy in ['original','consensus']:
   sums={}
   for role in ['search','solve']:
    texts=[enc(r['stages'][role]['answer']) for r in fit]
    if strategy=='original':base.ANCHORS=(4,3);static=base.index(texts,8)
    else:base.ANCHORS=ANCHORS;static=consensus(texts)
    results=[]
    for r in cal:
     q=source[r['id']]['question'];items=[q] if role=='search' else [q,r['joint_answer'],r['stages']['ground']['answer']]
     if strategy=='consensus':base.ANCHORS=(8,6);runtime=base.index([enc(t) for t in items],8);base.ANCHORS=ANCHORS
     else:runtime=base.index([enc(t) for t in items],8)
     results.append(base.replay(enc(r['stages'][role]['answer']),runtime,static,8,f=='q35'))
    total={k:sum(r[k] for r in results) for k in results[0]};total['target_call_reduction_percent']=100*(1-total['target_calls']/total['normal_decode_calls']);total['proposal_rejection_fraction']=total['rejected_blocks']/max(1,total['proposal_blocks']);sums[role]=total
   out[f][strategy]=sums
 atomic=dict(created_unix=time.time(),families=out,calibration_only=True,fit_only_proposals=True,cached_target_used_only_for_simulated_acceptance_not_proposal_choice=True,not_hardware_speed_measurement=True,actual_decode_not_tested=True,fixed_rule=dict(static_minimum_support=3,static_joint_prefix_probability=.95,minimum_draft_tokens=2,runtime_anchor_lengths=[8,6],static_anchor_lengths=list(ANCHORS)))
 HERE.mkdir(exist_ok=True);(HERE/'REPLAY_RESULTS.json').write_text(json.dumps(atomic,indent=2)+'\n');print(json.dumps(atomic,indent=2))
if __name__=='__main__':main()
