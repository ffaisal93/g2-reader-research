"""Real source-copy greedy decoding; target verifies all proposed tokens.

Q35 rejected blocks restore a snapshot and replay the certified prefix.
Full decoded answer parity and measured costs are mandatory smoke checks.
"""
import argparse,copy,functools,hashlib,json,time
from types import SimpleNamespace
import torch
from systems.b208_source_copy_decode.micro import prepared,ROOT,SOURCE,HERE,BASE_SYSTEM,read,atomic,GENERATION_ONLY
from systems.b208_source_copy_decode.replay import index

def assisted(reader,original,runtime,static,stats,*args,**kwargs):
 cap=int(kwargs['max_new_tokens']);kw=dict(kwargs);kw.update(max_new_tokens=1,output_logits=False);position_capture={}
 def capture_position(module,args,inputs):
  if 'position_ids' in inputs:position_capture['initial_positions']=inputs['position_ids'].detach().clone()
 handle=reader.model.register_forward_pre_hook(capture_position,with_kwargs=True)
 try:out=original(*args,**kw)
 finally:handle.remove()
 prompt=kwargs['input_ids'].shape[-1];generated=out.sequences[:,prompt:].clone();cache=out.past_key_values
 state=dict(inputs={k:v for k,v in kwargs.items() if k not in GENERATION_ONLY},rope=getattr(reader.model.model,'rope_deltas',None),**position_capture)
 eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);stats.update(blocks=0,rejections=0,copied_tokens=0,decode_forwards=0,replay_forwards=0,snapshot_seconds=0.)
 while generated.shape[-1]<cap and int(generated[0,-1]) not in eos:
  history=generated[0].tolist();proposal=()
  for n in [4,3]:
   if len(history)>=n:
    key=tuple(history[-n:]);proposal=runtime.get(key,static.get(key,()))
    if proposal:break
  proposal=() if getattr(reader,'copy_singleton',False) else proposal[:min(8,cap-generated.shape[-1]-1)]
  block=torch.tensor([proposal],device=generated.device,dtype=generated.dtype)
  full=torch.cat([generated,block],-1);n=len(proposal)
  before=None
  if n and reader.family=='q35':
   tick=time.perf_counter();before=copy.deepcopy(cache);stats['snapshot_seconds']+=time.perf_counter()-tick
  feed=prepared(reader,state,cache,full,next_sequence_length=n+1);feed['input_ids']=feed['input_ids'][:,-(n+1):]
  # prepare() must receive the complete generated prefix but only process pending block.
  if feed.get('position_ids') is not None:feed['position_ids']=feed['position_ids'][...,-(n+1):]
  with torch.inference_mode():result=reader.model(**feed,return_dict=True)
  pred=result.logits[0].float().argmax(-1);cache=result.past_key_values;stats['decode_forwards']+=1
  accepted=0
  for v in proposal:
   if int(pred[accepted])!=v:break
   accepted+=1
  stats['blocks']+=int(n>0);stats['copied_tokens']+=accepted
  if accepted<n:
   stats['rejections']+=1
   if reader.family=='q35':
    cache=before;certified=torch.cat([generated,block[:,:accepted]],-1);feed=prepared(reader,state,cache,certified,next_sequence_length=accepted+1);feed['input_ids']=feed['input_ids'][:,-(accepted+1):]
    if feed.get('position_ids') is not None:feed['position_ids']=feed['position_ids'][...,-(accepted+1):]
    with torch.inference_mode():cache=reader.model(**feed,return_dict=True).past_key_values
    stats['replay_forwards']+=1
   else:cache.crop(prompt+generated.shape[-1]+accepted)
  extra=torch.cat([block[:,:accepted],pred[accepted].reshape(1,1)],-1);generated=torch.cat([generated,extra],-1)
  stop=next((i for i,v in enumerate(generated[0].tolist()) if v in eos),None)
  if stop is not None:generated=generated[:,:stop+1]
 return SimpleNamespace(sequences=torch.cat([kwargs['input_ids'],generated],-1),past_key_values=cache)

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args();reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
 bank=ROOT/'experiments/b194_joint_reuse_value';source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')};rows=[json.loads(p.read_text()) for p in (bank/'states/calibration'/a.family).glob('*.json')];rows=sorted(rows,key=lambda r:hashlib.sha256(('actual-copy208'+r['id']).encode()).hexdigest())[:4]
 tok=reader.processor.tokenizer;static=index([tok.encode(json.loads(p.read_text())['continuation_trace'][-1]['answer'],add_special_tokens=False) for p in sorted((bank/'states/fit'/a.family).glob('*.json'))],8)
 for row in rows[a.shard_index::4]:
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'actual'/a.family/name
  if dest.exists():continue
  ground=row['continuation_trace'][2]['answer'];q=source[row['id']]['question'];user='Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+row['joint_answer']+'\n\nGrounded visual evidence note:\n'+ground
  runtime=index([tok.encode(t,add_special_tokens=False) for t in [q,row['joint_answer'],ground]],8);original=reader.model.generate;values={};stats={}
  for phase in ['warmup','measured']:
   for method in (['normal','copy'] if a.shard_index%2==0 else ['copy','normal']):
    current={}
    if method=='copy':reader.model.generate=functools.partial(assisted,reader,original,runtime,static,current)
    try:v=reader.generate(BASE_SYSTEM,user,cap=512)[0]
    finally:reader.model.generate=original
    if phase=='measured':values[method]=v;stats[method]=current
  atomic(dest,dict(id=row['id'],family=a.family,values=values,stats=stats,checks=dict(exact_answer_parity=values['normal']['answer']==values['copy']['answer'],cached_reference_parity=values['normal']['answer']==row['continuation_trace'][-1]['answer']),calibration_only=True,target_future_never_used_by_proposer=True,snapshot_cost_inside_measured_decode=True,fit_only_static_bank=True))
  print(json.dumps(dict(id=row['id'],family=a.family,checks=json.loads(dest.read_text())['checks'],stats=stats)),flush=True)
if __name__=='__main__':main()
