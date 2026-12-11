"""Matched warmed cost/reproduction check for omitting redundant SEARCH."""
import argparse,hashlib,json,os,random,socket,time
from multiprocessing.connection import wait
from systems.b214_calibrated_discrete_controller.runtime import Pair
from systems.b194_joint_reuse_value.runtime import execute as reference
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,parse_page_ids,bm
from systems.b156_native_source_clean_policy.native import read,atomic,retrieve_chunks
from systems.b223_identity_search_calibration.run import ROOT,SOURCE
HERE=ROOT/'experiments/b229_identity_planner_cost'
def execute(pair,row,index,mode):
 if mode=='reference':return reference(pair,row,index,'always_full')
 tick=time.perf_counter();chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']});assert chunks==row['original_chunks'] and scoped==row['policy_chunks'];trace=[];q=row['question'];pair.send(0,VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(scoped),row['candidate_pages'],512);pair.send(1,PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+q,row['candidate_pages'],192);running={0:'joint',1:'locate'};done={}
 while 'joint' not in done or 'ground' not in done:
  ready=wait([pair.conns[i] for i in running])
  for i in list(running):
   if pair.conns[i] not in ready:continue
   stage=running.pop(i);done[stage]=pair.recv(i,stage,trace)[0]
   if stage=='locate':
    ids=parse_page_ids(done[stage],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];pair.send(1,PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);running[1]='ground'
 pair.send(0,BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+done['joint']+'\n\nGrounded visual evidence note:\n'+done['ground'],cap=512);raw=pair.recv(0,'solve',trace)[0];selected=answer(raw).strip() or done['joint'];return dict(answer=selected,joint_answer=done['joint'],gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),response_seconds=time.perf_counter()-tick,trace=trace,online_teacher=False,calls_started=4)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();rows=read(SOURCE/'splits/calibration/generation.jsonl');rows=sorted(rows,key=lambda r:hashlib.sha256(('identity229-cost'+r['id']).encode()).hexdigest())[:32];ranks={r['id']:i for i,r in enumerate(rows)};rows=rows[a.shard_index::a.num_shards];bm.CHUNKS=SOURCE/'splits/calibration/corpus';index=bm.BM25('all');pair=Pair('q35',a.model,list(map(int,a.gpus.split(','))),{})
 try:
  for i in [0,1]:pair.send(i,'','Reply OK.',cap=1)
  for i in [0,1]:pair.recv(i,'warmup',[])
  for row in rows:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records/q35'/name
   if dest.exists():continue
   modes=['reference','identity'] if ranks[row['id']]%2==0 else ['identity','reference'];values={};warm={}
   for phase in ['warmup','measured']:
    for mode in modes:
     v=execute(pair,row,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
   old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration/q35'/name).read_text());known=json.loads((ROOT/'experiments/b223_identity_search_calibration/records/q35'/name).read_text());checks=dict(warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()),reference_cached_parity=values['reference']['answer']==(old['reference_answer'].strip() or old['joint_answer']),identity_cached_parity=values['identity']['answer']==(known['arms']['direct_locate']['answer'].strip() or old['joint_answer']),same_joint=values['identity']['joint_answer']==values['reference']['joint_answer'],four_calls=len(values['identity']['trace'])==4,all_caps512=all(v['max_tokens']<=512 for m in values.values() for v in m['trace']));atomic(dest,dict(id=row['id'],family='q35',source_group_id=row['source_group_id'],modes=values,checks=checks,order=modes,calibration_only=True,confirmation_used=False));assert all(checks.values()),checks;print(json.dumps(dict(id=row['id'],checks=checks)),flush=True)
 finally:pair.close()
if __name__=='__main__':main()
