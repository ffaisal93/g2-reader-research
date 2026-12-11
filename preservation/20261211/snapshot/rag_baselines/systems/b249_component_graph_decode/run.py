import argparse,hashlib,json,os,time
from systems.b249_component_graph_decode.graphs import Manager
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,parse_page_ids
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b191_joint_first_value.collect import ROOT,SOURCE
HERE=ROOT/'experiments/b249_component_graph_decode'
def pipeline(reader,row):
 q=row['question'];v={};v['joint']=reader.generate(VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],512)[0];v['search']=reader.generate(PROMPTS['search'],'Original question: '+q,cap=160)[0];v['locate']=reader.generate(PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+v['search']['answer'],row['candidate_pages'],192)[0];ids=parse_page_ids(v['locate']['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];v['ground']=reader.generate(PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320)[0];v['solve']=reader.generate(BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+v['joint']['answer']+'\n\nGrounded visual evidence note:\n'+v['ground']['answer'],cap=512)[0];return v

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();rows=sorted(read(SOURCE/'splits/calibration/generation.jsonl'),key=lambda r:hashlib.sha256(('component-graph249'+r['id']).encode()).hexdigest())[:8];reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1);manager=Manager(reader.model)
 for row in rows[a.shard_index::a.num_shards]:
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text());values={};warm={};order=['normal','graph'] if a.shard_index%2==0 else ['graph','normal']
  for phase in ['warmup','measured']:
   for mode in order:
    manager.enable(mode=='graph');tick=time.perf_counter();v=pipeline(reader,row);value=dict(stages=v,gpu_seconds=sum(x['generation_gpu_seconds'] for x in v.values()),sequential_response_seconds=time.perf_counter()-tick);(warm if phase=='warmup' else values)[mode]=value
  checks=dict(all_role_parity=all(values['normal']['stages'][k]['answer']==values['graph']['stages'][k]['answer'] for k in values['normal']['stages']),native_cached_joint_parity=values['normal']['stages']['joint']['answer']==old['joint_answer'],native_cached_role_parity=all(values['normal']['stages'][k]['answer']==old['stages'][k]['answer'] for k in ['search','locate','ground','solve']),warmup_parity=all(warm[m]['stages'][k]['answer']==values[m]['stages'][k]['answer'] for m in values for k in values[m]['stages']));atomic(dest,dict(id=row['id'],family=a.family,values=values,checks=checks,graph_modules=manager.stats(),calibration_only=True,model_prompt_precision_and_operator_math_unchanged=True,sequential_stage_probe_not_actual_parallel_cost=True));assert all(checks.values()),checks;print(json.dumps(dict(id=row['id'],family=a.family,checks=checks)),flush=True)
 manager.enable(False)
if __name__=='__main__':main()
