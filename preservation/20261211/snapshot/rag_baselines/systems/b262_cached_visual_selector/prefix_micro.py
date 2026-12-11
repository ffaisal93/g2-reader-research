"""Can frozen-prefix teacher forcing accelerate TRAINING without changing its context?"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from systems.b262_cached_visual_selector.smoke import ROOT,SOURCE,BANK,HERE,capture,inputs,ab_ids
from systems.b262_cached_visual_selector.train import forced
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 from systems.b138_state_aware_cascade.runner import Reader,MODELS
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--model-root',required=True);a=p.parse_args();family=['q3','q35'][a.index//4];row=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('cache-query262'+r['id']).encode()).hexdigest())[a.index%4];reader=Reader(family,str(Path(a.model_root)/MODELS[family]));old=json.loads((BANK/'states/fit'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')).read_text());row=dict(row,draft=old['joint_answer']);user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']);start=time.perf_counter();value,state=capture(reader,VISUAL_PRIORITY,user,row['candidate_pages']);actual_seconds=time.perf_counter()-start;assert value['answer']==row['draft'];eos=reader.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);actual_ids=state['sequence'][0].tolist();actual_ids=actual_ids[:-1] if actual_ids[-1] in eos else actual_ids;ids=ab_ids(reader)
 def probe(state):
  x=inputs(reader,state,row['question'],old['stages']['ground']['answer'],old['reference_answer'])
  with torch.no_grad():logits=reader.model(**x,return_dict=True).logits[0,-1,ids].float();prob=torch.softmax(logits,-1).cpu().numpy()
  return prob
 actual=probe(state);del state;start=time.perf_counter();state=forced(reader,row,VISUAL_PRIORITY,user);torch.cuda.synchronize();forced_seconds=time.perf_counter()-start;forced_ids=state['sequence'][0,:-1].tolist();teacher=probe(state);difference=float(np.max(np.abs(actual-teacher)));atomic(HERE/'prefix_equivalence'/family/(row['id']+'.json'),dict(id=row['id'],family=family,fit_only=True,actual_prefix_token_ids_exact=actual_ids==forced_ids,actual_probability=actual.tolist(),forced_probability=teacher.tolist(),max_probability_difference=difference,choice_exact=int(actual.argmax())==int(teacher.argmax()),actual_draft_wall_seconds=actual_seconds,forced_prefix_wall_seconds=forced_seconds,training_acceleration_control_only=True,no_end_to_end_serving_claim=True));print(json.dumps(dict(family=family,difference=difference,tokens_exact=actual_ids==forced_ids)),flush=True)
if __name__=='__main__':main()
