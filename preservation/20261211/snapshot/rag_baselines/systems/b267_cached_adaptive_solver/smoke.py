import argparse,json,hashlib
from pathlib import Path
import torch
from peft import LoraConfig,get_peft_model
from systems.b267_cached_adaptive_solver.data import HERE,ROOT
from systems.b267_cached_adaptive_solver.core import prepared,target_ids,potential_edit,ab_ids
from systems.b262_cached_visual_selector.train import forced
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 from systems.b138_state_aware_cascade.runner import Reader,MODELS
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--model-root',required=True);a=p.parse_args();family=['q3','q35'][a.index//4];part=a.index%4;action=['A','B'][part//2];rows=sorted([r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='fit' and r['action']==action],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest());row=rows[part%2];reader=Reader(family,str(Path(a.model_root)/MODELS[family]));user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']);targets=[n for n,m in reader.model.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=get_peft_model(reader.model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval()
 for v in model.parameters():
  if v.requires_grad:v.data=v.data.float()
 with model.disable_adapter():state=forced(reader,row,VISUAL_PRIORITY,user)
 target=target_ids(reader,row);x,_=prepared(reader,state,row['question'],row['ground'],target=target,train=True);out=reader.model(**x,return_dict=True);logits=out.logits[0].float();assert logits.shape[0]==len(target);ids=ab_ids(reader);decision=torch.nn.functional.cross_entropy(logits[0,ids][None],torch.tensor([int(action=='B')],device='cuda'));generation=torch.nn.functional.cross_entropy(logits[1:],torch.tensor(target[1:],device='cuda')) if len(target)>1 else decision*0;loss=decision+generation;loss.backward();params=[v for v in model.parameters() if v.requires_grad];norm=sum(float(v.grad.square().sum()) for v in params if v.grad is not None)**.5;assert norm>0 and all(torch.isfinite(v.grad).all() for v in params if v.grad is not None);assert all(v.grad is None for v in model.parameters() if not v.requires_grad);del x,out,logits,loss
 value=potential_edit(reader,state,row['question'],row['ground'],cap=32);assert value['decision_and_answer_tokens']<=32;atomic(HERE/'smoke'/(str(a.index)+'.json'),dict(family=family,id=row['id'],action=action,target_tokens=len(target),finite_nonzero_gradient=norm,base_weights_frozen=True,optimizer_steps=0,potential_edit=value,technical_cap32_only_not_QA_measurement=True,full_experiment_cap512=True));print(json.dumps(dict(family=family,action=action,complete=True)),flush=True)
if __name__=='__main__':main()
