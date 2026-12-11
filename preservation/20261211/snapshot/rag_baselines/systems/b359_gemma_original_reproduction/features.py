import numpy as np
from systems.b359_gemma_original_reproduction.common import *

def main(args):
 import torch
 from peft import PeftModel
 from systems.b278_pointwise_source_choice.run import prefix_only
 todo=[('features','critic',r) for r in critic_rows()]+[('policy_features','policy',r) for r in policy_rows()]
 assigned=todo[args.worker::args.workers]
 if all((HERE/cat/stem(r)).exists() for cat,_,r in assigned):return
 reader=reader_for();folder=HERE/'training'/FAMILY
 adapted=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();adapted.requires_grad_(False)
 head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda:0',dtype=torch.float32)
 head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda:0',weights_only=True));head.requires_grad_(False)
 for category,actorcategory,row in assigned:
  path=HERE/category/stem(row)
  if path.exists():continue
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
  a=json.loads((HERE/actorcategory/stem(row)).read_text());assert a['complete']
  bodies=list(dict.fromkeys(a['answers'][arm] for arm in CRITIC_ARMS));indices={arm:bodies.index(a['answers'][arm]) for arm in CRITIC_ARMS}
  with adapted.disable_adapter():state=prefix_only(reader,*source_prefix(row))[1]
  capture={};hook=head.register_forward_pre_hook(lambda m,x:capture.update(h=x[0].detach().float().cpu().numpy().copy()))
  arrays={}
  try:
   with torch.inference_mode():
    for feature in ['adapted','frozen']:
     hidden=[]
     for body in bodies:
      if feature=='frozen':
       with adapted.disable_adapter():forward(reader,head,state,row['question'],body)
      else:forward(reader,head,state,row['question'],body)
      hidden.append(capture['h'])
     arrays[feature]=np.asarray(hidden);assert np.isfinite(arrays[feature]).all()
  finally:hook.remove();del state
  tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**arrays);tmp.replace(path.with_suffix('.npz'))
  atomic(path,dict(id=row['id'],unique_answers=bodies,arm_indices=indices,feature_sha256=sha(path.with_suffix('.npz')),
   adapter_sha256=sha(folder/'adapter/adapter_model.safetensors'),actor_sha256=sha(HERE/actorcategory/stem(row)),original_input_sha256=a['original_input_sha256']))
