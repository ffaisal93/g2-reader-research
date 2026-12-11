"""Observed-answer scores; no references, future answers, or new QA generation."""
import argparse,hashlib,json,os,time
import torch
from peft import PeftModel
from systems.b292_trained_source_critic.data import HERE
from systems.b292_trained_source_critic.core import score
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b156_native_source_clean_policy.native import read,atomic

def loaded(reader,model,head,family,rank=0,world=8):
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    rows=[r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='validation'];folder=HERE/'training'/family;head_sha=hashlib.sha256((folder/'quality_head.pt').read_bytes()).hexdigest();adapter_sha=hashlib.sha256((folder/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    for r in rows[rank::world]:
        p=HERE/'evaluation'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if p.exists():
            old=json.loads(p.read_text());assert old['head_sha256']==head_sha and old['adapter_sha256']==adapter_sha;continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-40:return
        with model.disable_adapter():_,state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages'])
        answers=dict(r['answers']);full=HERE.parent/'b288_full_reference_controls/records'/family/p.name
        if full.exists():answers['refined']=json.loads(full.read_text())['answer']
        values={};unadapted={};seen={};reused={}
        for arm,answer in answers.items():
            if answer in seen:
                prior=seen[answer];values[arm]=values[prior];unadapted[arm]=unadapted[prior];reused[arm]=prior;continue
            values[arm]=score(reader,head,state,r['question'],answer)
            with model.disable_adapter():unadapted[arm]=score(reader,head,state,r['question'],answer)
            seen[answer]=arm
        atomic(p,dict(id=r['id'],family=family,split='validation',scores=values,trained_head_without_adapter_ablation=unadapted,exact_duplicate_score_reuse=reused,source_snapshot_gpu_seconds=state['copy_gpu_seconds'],head_sha256=head_sha,adapter_sha256=adapter_sha,actual_actor_answers_reused=True,no_qa_reference_in_score=True,early_scores_do_not_see_future_refined_answer=True,no_student_weights_updated=True,not_a_conditional_serving_time=True));del state;print(json.dumps(dict(family=family,id=r['id'],evaluated=True)),flush=True)

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();folder=HERE/'training'/a.family;assert (folder/'TRAINING_COMPLETE.json').exists();reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.eval();loaded(reader,model,head,a.family,a.shard_index,a.num_shards)

if __name__=='__main__':main()
