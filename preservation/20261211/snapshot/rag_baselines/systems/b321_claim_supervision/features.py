"""Read-only state extraction for either fixed continuation condition."""
import argparse
import torch
from peft import PeftModel
from systems.b321_claim_supervision.data import condition_root
from systems.b138_state_aware_cascade.runner import Reader
def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',required=True,choices=['span','matched_control']);p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();root=condition_root(a.condition);folder=root/'training'/a.family;assert (folder/'TRAINING_COMPLETE.json').exists();reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();model.requires_grad_(False);head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.eval().requires_grad_(False)
    import systems.b309_all_expert_source_critic.features as features
    features.HERE=root;features.loaded(reader,model,head,a.family,a.shard_index,a.num_shards)
if __name__=='__main__':main()
