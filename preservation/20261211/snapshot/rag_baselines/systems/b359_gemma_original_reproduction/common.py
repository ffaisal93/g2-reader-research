"""Method-matched replication of B309/B311/B312/B313/B327 for later models."""
import hashlib,json,os,time
from pathlib import Path
from systems.b349_updated_refine_suite.common import ROOT,read,atomic,sha,stem
from systems.b339_complete_model_suite.common import MODELS as REGISTRY
BASE=ROOT/'experiments/b359_gemma_original_reproduction'
FAMILY=os.environ.get('MATCH_FAMILY','gemma4_e4b')
assert FAMILY=='gemma4_e4b'
HERE=BASE/('replay' if os.environ.get('GEMMA_REPRO_TRACK')=='replay' else 'fresh')/FAMILY
MODELS={k:dict(v,old=False) for k,v in REGISTRY.items()}
CRITIC_ARMS=['joint','text','refined','fusion']
OPTIONS=['visual_expert','fusion','dr_visual','dr_visual_text']
POLICY_ARMS=CRITIC_ARMS+['visual','dr_visual','dr_visual_text','visual_expert']
KEYS=['correct','factually_correct','complete']
def model_path(f=FAMILY):return ROOT.parent/'models'/MODELS[f]['directory']
def config_path(f=FAMILY):return HERE/'frozen'/ (f+'.json')
def policy_path(f=FAMILY):return HERE/'frozen'/(f+'_policy.json')
def critic_rows():return read(BASE/'CRITIC_INPUTS.jsonl')
def policy_rows():return read(BASE/'POLICY_INPUTS.jsonl')
def source_prefix(row):
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context
 return VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages']

def reader_for(training=False):
 from systems.b138_state_aware_cascade.runner import Reader
 if FAMILY=='gemma4_e4b':return Reader('gemma4_e4b',str(model_path()))
 import torch
 from transformers import AutoModelForImageTextToText,AutoProcessor
 devices=4 if training else int(os.environ.get('MATCH_READER_GPUS','4'))
 assert torch.cuda.device_count()==devices
 reader=Reader.__new__(Reader);reader.family='q3';torch.set_num_threads(4)
 reader.processor=AutoProcessor.from_pretrained(model_path(),local_files_only=True)
 reader.model=AutoModelForImageTextToText.from_pretrained(model_path(),local_files_only=True,dtype=torch.bfloat16,
  attn_implementation='sdpa',device_map='balanced',max_memory={i:'40GiB' if devices==4 else '54GiB' for i in range(devices)}).eval()
 found=[(n,m) for n,m in reader.model.named_modules() if n.endswith('language_model.norm')];assert len(found)==1
 reader.norm_name,reader.norm=found[0];reader.events={}
 assert all(str(x) not in ['cpu','disk'] for x in reader.model.hf_device_map.values())
 return reader

def forward(reader,head,state,question,answer,training=False):
 # Identical original verification instruction and norm readout. Only move the
 # final representation to the head device for the sharded32B model.
 from systems.b339_complete_model_suite.critic import forward as apply
 return apply(reader,head,state,question,answer,training=training)
