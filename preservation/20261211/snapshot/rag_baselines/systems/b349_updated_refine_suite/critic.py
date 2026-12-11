from systems.b349_updated_refine_suite.common import *
def core():
 import systems.b339_complete_model_suite.critic as m
 m.MODELS=MODELS;m.model_path=model_path;m.config_path=config_path;m.policy_path=policy_path
 return m
def reader_for(f):return core().reader_for(f)
def forward(*a,**kw):return core().forward(*a,**kw)
def make_pair(f,endpoint):return core().make_pair(f,endpoint)
def source_state(reader,adapted,row,f):
 from systems.b278_pointwise_source_choice.run import prefix_only
 with adapted.disable_adapter():return prefix_only(reader,*prefix_inputs(row,f))[1]


def training_reader_for(f):
 """Four-GPU 32B training replica; downstream checker serving stays two-GPU."""
 if f!='q3vl_32b':return reader_for(f)
 import torch
 from transformers import AutoModelForImageTextToText, AutoProcessor
 from systems.b138_state_aware_cascade.runner import Reader
 assert torch.cuda.device_count()==4
 info=MODELS[f];reader=Reader.__new__(Reader);reader.family=info['base']
 torch.set_num_threads(4)
 reader.processor=AutoProcessor.from_pretrained(model_path(f),local_files_only=True)
 reader.model=AutoModelForImageTextToText.from_pretrained(model_path(f),local_files_only=True,
  dtype=torch.bfloat16,attn_implementation='sdpa',device_map='balanced',
  max_memory={i:'40GiB' for i in range(4)}).eval()
 matches=[(n,m) for n,m in reader.model.named_modules() if n.endswith('language_model.norm')]
 assert len(matches)==1
 reader.norm_name,reader.norm=matches[0];reader.events={}
 assert all(str(d) not in ['cpu','disk'] for d in reader.model.hf_device_map.values())
 return reader
