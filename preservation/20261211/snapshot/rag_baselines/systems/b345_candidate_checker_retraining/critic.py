"""Reuse the verified backend; isolate this process's model/checker registry."""
from systems.b345_candidate_checker_retraining.common import *

def core():
 import systems.b339_complete_model_suite.critic as m
 m.MODELS=MODELS;m.model_path=model_path;m.config_path=config_path;m.policy_path=policy_path
 return m

def reader_for(key):return core().reader_for(key)
def forward(*args,**kwargs):return core().forward(*args,**kwargs)
def make_pair(key,endpoint):return core().make_pair(key,endpoint)
def source_state(reader,adapted,row,key):
 from systems.b278_pointwise_source_choice.run import prefix_only
 with adapted.disable_adapter():return prefix_only(reader,*prefix_inputs(row,key))[1]
