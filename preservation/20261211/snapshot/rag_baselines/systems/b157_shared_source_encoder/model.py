"""Shared, reader-independent source-sufficiency classification prototype."""
import hashlib,json,time
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from systems.b156_native_source_clean_policy.policy import SYSTEM,passages

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b157_shared_source_encoder'
DATA=ROOT/'experiments/b156_native_source_clean_policy/data'
FORMAT='question_draft_and_raw_sources_pair_v1'

def inputs(tokenizer,row):
    first=SYSTEM+'\n\nQuestion:\n'+row['question']+'\n\nReader draft:\n'+row['draft']
    second='Raw retrieved source passages:\n'+passages(row['policy_chunks'])
    value=tokenizer(first,second,return_tensors='pt',return_token_type_ids=False,truncation=False)
    return value,hashlib.sha256(json.dumps([FORMAT,first,second]).encode()).hexdigest()

class Encoder:
    def __init__(self,path,model=None,tokenizer=None):
        self.tokenizer=tokenizer or AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=model if model is not None else AutoModelForSequenceClassification.from_pretrained(path,torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
        self.max_tokens=int(self.model.config.max_position_embeddings)
    def score(self,row):
        tick=time.perf_counter();x,digest=inputs(self.tokenizer,row);n=int(x['input_ids'].shape[1])
        if not row['draft'].strip() or n>self.max_tokens:
            return dict(logit_margin=-1e30,probability_A=0.,gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,input_tokens=n,eligible=False,forward_executed=False,policy_input_sha256=digest,no_source_truncation=True,reason='Empty candidate or unsupported context length: continue')
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            logits=self.model(**x.to('cuda')).logits[0].float();margin=float(logits[1]-logits[0]);prob=float(torch.softmax(logits,0)[1])
        end.record();torch.cuda.synchronize()
        return dict(logit_margin=margin,probability_A=prob,gpu_seconds=start.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-tick,input_tokens=n,eligible=True,forward_executed=True,policy_input_sha256=digest,no_source_truncation=True,score_definition='RETURN logit minus CONTINUE logit; not a calibrated truth probability')
