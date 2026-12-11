"""Short cached-source role. Three learned scores, no generated explanation."""
import time
import torch
from systems.b292_trained_source_critic.data import QUERY
from systems.b277_cached_source_fusion.run import prepared
from systems.b175_cached_value_prompt.core import recurrent_assignment

def forward(reader,head,state,question,answer,training=False):
    x,_=prepared(reader,state,QUERY.format(question=question,answer=answer))
    if training and reader.family=='q35':recurrent_assignment(x['past_key_values'])
    captured={}
    def hook(module,inputs,output):captured['hidden']=output[0,-1]
    handle=reader.norm.register_forward_hook(hook)
    try:out=reader.model(**x,return_dict=True)
    finally:handle.remove()
    logits=head(captured['hidden'].to(dtype=head.weight.dtype));del out,x
    return logits

def score(reader,head,state,question,answer):
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record()
    with torch.inference_mode():logits=forward(reader,head,state,question,answer)
    probabilities=torch.sigmoid(logits).cpu().tolist();end.record();torch.cuda.synchronize()
    return dict(quality_probabilities=probabilities,minimum_quality=min(probabilities),gpu_seconds=start.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-tick,no_new_image_encoding=True,source_cache_copy_in_timing=True,generated_tokens=0)
