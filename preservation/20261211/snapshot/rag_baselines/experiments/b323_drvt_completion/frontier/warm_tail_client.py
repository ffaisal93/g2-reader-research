import os,time,requests
from pathlib import Path
from types import SimpleNamespace
root=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
for _ in range(150):
 try:
  if requests.get('http://127.0.0.1:8000/health',timeout=1).status_code==200:break
 except requests.RequestException:pass
 time.sleep(1)
else:raise RuntimeError('Existing teacher not ready; leave ordinary queued owner intact.')
import systems.b156_native_source_clean_policy.teacher as base
base.HERE=root/'experiments/b323_drvt_completion'
base.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',shard_index=0,num_shards=1,input_tag='_warm_tail2',span_preflight=False))
