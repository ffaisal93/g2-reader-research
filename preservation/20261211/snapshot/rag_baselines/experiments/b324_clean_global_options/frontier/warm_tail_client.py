"""Grade the held, disjoint tail owner on the already allocated teacher."""
import time
from pathlib import Path
from types import SimpleNamespace

import requests

for _ in range(150):
    try:
        if requests.get('http://127.0.0.1:8000/health', timeout=1).status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    raise RuntimeError('Teacher unavailable; release the ordinary held owner.')

import systems.b156_native_source_clean_policy.teacher as base

base.HERE = Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b324_clean_global_options')
base.judge(SimpleNamespace(endpoint='http://127.0.0.1:8000/v1/chat/completions',
                           shard_index=0, num_shards=1, input_tag='_warm_tail',
                           span_preflight=False))
