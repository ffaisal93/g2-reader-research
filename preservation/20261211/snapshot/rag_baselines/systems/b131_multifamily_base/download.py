#!/usr/bin/env python3
"""Authenticated pinned official checkpoints; secret remains only in memory."""
from __future__ import annotations
import concurrent.futures,json,time
from pathlib import Path
from huggingface_hub import snapshot_download
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'experiments/b131_multifamily_base'
MODELS=json.loads((EXP/'MODELS.json').read_text());(EXP/'downloads').mkdir(exist_ok=True)
TOKEN=Path('/ccs/home/faisalf/keys/hf.txt').read_text().strip()
assert TOKEN and '\n' not in TOKEN

def one(pair):
    f,m=pair;marker=EXP/'downloads'/(f+'.complete.json')
    if marker.exists():return
    for attempt in range(1,5):
        try:
            print('Downloading',f,m['repo'],flush=True)
            # HF-format Ministral weights only; skip duplicate Mistral-format consolidated weights.
            snapshot_download(repo_id=m['repo'],revision=m['revision'],local_dir=m['path'],cache_dir=str(EXP/'runtime/download/hf'),max_workers=4,token=TOKEN,
                allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja','*.py','*.tiktoken'],ignore_patterns=['consolidated.safetensors'])
            p=Path(m['path']);config=json.loads((p/'config.json').read_text())
            assert config['model_type'] in ['smolvlm','mistral3','gemma3','gemma4','internvl']
            index=p/'model.safetensors.index.json'
            shards=set(json.loads(index.read_text())['weight_map'].values()) if index.exists() else {'model.safetensors'}
            assert all((p/s).stat().st_size>0 for s in shards)
            marker.write_text(json.dumps({**m,'family':f,'weight_shards':sorted(shards),'completed_unix':time.time()},indent=2)+'\n')
            print('Ready',f,flush=True);return
        except Exception as e:
            # Never print request objects or headers containing the credential.
            print('Download attempt',attempt,'failed',f,type(e).__name__,flush=True)
            (EXP/'downloads'/(f+'.error.json')).write_text(json.dumps({'attempt':attempt,'error_type':type(e).__name__,'time':time.time()})+'\n')
            if attempt==4:raise RuntimeError('Download failed for '+f) from None
            time.sleep(15*attempt)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for _ in pool.map(one,MODELS.items()):pass
