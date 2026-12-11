"""Save public-model identities, cached revisions and exact local file fingerprints."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil
HERE=Path(__file__).resolve().parents[1];ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/models')
MODELS={'Qwen-Qwen3-VL-2B-Instruct':'Qwen/Qwen3-VL-2B-Instruct','Qwen-Qwen3-VL-32B-Instruct':'Qwen/Qwen3-VL-32B-Instruct','Qwen-Qwen3.5-2B':'Qwen/Qwen3.5-2B','Qwen-Qwen3.5-4B':'Qwen/Qwen3.5-4B','Qwen-Qwen3.5-27B':'Qwen/Qwen3.5-27B','google-gemma-4-E4B-it':'google/gemma-4-E4B-it','bge-base-en-v1.5':'BAAI/bge-base-en-v1.5','vidore-colqwen2-v0.1':'vidore/colqwen2-v0.1','vidore-colqwen2-base':'vidore/colqwen2-base'}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*2**20),b''):h.update(b)
 return h.hexdigest()
def one(pair):
 local,repo=pair;path=ROOT/local;out=[]
 if not path.exists():return local,dict(repository=repo,missing=True)
 for f in sorted(path.iterdir()):
  if not f.is_file() or f.name.startswith('.'):continue
  metadata=path/'.cache/huggingface/download'/(f.name+'.metadata');cached=metadata.read_text().splitlines() if metadata.exists() else []
  row=dict(file=f.name,bytes=f.stat().st_size,sha256=digest(f))
  if len(cached)>=2:row.update(recorded_revision=cached[0],recorded_etag=cached[1])
  out.append(row)
  if f.suffix!='.safetensors' and f.stat().st_size<30*2**20:
   dest=HERE/'model-metadata'/local/f.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
 revisions=sorted(set(r['recorded_revision'] for r in out if 'recorded_revision' in r))
 print('Fingerprinted',local,'revisions:',revisions,flush=True)
 return local,dict(repository=repo,local_path=str(path),recorded_revisions=revisions,files=out)
with ThreadPoolExecutor(max_workers=4) as pool:result=dict(pool.map(one,MODELS.items()))
(HERE/'manifests/public_models.json').write_text(json.dumps(result,indent=2)+'\n')
