"""Recover public weights at recorded revisions and verify exact local bytes."""
import argparse,hashlib,json
from pathlib import Path
from huggingface_hub import hf_hub_download
HERE=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--models',nargs='*');a=p.parse_args()
models=json.loads((HERE/'manifests/public_models.json').read_text())
for name,m in models.items():
 if a.models and name not in a.models:continue
 if m.get('missing'):raise RuntimeError('Original model missing: '+name)
 for f in m['files']:
  revision=f.get('recorded_revision')
  if not revision:raise RuntimeError('No recorded revision for '+name+'/'+f['file']+'; recover exact SHA256 rather than assume current main.')
  path=Path(hf_hub_download(repo_id=m['repository'],filename=f['file'],revision=revision,local_dir=str(a.destination/name)))
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for b in iter(lambda:stream.read(16*2**20),b''):h.update(b)
  assert path.stat().st_size==f['bytes'] and h.hexdigest()==f['sha256'],str(path)
 print('Verified',name,flush=True)
