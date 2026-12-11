"""Report high-confidence credential signatures without exposing matched values."""
import json,re,sys
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
PATTERNS={
 'github_token':re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,})'),
 'huggingface_token':re.compile(rb'\bhf_[A-Za-z0-9]{30,}'),
 'openai_token':re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}'),
 'private_key':re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----'),
}
def scan(p):
 if p.suffix.lower() not in {'.py','.sh','.json','.jsonl','.yaml','.yml','.toml','.md','.txt','.csv','.env','.sbatch','.ipynb','.tex','.def'}:return []
 if p.stat().st_size>50*2**20:return []
 data=p.read_bytes();found=[]
 for name,pattern in PATTERNS.items():
  for m in pattern.finditer(data):found.append(dict(path=str(p),line=data[:m.start()].count(b'\n')+1,kind=name))
 return found
files=set()
if '--snapshot-only' not in sys.argv:
 import subprocess
 subprocess.run([sys.executable,str(HERE/'tools/extend_inventory.py')],check=True)
 inv=json.loads((HERE/'manifests/inventory.json').read_text());root=Path(inv['source_root'])
 files.update(root/p for v in inv['groups'].values() for p in v)
files.update(p for p in (HERE/'snapshot').rglob('*') if p.is_file())
findings=[]
with ThreadPoolExecutor(max_workers=24) as pool:
 pending=deque();iterator=iter(sorted(files));done=0
 for p in iterator:
  pending.append(pool.submit(scan,p))
  if len(pending)>=96:
   findings.extend(pending.popleft().result());done+=1
   if done%25000==0:print('Credential scan',done,'/',len(files),flush=True)
 for future in pending:findings.extend(future.result())
(HERE/'manifests'/('snapshot_credential_scan.json' if '--snapshot-only' in sys.argv else 'credential_scan.json')).write_text(json.dumps(dict(files_considered=len(files),findings=findings),indent=2)+'\n')
print('Scanned',len(files),'files; findings:',len(findings),flush=True)
for f in findings:print(f['path'],f['line'],f['kind'])
sys.exit(bool(findings))
