"""Include original direct-tuning evaluation packets and source overlays."""
from pathlib import Path
import json,os
H=Path(__file__).resolve().parents[1];p=H/'manifests/inventory.json';d=json.loads(p.read_text());R=Path(d['source_root'])
if 'original-tuning-evaluation' in d['groups']:raise SystemExit(0)
seen={x for v in d['groups'].values() for x in v};extra=set()
def add(path):
 if not path.exists():return
 if path.is_file():
  if path.suffix not in ['.pyc','.pyo','.lock'] and path.name!='.env':extra.add(str(path.relative_to(R)))
  return
 for parent,dirs,files in os.walk(path):
  dirs[:]=[x for x in dirs if x not in ['.git','__pycache__','.cache']]
  for name in files:
   if name.endswith(('.lock','.pyc','.pyo')):continue
   f=Path(parent)/name
   if f.is_file():add(f)
packet=R/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020'
for name in ['evaluation','tools','frontier','repo_overlay']:add(packet/name)
for f in packet.iterdir():
 if f.suffix.lower() in ['.md','.json','.txt']:add(f)
for parent,dirs,files in os.walk(packet/'data'):
 dirs[:]=[x for x in dirs if x!='assets']
 for name in files:
  if name.endswith(('.json','.jsonl','.csv','.txt','.md','.py')):add(Path(parent)/name)
# Original fine-tuning evaluation images referenced by those immutable inputs.
def images(v):
 if isinstance(v,str) and v.startswith(str(R)) and v.lower().endswith(('.jpg','.png','.jpeg','.pdf','.webp')):add(Path(v))
 elif isinstance(v,dict):
  for x in v.values():images(x)
 elif isinstance(v,list):
  for x in v:images(x)
for rel in list(extra):
 f=R/rel
 if f.suffix=='.jsonl':
  for line in f.open():
   try:images(json.loads(line))
   except json.JSONDecodeError:pass
files=sorted(extra-seen);d['groups']['original-tuning-evaluation']=files;d['statistics']['original-tuning-evaluation']=dict(files=len(files),bytes=sum((R/x).stat().st_size for x in files));p.write_text(json.dumps(d,indent=2)+'\n')
print('Added original tuning evaluation closure:',len(files),'files',flush=True)
