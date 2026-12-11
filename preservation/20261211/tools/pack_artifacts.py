"""Stream checksummed tar+zstd archives into bounded LFS files; source is read-only."""
import argparse, concurrent.futures, hashlib, io, json, os, subprocess, tarfile, threading
from collections import deque
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
CHUNK=900*1024*1024
class Reader:
 def __init__(self,f):self.f=f;self.hash=hashlib.sha256()
 def read(self,n=-1):
  b=self.f.read(n);self.hash.update(b);return b

def pack(item,root,prefix="rag_baselines"):
 prefix=prefix.strip("/")
 def archive_name(rel):return (prefix+"/" if prefix else "")+rel
 group,files=item;manifest=HERE/'manifests'/(group+'.json')
 if manifest.exists():
  old=json.loads(manifest.read_text())
  if all((HERE/p['path']).exists() and (HERE/p['path']).stat().st_size==p['bytes'] for p in old['chunks']):
   print('Already complete:',group,flush=True);return
 chunks=[];fail=[]
 proc=subprocess.Popen(['zstd','-T2','-3','-q','-c'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 def drain():
  try:
   out=None;count=0;idx=0;h=None;name=None
   while True:
    b=proc.stdout.read(4*1024*1024)
    if not b:break
    while b:
     if out is None:
      name=HERE/'artifacts'/('%s.tar.zst.part%04d'%(group,idx));out=name.open('wb');h=hashlib.sha256();count=0
     part=b[:CHUNK-count];b=b[len(part):];out.write(part);h.update(part);count+=len(part)
     if count==CHUNK:
      out.close();chunks.append(dict(path=str(name.relative_to(HERE)),bytes=count,sha256=h.hexdigest()));out=None;idx+=1
   if out:
    out.close();chunks.append(dict(path=str(name.relative_to(HERE)),bytes=count,sha256=h.hexdigest()))
  except BaseException as e:fail.append(repr(e));proc.kill()
 t=threading.Thread(target=drain);t.start();members=[];contents={}
 def preload(rel):
  path=root/rel;before=path.stat()
  return rel,before,path.read_bytes() if before.st_size<=32*1024*1024 else None
 def prefetched():
  with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
   pending=deque()
   for rel in files:
    pending.append(pool.submit(preload,rel))
    if len(pending)>=24:yield pending.popleft().result()
   for future in pending:yield future.result()
 try:
  with tarfile.open(fileobj=proc.stdin,mode='w|',dereference=True) as tar:
   for i,(rel,before,payload) in enumerate(prefetched()):
    path=root/rel;info=tar.gettarinfo(str(path),arcname=archive_name(rel))
    if not info.isfile():raise RuntimeError('Not a regular file: '+rel)
    info.uid=info.gid=0;info.uname=info.gname='';info.pax_headers={}
    link=None
    if info.size<=32*1024*1024:
     checksum=hashlib.sha256(payload).hexdigest();key=(len(payload),checksum)
     link=contents.get(key)
     if link:
      info.type=tarfile.LNKTYPE;info.linkname=link;info.size=0;tar.addfile(info)
     else:
      tar.addfile(info,io.BytesIO(payload));contents[key]=info.name
    else:
     with path.open('rb') as f:
      reader=Reader(f);tar.addfile(info,reader)
     checksum=reader.hash.hexdigest()
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed during preservation: '+rel)
    members.append(dict(path=archive_name(rel),bytes=before.st_size,sha256=checksum,**({'hardlink_to':link} if link else {})))
    if i%5000==0:print(group,i,'/',len(files),flush=True)
  proc.stdin.close();t.join();rc=proc.wait()
  if rc or fail:raise RuntimeError((rc,fail))
 except BaseException:
  proc.kill();t.join();raise
 tmp=manifest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(group=group,compression='zstd',tar_prefix=prefix,chunks=chunks,members=members),indent=2)+'\n');tmp.replace(manifest)
 print('Completed',group,len(members),'files',sum(x['bytes'] for x in chunks),'compressed bytes',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
 inv=json.loads((HERE/'manifests/inventory.json').read_text());root=Path(inv['source_root'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  list(pool.map(lambda pair:pack(pair,root),inv['groups'].items()))
 print('ALL ARCHIVES COMPLETE',flush=True)
