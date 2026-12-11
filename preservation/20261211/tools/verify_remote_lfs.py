"""Independently download and hash every LFS object, retaining at most one at a time."""
from pathlib import Path
import argparse,hashlib,json,re,subprocess
H=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('verification_clone',type=Path);a=p.parse_args();repo=a.verification_clone.resolve();branch='archive/draft-refine-20261211';remote='git@github.com:ffaisal93/g2-reader-research.git'
def run(args,cwd=None):return subprocess.run(args,cwd=cwd,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout
if not repo.exists():print(run(['git','clone','--bare','--single-branch','--branch',branch,remote,str(repo)]),flush=True)
else:run(['git','fetch','origin',branch+':refs/heads/'+branch],repo)
commit=run(['git','rev-parse','refs/heads/'+branch],repo).strip();run(['git','fsck','--no-dangling'],repo)
paths=run(['git','ls-tree','-r','--name-only',commit,'preservation/20261211'],repo).splitlines();results=[]
for path in paths:
 # Large artifacts and the explicitly LFS-tracked inventory/member manifest.
 if '/artifacts/' not in path and path not in ['preservation/20261211/manifests/inventory.json','preservation/20261211/manifests/selected-experiments.json']:continue
 pointer=run(['git','show',commit+':'+path],repo)
 if not pointer.startswith('version https://git-lfs.github.com/spec/v1'):raise RuntimeError('Expected LFS pointer: '+path)
 oid=re.search(r'oid sha256:([0-9a-f]{64})',pointer).group(1);size=int(re.search(r'size (\d+)',pointer).group(1))
 run(['git','lfs','fetch','--include='+path,'--exclude=','origin',commit],repo)
 obj=repo/'lfs/objects'/oid[:2]/oid[2:4]/oid;h=hashlib.sha256()
 with obj.open('rb') as stream:
  for b in iter(lambda:stream.read(8*2**20),b''):h.update(b)
 assert obj.stat().st_size==size and h.hexdigest()==oid,path
 results.append(dict(path=path,sha256=oid,bytes=size,download_verified=True));obj.unlink()
 print('Remote download verified:',path,size,flush=True)
(H/'manifests/remote_verification.json').write_text(json.dumps(dict(repository=remote,branch=branch,commit=commit,all_lfs_objects_downloaded_and_hashed=True,objects=results),indent=2)+'\n')
print('ALL REMOTE LFS OBJECTS VERIFIED',len(results),flush=True)
