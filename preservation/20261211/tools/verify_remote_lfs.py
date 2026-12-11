"""Download and hash LFS objects in bounded batches, with resumable verification."""
from pathlib import Path
import argparse,hashlib,json,re,subprocess
H=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('verification_clone',type=Path);p.add_argument('--batch-size',type=int,default=4);a=p.parse_args();repo=a.verification_clone.resolve();branch='archive/draft-refine-20261211';remote='git@github.com:ffaisal93/g2-reader-research.git'
def run(args,cwd=None):return subprocess.run(args,cwd=cwd,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout
if not repo.exists():print(run(['git','clone','--bare','--single-branch','--branch',branch,remote,str(repo)]),flush=True)
else:run(['git','fetch','origin',branch+':refs/heads/'+branch],repo)
commit=run(['git','rev-parse','refs/heads/'+branch],repo).strip();run(['git','fsck','--no-dangling'],repo)
media=Path(next(line.split('=',1)[1] for line in run(['git','lfs','env'],repo).splitlines() if line.startswith('LocalMediaDir=')))
paths=run(['git','ls-tree','-r','--name-only',commit,'preservation/20261211'],repo).splitlines();objects=[]
for path in paths:
 if '/artifacts/' not in path and path not in ['preservation/20261211/manifests/inventory.json','preservation/20261211/manifests/selected-experiments.json']:continue
 pointer=run(['git','show',commit+':'+path],repo)
 if not pointer.startswith('version https://git-lfs.github.com/spec/v1'):raise RuntimeError('Expected LFS pointer: '+path)
 objects.append(dict(path=path,sha256=re.search(r'oid sha256:([0-9a-f]{64})',pointer).group(1),bytes=int(re.search(r'size (\d+)',pointer).group(1))))
progress_path=H/'manifests/remote_download_progress.json';progress=json.loads(progress_path.read_text()) if progress_path.exists() else {}
remaining=[o for o in objects if progress.get(o['path'],{}).get('sha256')!=o['sha256']]
for start in range(0,len(remaining),a.batch_size):
 batch=remaining[start:start+a.batch_size]
 run(['git','lfs','fetch','--include='+','.join(o['path'] for o in batch),'--exclude=','origin',commit],repo)
 for o in batch:
  oid=o['sha256'];obj=media/oid[:2]/oid[2:4]/oid;h=hashlib.sha256()
  with obj.open('rb') as stream:
   for b in iter(lambda:stream.read(8*2**20),b''):h.update(b)
  assert obj.stat().st_size==o['bytes'] and h.hexdigest()==oid,o['path']
  progress[o['path']]=dict(o,download_verified=True,commit=commit);obj.unlink()
  print('Remote download verified:',o['path'],o['bytes'],flush=True)
 progress_path.write_text(json.dumps(progress,indent=2)+'\n')
results=[progress[o['path']] for o in objects]
(H/'manifests/remote_verification.json').write_text(json.dumps(dict(repository=remote,branch=branch,commit=commit,all_lfs_objects_downloaded_and_hashed=True,objects=results),indent=2)+'\n')
print('ALL REMOTE LFS OBJECTS VERIFIED',len(results),flush=True)
