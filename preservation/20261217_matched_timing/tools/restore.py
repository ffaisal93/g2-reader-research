"""Verify archive chunks and extract the original tree without absolute-path writes."""
import argparse,hashlib,json,os,shutil,subprocess,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('destination',type=Path);p.add_argument('--verify-only',action='store_true');p.add_argument('--groups',nargs='*');a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
for path in sorted((HERE/'manifests').glob('*.json')):
 m=json.loads(path.read_text())
 if 'chunks' not in m:continue
 if a.groups and m['group'] not in a.groups:continue
 chunks=[HERE/c['path'] for c in m['chunks']]
 for c,f in zip(m['chunks'],chunks):
  assert f.stat().st_size==c['bytes'] and digest(f)==c['sha256'],str(f)
 if not a.verify_only:
  proc=subprocess.Popen(['zstd','-q','-d','-c'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
  import threading
  def feed():
   for f in chunks:
    with f.open('rb') as stream:
     for b in iter(lambda:stream.read(8*1024*1024),b''):proc.stdin.write(b)
   proc.stdin.close()
  t=threading.Thread(target=feed);t.start()
  seen=set()
  with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
   for member in tar:
    rel=Path(member.name)
    assert (member.isfile() or member.islnk()) and not rel.is_absolute() and '..' not in rel.parts,member.name
    target=a.destination/rel
    assert target.resolve().is_relative_to(a.destination.resolve()),member.name
    if member.islnk():
     assert member.linkname in seen,member.linkname
     target.parent.mkdir(parents=True,exist_ok=True)
     if target.exists():target.unlink()
     shutil.copyfile(a.destination/member.linkname,target)
     os.chmod(target,member.mode)
     os.utime(target,(member.mtime,member.mtime))
    else:tar.extract(member,path=a.destination)
    seen.add(member.name)
  t.join();assert proc.wait()==0
  for f in m['members']:
   target=a.destination/f['path'];assert target.stat().st_size==f['bytes'] and digest(target)==f['sha256'],str(target)
 print('Verified',m['group'],flush=True)
