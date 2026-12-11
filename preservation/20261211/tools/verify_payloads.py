"""Validate every decompressed archive member without writing a second data copy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,subprocess,tarfile,threading
HERE=Path(__file__).resolve().parents[1]
def verify(path):
 m=json.loads(path.read_text());expected={f['path']:f for f in m['members']};seen=set();errors=[]
 proc=subprocess.Popen(['zstd','-q','-d','-c'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 def feed():
  try:
   for c in m['chunks']:
    h=hashlib.sha256();f=HERE/c['path'];assert f.stat().st_size==c['bytes']
    with f.open('rb') as stream:
     for b in iter(lambda:stream.read(8*2**20),b''):h.update(b);proc.stdin.write(b)
    assert h.hexdigest()==c['sha256'],str(f)
   proc.stdin.close()
  except BaseException as e:errors.append(repr(e));proc.kill()
 t=threading.Thread(target=feed);t.start()
 try:
  with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
   for info in tar:
    assert (info.isfile() or info.islnk()) and info.name in expected and info.name not in seen,info.name
    row=expected[info.name]
    if info.islnk():
     assert info.linkname in seen and row.get('hardlink_to')==info.linkname
     assert row['sha256']==expected[info.linkname]['sha256'] and row['bytes']==expected[info.linkname]['bytes']
     seen.add(info.name);continue
    seen.add(info.name);assert info.size==row['bytes'];h=hashlib.sha256()
    with tar.extractfile(info) as f:
     for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    assert h.hexdigest()==row['sha256'],info.name
 finally:t.join()
 assert proc.wait()==0 and not errors and seen==set(expected),(m['group'],errors)
 print('Payload verified:',m['group'],len(seen),flush=True)
 return dict(group=m['group'],files=len(seen),bytes=sum(v['bytes'] for v in expected.values()),verified=True)
paths=[]
for p in (HERE/'manifests').glob('*.json'):
 if 'chunks' in json.loads(p.read_text()):paths.append(p)
with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(verify,sorted(paths)))
(HERE/'manifests/payload_verification.json').write_text(json.dumps(dict(all_passed=True,groups=results),indent=2)+'\n')
