"""Download source-only published MinerU outputs; no models/graphs/answers."""
import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from systems.b333_g2_reader.prepare import HERE, REPO


def request(url):
    for attempt in range(9):
        try:
            return urllib.request.urlopen(url,timeout=90)
        except urllib.error.HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==8:raise
            try:delay=float(error.headers.get('Retry-After',0))
            except (ValueError,TypeError):delay=0
            time.sleep(max(delay,min(300,30*2**attempt)))
        except Exception:
            if attempt==8:raise
            time.sleep(min(120,5*2**attempt))


def fetch(row, revision):
    destination=HERE/'parsed_manifests'/row['dataset']/(row['document']+'.json')
    if destination.exists():
        previous=json.loads(destination.read_text())
        if previous.get('revision')==revision and all((HERE/'parsed'/f['path']).exists() and (HERE/'parsed'/f['path']).stat().st_size==f['bytes'] for f in previous['files']):
            return
    prefix=row['remote_prefix']
    url='https://huggingface.co/api/datasets/'+REPO+'/tree/'+revision+'/'+urllib.parse.quote(prefix,safe='/')+'?recursive=true&limit=1000'
    files=[]
    while url:
        with request(url) as response:
            listing=json.load(response)
            link=response.headers.get('Link','')
        files.extend(item for item in listing if item['type']=='file' and
            (item['path'].endswith('.md') or item['path'].endswith('_content_list.json') or '/images/' in item['path']))
        url=next((part.split('>')[0].strip().lstrip('<') for part in link.split(',') if 'rel="next"' in part),None)
    assert any(f['path'].endswith('_content_list.json') for f in files), prefix
    records=[]
    for item in files:
        target=HERE/'parsed'/item['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists() or target.stat().st_size!=item['size']:
            remote='https://huggingface.co/datasets/'+REPO+'/resolve/'+revision+'/'+urllib.parse.quote(item['path'],safe='/')
            with request(remote) as response:
                data=response.read()
            assert len(data)==item['size'],item['path']
            temporary=target.with_suffix(target.suffix+'.tmp')
            temporary.write_bytes(data);temporary.replace(target)
        records.append(dict(path=item['path'],bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    report={**row,'files':records,'revision':revision,'source_only':True}
    dest=HERE/'parsed_manifests'/row['dataset']/(row['document']+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(dataset=row['dataset'],document=row['document'],files=len(files),bytes=sum(r['bytes'] for r in records))),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=5);a=parser.parse_args()
    rows=[json.loads(l) for l in (HERE/'DOCUMENTS.jsonl').open()]
    if a.limit:rows=rows[:a.limit]
    revision=json.loads((HERE/'PREPARATION.json').read_text())['parsed_revision']
    errors=[]
    def one(row):
        try:fetch(row,revision)
        except Exception as error:
            errors.append(dict(dataset=row['dataset'],document=row['document'],error=type(error).__name__+': '+str(error)))
            print(json.dumps(errors[-1]),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,rows))
    status=dict(requested=len(rows),completed=len(rows)-len(errors),errors=errors,revision=revision)
    (HERE/'FETCH_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)


if __name__=='__main__':main()
