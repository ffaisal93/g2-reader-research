"""Small full-document graph-building pilot on all three local reader families."""
import argparse,asyncio,json,os
from systems.b333_g2_reader.bootstrap import ROOT,HERE
from systems.b333_g2_reader.backend import Runtime
from systems.b333_g2_reader.graph import build,node_sources
FAMILIES=['q3','q35','gemma4_e4b']


def prepare():
    documents=[json.loads(l) for l in (HERE/'DOCUMENTS.jsonl').open()]
    sizes=[]
    for row in documents:
        p=HERE/'parsed_manifests'/row['dataset']/(row['document']+'.json')
        m=json.loads(p.read_text())
        md=next(HERE/'parsed'/f['path'] for f in m['files'] if f['path'].endswith('.md'))
        listing=next(HERE/'parsed'/f['path'] for f in m['files'] if f['path'].endswith('_content_list.json'))
        elements=json.loads(listing.read_text())
        images=sum(e.get('type') in ['image','table'] and bool(e.get('img_path')) for e in elements)
        estimate=max(1,len(md.read_text())//2700)+images
        if images and estimate>=3:sizes.append((estimate,row))
    ordered=sorted(sizes,key=lambda x:(x[0],x[1]['dataset'],x[1]['document']))
    candidates=[]
    for dataset in sorted({r['dataset'] for _,r in ordered}):
        candidates.append(next(row for _,row in ordered if row['dataset']==dataset))
    candidates.extend(row for _,row in ordered if row not in candidates)
    selected=[]
    for row in candidates:
        nodes=node_sources(row)
        if len(nodes)<3:continue
        selected.append({**row,'node_count':len(nodes)})
        if len(selected)==8:break
    (HERE/'PILOT_DOCUMENTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
    print(json.dumps(selected,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--endpoint');a=p.parse_args()
    if a.phase=='prepare':return prepare()
    rows=[json.loads(l) for l in (HERE/'PILOT_DOCUMENTS.jsonl').open()]
    runtime=Runtime(a.endpoint,FAMILIES[a.task])
    for row in rows[a.worker::8]:asyncio.run(build(row,runtime))


if __name__=='__main__':main()
