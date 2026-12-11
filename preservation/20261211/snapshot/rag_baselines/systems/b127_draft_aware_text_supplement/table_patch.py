#!/usr/bin/env python3
"""Add completed B126/B127 results to the maintained comparison tables."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
target=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
text=target.read_text()
a=json.loads((ROOT/'experiments/b126_b116_text_supplement/RESULTS.json').read_text())
bpath=ROOT/'experiments/b127_draft_aware_text_supplement/RESULTS.json'
b=json.loads(bpath.read_text()) if bpath.exists() else None
assert a['status']=='complete'
methods=[('visual_only_512','B116 visual-only — solver 512','Visual','5; one parallel pair → 4 rounds'),
         ('cached_text384','B116 + text — text 384 / solver 512','Visual + text','6; two parallel pairs → 4 rounds')]
if b is not None:methods.append(('draft_aware_text512','B116 + draft-aware text — text 512 / solver 512','Visual + text','6; two parallel pairs → 4 rounds'))

def scores(f,arm,scope='full'):
    s=b['families'][f] if arm=='draft_aware_text512' else a['families'][f][arm]
    return s if scope=='full' else s['scopes'][scope]

def cells(s):
    return ['{:.2f}% ({})'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete']]

blocks=[]
def excluded(label):
    label=label.replace('*','').lower()
    return 'b116 visual-only — solver 192' in label or ('b116' in label and 'direct base + base b82' in label)

def ranked(heading,header,rows,index):
    start=text.index(header,text.index(heading));end=text.index('\n\n',start)
    old=text[start:end];lines=old.splitlines();values=[[c.strip() for c in l.strip('|').split('|')] for l in lines[2:]]
    values=[r for r in values if not excluded(r[1])]
    assert not any('B112' in r[1] for r in values)
    names={r[1] for r in values};values.extend(r for r in rows if r[1] not in names)
    values.sort(key=lambda r:float(re.search(r'([\d.]+)%',r[index]).group(1)))
    for i,r in enumerate(values,1):r[0]=str(i)
    blocks.append((old,'\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in values])))

full='| Rank | System | EM | Word F1 | Official F1 | Strict | Factual | Complete |'
model='| Rank | System | Framework | EM | Word F1 | Strict | Factual | Complete |'
combined='| Rank | System | Model | Framework | EM | Word F1 | Strict | Factual | Complete |'
for family,title in [('q3','Qwen3'),('q35','Qwen3.5')]:
    ranked('### '+title+'-2B\n',full,[['0',name,'—','—','—']+cells(scores(family,arm)) for arm,name,_,_ in methods],5)
    ranked('## '+title+'-2B results only\n',model,[['0',name,'Base checkpoint; solver 512; no adapters','—','—']+cells(scores(family,arm,'original1514')) for arm,name,_,_ in methods],5)
rows=[]
for f,title in [('q3','Qwen3'),('q35','Qwen3.5')]:
    rows.extend([['0',name+', '+title,'Qwen3-VL-2B' if f=='q3' else 'Qwen3.5-2B','Base checkpoint; solver 512; no adapters','—','—']+cells(scores(f,arm,'original1514')) for arm,name,_,_ in methods])
ranked('## Original 1,514-question evaluation',combined,rows,6)

header='| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |'
for family,title in [('q3','Qwen3-VL-2B'),('q35','Qwen3.5-2B')]:
    start=text.index(header,text.index('### Base-only comparison: '+title));end=text.index('\n\n',start)
    old=text[start:end];lines=old.splitlines()
    values=[[c.strip() for c in l.strip('|').split('|')] for l in lines[2:] if 'Best overall here:' not in l]
    values=[r for r in values if not excluded(r[0])]
    for arm,name,ingest,calls in methods:
        if any(r[0]==name for r in values):continue
        s=scores(family,arm)
        values.append([name,ingest,calls]+['{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete']]+['{:.2f}%'.format(s['average'])])
    values.sort(key=lambda r:float(r[-1].strip('*%')))
    winner=values[-1];best=['**Best overall here: '+winner[0]+'**']+['**'+v.strip('*')+'**' for v in winner[1:]]
    blocks.append((old,'\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in values+[best]])))

print('*** Begin Patch\n*** Update File: '+str(target))
for old,new in sorted(blocks,key=lambda pair:text.index(pair[0])):
    if old==new:continue
    print('@@')
    for l in old.splitlines():print('-'+l)
    for l in new.splitlines():print('+'+l)
print('*** End Patch')
