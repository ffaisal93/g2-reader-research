#!/usr/bin/env python3
"""Emit a reviewable apply_patch update from completed B125 judgments."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
target=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
text=target.read_text()
result=json.loads((ROOT/'experiments/b125_b108_all_b47/RESULTS.json').read_text())
assert result['status']=='complete'
blocks=[]

def scores(family,scope):
    s=result['families'][family]['scopes'][scope]
    return ['**{:.2f}% ({})**'.format(s[k]['percent'],s[k]['count']) for k in ['correct','factually_correct','complete']]

def change(heading,header,additions,index):
    start=text.index(header,text.index(heading))
    end=text.index('\n\n',start);old=text[start:end];lines=old.splitlines()
    rows=[[c.strip() for c in l.strip('|').split('|')] for l in lines[2:]]
    labels={r[1] for r in rows};rows.extend(r for r in additions if r[1] not in labels)
    rows.sort(key=lambda r:float(re.search(r'([\d.]+)%',r[index]).group(1)))
    for i,r in enumerate(rows,1):r[0]=str(i)
    blocks.append((old,'\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in rows])))

full='| Rank | System | EM | Word F1 | Official F1 | Strict | Factual | Complete |'
model='| Rank | System | Framework | EM | Word F1 | Strict | Factual | Complete |'
combined='| Rank | System | Model | Framework | EM | Word F1 | Strict | Factual | Complete |'
label='**B108 all-B47, shared-SEARCH visual-priority**'
framework='B47 direct/SEARCH/LOCATE/visual GROUND/text GROUND/SOLVE; no B82 adapters'
for family,title in [('q3','Qwen3'),('q35','Qwen3.5')]:
    change('### '+title+'-2B\n',full,[['0',label,'—','—','—']+scores(family,'full2271')],5)
    change('## '+title+'-2B results only\n',model,[['0',label,framework,'—','—']+scores(family,'original1514')],5)
rows=[]
for f,title in [('q3','Qwen3'),('q35','Qwen3.5')]:
    rows.append(['0',label[:-2]+', '+title+'**','Qwen3-VL-2B' if f=='q3' else 'Qwen3.5-2B',framework,'—','—']+scores(f,'original1514'))
change('## Original 1,514-question evaluation',combined,rows,6)

header='| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |'
for family,title in [('q3','Qwen3-VL-2B'),('q35','Qwen3.5-2B')]:
    start=text.index(header,text.index('### B47-based comparison: '+title))
    end=text.index('\n\n',start);old=text[start:end];lines=old.splitlines()
    rows=[[c.strip() for c in l.strip('|').split('|')] for l in lines[2:] if 'Best completed overall here:' not in l]
    s=result['families'][family]
    if not any(r[0]=='B108: B47 in every LLM role' for r in rows):
        rows.append(['B108: B47 in every LLM role','Visual + text','6; two parallel pairs → 4 rounds']+['{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete']]+['{:.2f}%'.format(s['average'])])
    rows.sort(key=lambda r:float(r[-1].strip('*%')))
    winner=rows[-1]
    best=['**Best completed overall here: '+winner[0]+'**']+['**'+v+'**' for v in winner[1:]]
    blocks.append((old,'\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in rows+[best]])))

old=next(l for l in text.splitlines() if l.startswith('**Pending addition:** B108 with B47'))
new='**B108 all-B47 evaluation is complete:** both model families have 2,271 predictions and frozen-judge evaluations. Every LLM role uses the corresponding B47 checkpoint, with no B82 adapters. Original B108 stage budgets are retained. Artifacts: `experiments/b125_b108_all_b47/RESULTS.md`, `RESULTS.json`, and `MANIFEST.json`.'
blocks.append((old,new))
print('*** Begin Patch\n*** Update File: '+str(target))
for old,new in sorted(blocks,key=lambda b:text.index(b[0])):
    if old==new:continue
    print('@@')
    for l in old.splitlines():print('-'+l)
    for l in new.splitlines():print('+'+l)
print('*** End Patch')
