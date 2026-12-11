#!/usr/bin/env python3
"""Emit an apply_patch update for the existing ranked result tables."""
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
target=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
text=target.read_text()
results=json.loads((ROOT/'experiments/b121_b116_component_matrix/RESULTS.json').read_text())
assert results['status']=='complete'


def additions(family,scope,layout):
    rows=[]
    for kind in ['base','trained']:
        for direct in ['base','b47']:
            # Original base-only solver-192 baseline is excluded from final tables.
            if direct=='base' and kind=='base':continue
            arm=family+'_direct_'+direct+'_b82_'+kind
            scores=results['arms'][arm]['scopes'][scope]
            assert scores['n']==(2271 if scope=='full2271' else 1514)
            label='**B116: direct '+('B47' if direct=='b47' else 'base')+' + '+kind+' B82**'
            framework='Direct '+('B47' if direct=='b47' else 'base')+'; '+kind+' SEARCH/LOCATE/GROUND/SOLVE; preserving prompt'
            vals=['**{:.2f}% ({})**'.format(scores[k]['percent'],scores[k]['count']) for k in ['correct','factually_correct','complete']]
            if layout=='full':row=['0',label,'—','—','—']+vals
            elif layout=='model':row=['0',label,framework,'—','—']+vals
            else:
                label=label[:-2]+', '+('Qwen3' if family=='q3' else 'Qwen3.5')+'**'
                row=['0',label,'Qwen3-VL-2B' if family=='q3' else 'Qwen3.5-2B',framework,'—','—']+vals
            rows.append(row)
    return rows


def change(heading,header,rows,strict_index):
    offset=text.index(heading) if heading else 0
    start=text.index(header,offset)
    end=text.index('\n\n',start)
    old=text[start:end]
    lines=old.splitlines();values=[[c.strip() for c in line.strip().strip('|').split('|')] for line in lines[2:]]
    names={r[1] for r in values}
    values.extend(r for r in rows if r[1] not in names)
    values.sort(key=lambda r:float(re.search(r'([\d.]+)%',r[strict_index]).group(1)))
    for i,row in enumerate(values,1):row[0]=str(i)
    new='\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in values])
    return old,new

full_header='| Rank | System | EM | Word F1 | Official F1 | Strict | Factual | Complete |'
model_header='| Rank | System | Framework | EM | Word F1 | Strict | Factual | Complete |'
combined_header='| Rank | System | Model | Framework | EM | Word F1 | Strict | Factual | Complete |'
blocks=[change('### Qwen3-2B\n',full_header,additions('q3','full2271','full'),5),
        change('### Qwen3.5-2B\n',full_header,additions('q35','full2271','full'),5),
        change('## Qwen3-2B results only\n',model_header,additions('q3','original1514','model'),5),
        change('## Qwen3.5-2B results only\n',model_header,additions('q35','original1514','model'),5),
        change('',combined_header,additions('q3','original1514','combined')+additions('q35','original1514','combined'),6)]
print('*** Begin Patch')
print('*** Update File: '+str(target))
for old,new in sorted(blocks,key=lambda block:text.index(block[0])):
    if old==new:continue
    print('@@')
    for line in old.splitlines():print('-'+line)
    for line in new.splitlines():print('+'+line)
print('*** End Patch')
