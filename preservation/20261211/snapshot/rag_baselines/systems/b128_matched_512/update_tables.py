#!/usr/bin/env python3
"""Generate the four selected comparison tables from completed, measured results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b128_matched_512'
TARGET=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
HEADER='| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |'

def number(s):return float(s.strip().strip('*').rstrip('%'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    result=json.loads((EXP/'RESULTS.json').read_text());assert result['status']=='complete'
    base=json.loads((ROOT/'experiments/b126_b116_text_supplement/RESULTS.json').read_text())
    aware=json.loads((ROOT/'experiments/b127_draft_aware_text_supplement/RESULTS.json').read_text())
    stamp=TARGET.stat().st_mtime_ns;original=TARGET.read_text();text=original
    def table(heading,f,trained):
        nonlocal text
        start=text.index(HEADER,text.index(heading));end=text.index('\n\n',start)
        lines=text[start:end].splitlines()
        old=[[c.strip() for c in l.strip('|').split('|')] for l in lines[2:]]
        def ref(prefix,newname):
            row=next(r[:] for r in old if r[0].strip('*') in [prefix,newname])
            row[0]=newname;return row
        rows=[ref('B47 direct' if trained else 'Base direct','B47 direct' if trained else 'Base direct'),
              ref('VisDoM + B47' if trained else 'VisDoM','VisDoM — B47 reader' if trained else 'VisDoM — base reader')]
        def add(name,s,visual=False):
            assert s['n']==2271
            rows.append([name,'Visual' if visual else 'Visual + text',
                '5; one parallel pair → 4 rounds' if visual else '6; two parallel pairs → 4 rounds']+
                ['{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete']]+['{:.2f}%'.format(s['average'])])
        r=result['families'][f]
        if trained:
            add('B108 all-B47',r['b108_b47512'])
            add('B116 visual-only: B47 draft + base B82',r['b47draft_visual512'],True)
            add('B116 + text: B47 draft + base B82',r['b47draft_text512'])
            add('B116 + draft-aware text: B47 draft + base B82',r['b47draft_aware512'])
        else:
            add('B108',r['b108_base512'])
            add('B116 visual-only',base['families'][f]['visual_only_512'],True)
            add('B116 + text',base['families'][f]['regenerated_text512'])
            add('B116 + draft-aware text',aware['families'][f])
        rows.sort(key=lambda r:number(r[-1]));winner=rows[-1]
        best=['**Best overall by average: '+winner[0]+'**']+['**'+x.strip('*')+'**' for x in winner[1:]]
        new='\n'.join(lines[:2]+['| '+' | '.join(r)+' |' for r in rows+[best]])
        text=text[:start]+new+text[end:]
    for f,title in [('q3','Qwen3-VL-2B'),('q35','Qwen3.5-2B')]:
        table('### Base-only comparison: '+title,f,False)
        table('### B47-based comparison: '+title,f,True)
    lines=text.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('B112, the original base-model'):
            lines[i]='B112 and the original base-model solver-192 baseline are excluded from final comparisons. The leading four tables use the selected 512-token B108/B116 protocol; older budget-specific results below are retained as history.'
        elif line.startswith('All rows below cover the full 2,271-question'):
            lines[i]='All rows below cover the full 2,271-question VisDoMBench evaluation. Systems are sorted by ascending average: (Strict + Factual + Complete) / 3. In all B108/B116 rows in the leading four tables, text GROUND and final SOLVE use 512 maximum output tokens, with thinking off. Cached direct drafts and upstream visual stages are unchanged. Direct-model and VisDoM rows retain their measured reference settings; VisDoM uses its released reader/fusion budgets.'
        elif line.startswith('The new missing-only text rows retain'):
            lines[i]='B116 + text uses the missing-information-only preserving solver. B116 + draft-aware text additionally supplies the direct draft to text GROUND. In the B47-based B116 rows, only the direct draft uses trained B47; all B82 evidence roles and the final solver use base. B108 all-B47 uses B47 in every role. These prompts were developed using prior benchmark diagnostics.'
        elif line.startswith('The draft-aware text-grounding variant uses'):
            lines[i]='The matched 512-token B47-draft and B108 evaluations are complete. Measured scores, paired base-draft comparisons, protocol and raw records are in `experiments/b128_matched_512/RESULTS.md`, `RESULTS.json`, and `MANIFEST.json`. The earlier base-draft B116 results are in `experiments/b126_b116_text_supplement` and `experiments/b127_draft_aware_text_supplement`. Historical 384-token results are not relabeled as 512-token results.'
        elif line.startswith('These rows also cover all 2,271 questions.'):
            lines[i]='These rows also cover all 2,271 questions. B47 direct and VisDoM use the trained B47 reader. B108 all-B47 uses B47 in every role. Each B116 row below uses a B47 direct draft with base B82 evidence and a base final solver; no separately trained B82 adapters are used. Text and final solver limits are 512 for the matched B108/B116 comparisons.'
    text='\n'.join(lines)+'\n'
    assert not any(l.startswith('|') and 'B112' in l for l in text.splitlines())
    for block in text.split('\n\n'):
        ls=[l for l in block.splitlines() if l.startswith('|')]
        if len(ls)>2:assert len({len(l.strip('|').split('|')) for l in ls})==1,ls[0]
    if args.apply:
        assert TARGET.stat().st_mtime_ns==stamp,'Result document changed while rendering; rerun safely'
        backup=EXP/'TABLE_BEFORE_MATCHED_UPDATE.md'
        if not backup.exists():backup.write_text(original)
        tmp=TARGET.with_suffix('.b128.tmp');tmp.write_text(text);tmp.replace(TARGET)
        print('Updated four measured comparison tables:',TARGET)
    else:print(text)

if __name__=='__main__':main()
