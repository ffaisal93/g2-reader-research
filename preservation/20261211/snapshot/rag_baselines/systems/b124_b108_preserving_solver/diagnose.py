#!/usr/bin/env python3
"""Paired diagnosis of the B108/B116 solver bridge, without new generations."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/b108_b116_bridge'

def load(p,key='id'):
    return {r[key]:r for f in p.glob('*.json') for r in [json.loads(f.read_text())]}

def main():
    diagnostic={r['question_id']:r for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open() for r in [json.loads(l)]}
    out={'scope':'same 200 development questions per family, 512-token final solvers','families':{}}
    cases=[]
    for family in ['q3','q35']:
        paths={'b108':ROOT/('experiments/b124_b108_preserving_solver/pilot/'+family+'/original'),
               'b116':ROOT/('experiments/b123_supported_preservation/pilot_solver512/'+family+'/original_visual'),
               'hybrid':ROOT/('experiments/b124_b108_preserving_solver/pilot/'+family+'/preserving')}
        records={a:load(p/'records') for a,p in paths.items()}
        judges={a:load(p/'judgments','question_id') for a,p in paths.items()}
        ids=set(records['b108']);assert len(ids)==200
        assert all(set(r)==ids for r in list(records.values())+list(judges.values()))
        groups={'b108_only':[],'b116_only':[],'both_correct':[],'both_wrong':[]}
        rows=[]
        for q in sorted(ids):
            j={a:v[q]['judge'] for a,v in judges.items()};r={a:v[q] for a,v in records.items()}
            a=j['b108']['correct'];b=j['b116']['correct']
            group=('both_correct' if b else 'b108_only') if a else ('b116_only' if b else 'both_wrong')
            groups[group].append(q)
            row={'id':q,'family':family,'dataset':r['b108']['dataset'],'group':group,
                'question':r['b108']['question'],'reference_answer':diagnostic[q]['reference_answer'],
                'answers':{a:v['answer'] for a,v in r.items()},'judges':j,
                'direct_draft':r['b108']['direct_answer_draft'],'visual_note':r['b108']['visual_evidence'],
                'text_note':r['b108']['text_evidence'],'b116_visual_note':r['b116']['evidence'],
                'same_direct_draft':r['b108']['direct_answer_draft']==r['b116']['direct_answer_draft'],
                'same_visual_note':r['b108']['visual_evidence']==r['b116']['evidence'],
                'source_pages':diagnostic[q]['candidate_pages']}
            rows.append(row)
        stats={'n':200,'same_direct_draft':sum(r['same_direct_draft'] for r in rows),'same_visual_note':sum(r['same_visual_note'] for r in rows),
            'groups':{g:{'n':len(qq),'hybrid_correct':sum(judges['hybrid'][q]['judge']['correct'] for q in qq)} for g,qq in groups.items()},
            'systems':{a:{'correct':sum(v[q]['judge']['correct'] for q in ids),'factual':sum(v[q]['judge']['factually_correct'] for q in ids),'complete':sum(v[q]['judge']['complete'] for q in ids),
                'complete_but_incorrect':sum(v[q]['judge']['complete'] and not v[q]['judge']['correct'] for q in ids),
                'complete_but_factually_wrong':sum(v[q]['judge']['complete'] and not v[q]['judge']['factually_correct'] for q in ids)} for a,v in judges.items()}}
        out['families'][family]=stats
        (OUT/family).mkdir(parents=True,exist_ok=True)
        (OUT/family/'ALL_CASES.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        for group in groups:
            wanted=[r for r in rows if r['group']==group and (r['judges']['hybrid']['correct'] if group=='both_wrong' else not r['judges']['hybrid']['correct'])]
            wanted.sort(key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
            seen=set();selected=[]
            for r in wanted:
                if r['dataset'] not in seen:selected.append(r);seen.add(r['dataset'])
                if len(selected)==2:break
            cases+=selected
    (OUT/'SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
    (OUT/'AUDIT_CASES.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
