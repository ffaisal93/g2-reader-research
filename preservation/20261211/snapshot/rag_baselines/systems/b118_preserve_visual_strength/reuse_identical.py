#!/usr/bin/env python3
"""Reuse frozen judgments only for byte-identical answers, with provenance."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'experiments/b116_simple_preserving_solver/full/q35'
records={r['id']:r for p in (source/'records').glob('*.json') for r in [json.loads(p.read_text())]}
judges={r['question_id']:(r,p) for p in (source/'judgments').glob('*.json') for r in [json.loads(p.read_text())]}
for arm in ['b47_preserve_raw','base_source_patch']:
    folder=ROOT/('experiments/b118_preserve_visual_strength/pilot/'+arm)
    output=folder/'judgments'; output.mkdir(parents=True,exist_ok=True)
    count=0
    for path in (folder/'records').glob('*.json'):
        row=json.loads(path.read_text()); qid=row['id']
        if row['answer']!=records[qid]['answer']: continue
        dest=output/('b118_'+arm+'__'+qid+'.json')
        if dest.exists(): continue
        original,original_path=judges[qid]
        result=dict(original)
        result['arm']='b118_'+arm
        result['cache_provenance']={'reason':'candidate answer is byte-identical to frozen B116 answer',
                                  'source_judgment':str(original_path),
                                  'answer_sha256':hashlib.sha256(row['answer'].encode()).hexdigest()}
        temporary=dest.with_suffix('.tmp'); temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); temporary.replace(dest)
        count+=1
    print(json.dumps({'arm':arm,'reused_identical_answer_judgments':count}))
