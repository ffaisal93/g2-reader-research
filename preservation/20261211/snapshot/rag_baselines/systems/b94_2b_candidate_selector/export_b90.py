#!/usr/bin/env python3
"""Export accepted B90 training records into the modular candidate-runner schema."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--records',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    rows=[]
    for path in sorted(a.records.glob('*.json')):
        r=json.loads(path.read_text())
        rows.append({'id':r['question_id'],'question_id':r['question_id'],'dataset':r['dataset'],
                     'document_id':r['document_id'],'family_id':r['question_id'],'question':r['question'],
                     'reference_answer':r['reference_answer'],'candidate_pages':r['candidate_pages'],
                     'relevant_page_ids':r['relevant_page_ids'],'source':'b90_balanced_training_teacher',
                     'planning_structure':r['planning_structure'],'answer_cardinality':r['answer_cardinality'],
                     'terminal_operation':r['terminal_operation'],'question_form':r['question_form']})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w') as h:
        for r in rows:h.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps({'records':len(rows),'output':str(a.output)}))
if __name__=='__main__':main()
