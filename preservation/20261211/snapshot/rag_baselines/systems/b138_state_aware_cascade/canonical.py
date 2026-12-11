"""Blind grading: identical question/answer pairs share one judgment across routes/models."""
import argparse,fcntl,hashlib,json
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b138_state_aware_cascade'
FAMILIES=['q3','q35','gemma4_e4b'];ARMS=['direct','text_repair','full','fusion','b116_visual','b108_priority']
def key(qid,answer):return 'cand_'+hashlib.sha256(json.dumps([qid,answer.strip()],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--expected',type=int,choices=[224,320],required=True);a=p.parse_args()
    base=EXP/'canonical';base.mkdir(exist_ok=True);lock=(base/'PREPARATION.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    manifest=base/'MANIFEST.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['questions']==a.expected and old.get('arms')==ARMS:return
    if a.expected==320:assert (EXP/'frozen/READY.json').exists(),'Never prepare confirmation grades before freezing'
    questions=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()];questions=[r for r in questions if a.expected==320 or r['cascade_split']!='confirmation'];assert len(questions)==a.expected
    # This offline grader is the only consumer of the reference answers.
    reference_file=EXP/'data'/('diagnostic_all.jsonl' if a.expected==320 else 'diagnostic_development.jsonl')
    refs={r['question_id']:r for r in map(json.loads,reference_file.read_text().splitlines())}
    routes={};requests={};records=base/'records';records.mkdir(exist_ok=True)
    for family in FAMILIES:
        routes[family]={}
        for arm in ARMS:
            routes[family][arm]=[]
            for r in questions:
                path=EXP/'evaluation'/family/arm/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text());uid=key(r['id'],v['answer']);routes[family][arm].append(uid)
                reference=refs[r['id']];requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':reference['reference_answer'],'dataset':r['dataset'],'source_question_id':r['id']}
                dest=records/(uid+'.json')
                if not dest.exists():dest.write_text(json.dumps({'id':uid,'answer':v['answer'].strip(),'source_question_id':r['id']},ensure_ascii=False)+'\n')
    if a.expected==320:
        lookup={r['id']:r for r in questions}
        for family in FAMILIES:
            timing=list((EXP/'timing'/family).glob('*.json'));assert len(timing)==16,(family,len(timing))
            for path in timing:
                v=json.loads(path.read_text());qid=v['id'];r=lookup[qid]
                for mode in ['always_full','cascade']:
                    text=v[mode]['answer'].strip();uid=key(qid,text);reference=refs[qid]
                    requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':reference['reference_answer'],'dataset':r['dataset'],'source_question_id':qid}
                    dest=records/(uid+'.json')
                    if not dest.exists():dest.write_text(json.dumps({'id':uid,'answer':text,'source_question_id':qid},ensure_ascii=False)+'\n')
    diagnostic=''.join(json.dumps(requests[k],ensure_ascii=False)+'\n' for k in sorted(requests));(base/'diagnostic.jsonl').write_text(diagnostic)
    value={'questions':a.expected,'arms':ARMS,'unique_candidates':len(requests),'requests':sorted(requests),'routes':routes,'judge_arm':'anonymous','method_and_model_identity_hidden':True,'deduplicate':'exact answer after trimming outer whitespace; no semantic rewriting','original_grades_retained':True}
    temp=manifest.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(manifest);print(json.dumps({k:value[k] for k in ['questions','unique_candidates','method_and_model_identity_hidden']}))
if __name__=='__main__':main()
