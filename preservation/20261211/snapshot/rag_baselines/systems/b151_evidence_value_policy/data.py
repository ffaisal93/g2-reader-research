"""Build a late KEEP/CONTINUE policy task from existing clean training traces."""
import hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b151_evidence_value_policy'
SYSTEM=('You control whether to preserve a document-QA draft or run the existing final evidence solver. '
        'You receive the question, draft, visual evidence note, and textual evidence note. '
        'A means keep the draft. B means run the final evidence solver. '
        'Choose B when evidence exposes an error, a missing requested part, or a relevant conflict that solving could address. '
        'Choose A when the draft already covers the question, or the notes add no reliable correction or completion. '
        'This is a computation decision, not a claim that every kept draft is perfect. Return only A or B.')
KEYS=['correct','factually_correct','complete']
def user(row):return ('Original question:\n'+row['question']+'\n\nDraft answer:\n'+row['draft']+'\n\nVisual evidence note:\n'+row['visual']+'\n\nTextual evidence note:\n'+row['text'])
def main():
    from systems.b141_join_controller.learn import notes
    source=ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl';rows=list(map(json.loads,source.read_text().splitlines()));mapping=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        prepared=[]
        for row in rows:
            stem=hashlib.sha256(row['id'].encode()).hexdigest();record=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/family/'records'/(stem+'.json')).read_text());m=mapping[family][row['id']]
            assert key(row['id'],record['first_answer'])==m['first'];assert key(row['id'],record['full_answer'])==m['full']
            grades={}
            for mode in ['first','full']:
                j=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/judgments'/('anonymous__'+m[mode]+'.json')).read_text())['judge'];grades[mode]=[int(j[k]) for k in KEYS]
            visual,text=notes(family,row,record);trace=record.get('trace');fit=row['cascade_split']=='fit'
            prepared.append({'id':row['id'],'question':row['question'],'source_group_id':row['source_group_id'],'cascade_split':row['cascade_split'],'draft':record['first_answer'],'visual':visual,'text':text,'profile':record['profile'],'prefix':record['prefix'],'target':'A' if all(a>=b for a,b in zip(grades['first'],grades['full'])) else 'B','first_score':grades['first'],'full_score':grades['full'],'full_gpu_seconds':sum(v['generation_gpu_seconds'] for v in trace) if trace else None,'solver_gpu_seconds':sum(v['generation_gpu_seconds'] for v in trace if v['stage']=='solve') if trace else None})
        path=HERE/'data'/(family+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in prepared));out[family]={split:{'questions':sum(v['cascade_split']==split for v in prepared),'nonempty_drafts':sum(v['cascade_split']==split and bool(v['draft'].strip()) for v in prepared),'keep_targets':sum(v['cascade_split']==split and bool(v['draft'].strip()) and v['target']=='A' for v in prepared)} for split in ['fit','calibration']}
    (HERE/'DATA_AUDIT.json').write_text(json.dumps({'models':out,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'input_fields':['question','draft','visual','text'],'reference_answers_in_policy_input':False,'full_solver_answer_in_policy_input':False,'target':'Keep iff the draft is no worse in any primary metric than its actual full-pipeline answer; never labels imperfect ties as correct','new_evaluation_records_used':False,'same_fit_question_pool':384,'source_disjoint_calibration_pool':86},indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
