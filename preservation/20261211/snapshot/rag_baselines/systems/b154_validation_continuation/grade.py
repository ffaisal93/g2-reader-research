"""Anonymous primary scoring of all frozen policies and cheap native controls."""
import hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b154_validation_continuation';MODES=['always_reference','adaptive','direct_512','text_512','fusion_control'];FAMILIES=['q3','q35','gemma4_e4b']
def main():
    rows=list(map(json.loads,(HERE/'native_confirmation/generation.jsonl').read_text().splitlines()));refs={r['question_id']:r for r in map(json.loads,(HERE/'native_confirmation/diagnostic.jsonl').read_text().splitlines())};base=HERE/'confirmation/canonical';(base/'records').mkdir(parents=True,exist_ok=True);(base/'judgments').mkdir(exist_ok=True);jobs={}
    for family in FAMILIES:
        for r in rows:
            value=json.loads((HERE/'confirmation/timing'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());assert value['id']==r['id']
            for mode in MODES:
                text=value[mode]['answer'];uid=key(r['id'],text);jobs[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']};(base/'records'/(uid+'.json')).write_text(json.dumps({'id':uid,'answer':text.strip()},ensure_ascii=False)+'\n')
    (base/'diagnostic.jsonl').write_text(''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)));missing=[k for k in jobs if not (base/'judgments'/('anonymous__'+k+'.json')).exists()];(base/'MANIFEST.json').write_text(json.dumps({'questions':len(rows),'requests':len(jobs),'missing':missing,'policy_selection_uses_these_labels':False,'anonymous_exact_question_answer_deduplication':True},indent=2)+'\n');print(json.dumps({'requests':len(jobs),'missing':len(missing)}),flush=True)
if __name__=='__main__':main()
