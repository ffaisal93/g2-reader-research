"""Training-only minimal-error augmentation; no calibration/evaluation requests."""
import hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.runner import atomic
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b152_repair_coverage'
def main():
 out=[];audit={}
 for family in ['q3','q35','gemma4_e4b']:
  rows=list(map(json.loads,(ROOT/'experiments/b151_evidence_value_policy/data'/f'{family}.jsonl').read_text().splitlines()))
  good=[r for r in rows if r['cascade_split']=='fit' and all(r['full_score'])]
  good.sort(key=lambda r:hashlib.sha256(('b152-fixed-fit-parents-v1'+r['id']).encode()).hexdigest())
  selected=good[:64];audit[family]={'eligible_verified_full_answers':len(good),'parents':len(selected)}
  for r in selected:
   stem=hashlib.sha256(r['id'].encode()).hexdigest();rec=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/family/'records'/f'{stem}.json').read_text())
   out.append({**r,'family':family,'verified_answer':rec['full_answer']})
 path=HERE/'parents.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
 atomic(HERE/'SPEC.json',{'hypothesis':'Paired verified corrections teach continuation value better than the rare naturally recoverable errors alone.','families':audit,'parent_selection':'Fixed hash order, at most64 FIT questions with all3 full-answer primary metrics true per family.','teacher':'Offline Qwen3.5-27B only; two minimal plausible draft mistakes per parent.','label_filter':'CONTINUE only if unchanged final solver repairs variant to all3 correct; primary rubric unchanged. KEEP synthetic corrected drafts use verified full answer as draft, explicitly not an independent base prediction.','calibration_questions_in_generation':False,'evaluation_questions_in_generation':False,'parents_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'final_solver_prompt_and_budget_changed':False,'online_teacher_required':False})
 print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
