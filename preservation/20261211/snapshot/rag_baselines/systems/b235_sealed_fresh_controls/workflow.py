"""Reproduce controls on CAL, then collect fresh controls without unblinding."""
import hashlib,json,time
from pathlib import Path
from systems.b235_sealed_fresh_controls.collect import ROOT,HERE,SOURCE,PROMPTS,BASE_SYSTEM,VISUAL_PRIORITY
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit,queue

def count(folder,f):return sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/folder/f).glob('*.json'))
def main():
 atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),purpose='Collect frozen cheap-joint and original strong-planner controls on the reserved200 new-paper questions per backbone, without grading or using their quality for development.',generation_input_sha256=hashlib.sha256((SOURCE/'splits/confirmation/generation.jsonl').read_bytes()).hexdigest(),reader_source_sha256=hashlib.sha256((ROOT/'systems/b138_state_aware_cascade/runner.py').read_bytes()).hexdigest(),control_prompt_sha256=hashlib.sha256(json.dumps(dict(joint=VISUAL_PRIORITY,**PROMPTS,preserving_solve=BASE_SYSTEM),sort_keys=True).encode()).hexdigest(),control_caps=dict(joint=512,search=160,locate=192,ground=320,solve=512),quality_feedback_permitted=False,unblinding_rule='Do not grade, inspect quality or select policies from these outputs until candidate policies for both models are frozen on FIT/CAL. Metadata/completion/parity checks are permitted.',cost_scope='Sequential single-replica collection for answer controls only; not matched parallel inference-cost evidence.',no_reference_answers_or_gold_document_id_in_generation=True,source_group_id_is_output_metadata_only=True,online_teacher=False,source='b197_fresh_native_reserve',same_images_and_pixels_as_existing_native_protocol=True))
 job=None
 while job is None:
  job=submit(str(HERE/'frontier/smoke.sbatch'),[0])
  if job is None:time.sleep(20)
 atomic(HERE/'SMOKE_JOB.json',dict(job=job))
 while min(count('smoke',f) for f in ['q3','q35'])<4:
  active=any(r[0].startswith(job+'_') for r in queue())
  if not active:raise RuntimeError('Control reproduction job ended before all8 successful outputs; inspect before fresh collection.')
  time.sleep(15)
 rows=[json.loads(p.read_text()) for f in ['q3','q35'] for p in (HERE/'smoke'/f).glob('*.json')];assert len(rows)==8 and all(all(r['checks'].values()) for r in rows),'Control reproduction failed. Fresh collection forbidden.'
 atomic(HERE/'CONTROL_IMPLEMENTATION_VALIDATED.json',dict(cases_each=4,all_raw_roles_and_final_answers_reproduce_frozen_control=True,model_output_quality_not_used_for_selection=True))
 jobs=[];pending=set(range(10));history=[]
 while True:
  counts={f:count('sealed_controls',f) for f in ['q3','q35']}
  if min(counts.values())==200:
   atomic(HERE/'SEALED_COLLECTION_COMPLETE.json',dict(counts=counts,quality_not_graded=True,quality_not_unblinded=True,jobs=history));return
  active=queue()
  for i in range(10):
   if any(r[0]==j+'_'+str(i) for r in active for j in jobs):continue
   if i not in pending and jobs:
    folder=HERE/'sealed_controls'/['q3','q35'][i//5];source_rows=__import__('systems.b156_native_source_clean_policy.native',fromlist=['read']).read(SOURCE/'splits/confirmation/generation.jsonl');ids=[r['id'] for r in sorted(source_rows,key=lambda r:r['id'])];expected=[q for index,q in enumerate(ids) if (index%40)//8==i%5]
    done={json.loads(p.read_text())['id'] for p in folder.glob('*.json') if json.loads(p.read_text()).get('complete')}
    if not set(expected)<=done:pending.add(i)
  if pending:
   # Submit only as many distinct one-node tasks as fit under the global20 cap.
   room=20-len(active);tasks=sorted(pending)[:max(0,room)]
   if tasks:
    j=submit(str(HERE/'frontier/run.sbatch'),tasks)
    if j:jobs.append(j);pending-=set(tasks);history.append(dict(job=j,tasks=tasks,complete_counts_before=counts));atomic(HERE/'JOBS.json',history)
  time.sleep(20)
if __name__=='__main__':main()
