"""Allocation-end resumable continuation, guarded against duplicate submission."""
import argparse,fcntl,json,os
from systems.b286_representative_training_actors.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic

def main(phase):
    with (HERE/'FINALIZATION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'STATE.json').read_text());counts={f:sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/'records'/f).glob('*.json')) for f in FAMILIES};state['complete']=counts
        if not all(v==640 for v in counts.values()):atomic(HERE/'STATE.json',state);return
        from systems.b286_representative_training_actors import grade
        if not (HERE/'teacher/PREPARATION.json').exists():grade.prepare()
        todo=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]+[r for r in read(HERE/'teacher/support_inputs.jsonl') if not (HERE/'teacher/support'/(r['uid']+'.json')).exists()]
        extra=HERE.parent/'b288_full_reference_controls/PRIMARY_EXTRA.jsonl'
        if extra.exists():todo.extend(r for r in read(extra) if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists())
        if not todo:
            state.update(phase='representative_training_actors_and_labels_complete_no_new_policy_claim',labels_remaining=0)
            pilot=HERE.parent/'b287_adequacy_cascade/RESULTS.json'
            if not pilot.exists() or set(json.loads(pilot.read_text()).get('models',{}))!=set(FAMILIES):
                from systems.b287_adequacy_cascade.train import main as train
                train()
            state['phase']='adequacy_training_validation_pilot_complete_no_fresh_or_serving_claim'
        else:
            from systems.b159_native_refinement_value.workflow import queue,submit
            from systems.b152_repair_coverage.workflow import route_own
            own=os.environ.get('SLURM_ARRAY_JOB_ID','')+'_'+os.environ.get('SLURM_ARRAY_TASK_ID','');active={r[0] for r in queue() if r[0]!=own}
            if not any(any(uid.startswith(j+'_') for uid in active) for j in state['grading']):
                job=submit(str(HERE/'frontier/grade.sbatch'),list(range(4)))
                if job:state['grading'].append(job);route_own([job])
            state.update(phase='primary_training_labels',labels_remaining=len(todo))
        atomic(HERE/'STATE.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['collection','grading']);main(p.parse_args().phase)
