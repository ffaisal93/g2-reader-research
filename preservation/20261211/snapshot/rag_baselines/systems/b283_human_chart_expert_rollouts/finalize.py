"""Allocation-end metadata continuation; no long-lived login coordinator."""
import argparse,fcntl,json
from systems.b283_human_chart_expert_rollouts.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic

def main(phase):
    guard=(HERE/'FINALIZATION.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX)
    values={f:[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')] for f in FAMILIES};complete=all(len(v)==128 and all(r.get('complete') for r in v) for v in values.values());path=HERE/'STATE.json';state=json.loads(path.read_text());state['complete']={f:sum(r.get('complete',False) for r in v) for f,v in values.items()}
    if not complete:atomic(path,state);return
    from systems.b283_human_chart_expert_rollouts import grade
    if not (HERE/'teacher/PREPARATION.json').exists():grade.prepare()
    requests=read(HERE/'teacher/primary_inputs.jsonl');graded=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests)
    if graded:grade.report();state['phase']='human_train_expert_coverage_complete_no_controller_claim'
    else:
        from systems.b159_native_refinement_value.workflow import submit,queue
        from systems.b152_repair_coverage.workflow import route_own
        active={r[0] for r in queue()}
        if not any(any(uid.startswith(j+'_') for uid in active) for j in state['grading']):
            job=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
            if job:state['grading'].append(job);route_own([job])
        state['phase']='unchanged_primary_train_labels'
    atomic(path,state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['collection','grading']);main(p.parse_args().phase)
