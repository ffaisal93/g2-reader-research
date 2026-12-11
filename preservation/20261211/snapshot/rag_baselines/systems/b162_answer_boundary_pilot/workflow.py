"""FIT-only pilot coordinator with no fresh-test access."""
import fcntl,json,time
from systems.b162_answer_boundary_pilot.run import HERE
from systems.b162_answer_boundary_pilot.grade import prepare,report
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue,run
from systems.b159_native_refinement_value.measure_workflow import states
from systems.b152_repair_coverage.workflow import route_own

def main():
    guard=(HERE/'coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=HERE/'STATE.json';s=json.loads(path.read_text()) if path.exists() else {}
    while True:
        q=queue();counts={f:len(list((HERE/'records'/f).glob('*.json'))) for f in ['q3','q35','gemma4_e4b']};s['counts']=counts
        if max(counts.values())==32 and min(counts.values())>=8 and not s.get('grade_job'):
            # Stage one offline judge while the last small reader shard finishes.
            # Its script waits for the complete, atomically prepared input bank.
            prewarm=submit(str(HERE/'frontier/grade.sbatch'),[0])
            if prewarm:s['grade_job']=prewarm
        if not all(v==32 for v in counts.values()):
            job=s.get('generation_job');active=any(job and v[0].startswith(job+'_') for v in q)
            if not active:
                if job:states(job)
                tasks=[i for i,f in enumerate(['q3','q35','gemma4_e4b']) if counts[f]<32]
                tasks=tasks[:max(0,20-len(q))]
                new=submit(str(HERE/'frontier/run.sbatch'),tasks) if tasks else None
                if new:s['generation_job']=new
            jobs=[s.get('generation_job'),s.get('grade_job')];s['phase']='matched_answer_boundary_generation'
        else:
            if not (HERE/'teacher/MAP.json').exists():prepare()
            needed=read(HERE/'teacher/primary_inputs.jsonl');missing=sum(not (HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in needed)
            job=s.get('grade_job');active=any(job and v[0].startswith(job+'_') for v in q)
            if not missing and not active:
                report();s['phase']='fit_pilot_complete_requires_review';atomic(path,s);return
            if not active:
                if job:states(job)
                new=submit(str(HERE/'frontier/grade.sbatch'),[0])
                if new:s['grade_job']=new
            jobs=[s.get('grade_job')];s['phase']='offline_anonymous_fit_pilot_grading'
        atomic(path,s);route_own([j for j in jobs if j]);time.sleep(20)

if __name__=='__main__':main()
