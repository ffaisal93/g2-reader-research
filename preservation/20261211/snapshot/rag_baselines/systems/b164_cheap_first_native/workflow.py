"""Small cheap-only collection, frozen-outcome labels, then FIT-only heads."""
import fcntl,json,shutil,time
from systems.b164_cheap_first_native.collect import HERE
from systems.b164_cheap_first_native.grade import prepare
from systems.b159_native_refinement_value.workflow import submit as base_submit,queue,run
from systems.b159_native_refinement_value.measure_workflow import states
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b152_repair_coverage.workflow import route_own
FAMILIES=['q3','q35','gemma4_e4b']

def submit(script,tasks):
    # Absolute experiment paths are passed to the shared locked submitter.
    # Permit a partial work-stealing array without waiting for all20 slots.
    selected=tasks[:max(0,20-len(queue()))]
    return base_submit(script,selected) if selected else None

def main():
    guard=(HERE/'coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=HERE/'STATE.json';s=json.loads(path.read_text()) if path.exists() else dict(attempts=[])
    while True:
        q=queue();counts={f:{split:len(list((HERE/'candidates'/split/f).glob('*.json'))) for split in ['fit','calibration']} for f in FAMILIES};s['counts']=counts
        done={f:counts[f]==dict(fit=512,calibration=128) for f in FAMILIES}
        parents=[j for j in s.get('collection_jobs',[s.get('collection_job')]) if j]
        for item in q:
            if item[2]=='PENDING' and any(item[0].startswith(j+'_') for j in parents):
                family=FAMILIES[int(item[0].rsplit('_',1)[1])%3]
                if done[family]:run(['scancel',item[0]])
        if not s.get('grade_job') and all(counts[f]['fit']>=480 and counts[f]['calibration']>=64 for f in FAMILIES):
            staged=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
            if staged:s['grade_job']=staged
        if not all(done.values()):
            parents=s.get('collection_jobs',[s.get('collection_job')]);parents=[j for j in parents if j]
            active=[v for v in q if any(v[0].startswith(j+'_') for j in parents)]
            if active:
                conditions=run(['sacct','-n','-X','-j',','.join(parents),'--format=State','--parsable2'])
                if any(t in conditions for t in ['FAILED','OUT_OF_MEMORY']):
                    for job in parents:run(['scancel',job])
                    raise RuntimeError('Inspect cheap-state preflight or collection failure: '+conditions)
            else:
                if parents:
                    for job in parents:s['attempts'].append(dict(job=job,states=states(job)))
                    if (HERE/'claims').exists():shutil.rmtree(HERE/'claims')
                tasks=[i for i,f in enumerate(FAMILIES) if not done[f]][:max(0,20-len(q))]
                new=submit(str(HERE/'frontier/collect.sbatch'),tasks) if tasks else None
                if new:s.update(collection_job=new,collection_jobs=[new])
            jobs=s.get('collection_jobs',[s.get('collection_job')]);s['phase']='same_pass_cheap_candidates_no_full_regeneration'
        else:
            if not (HERE/'teacher/MAP.json').exists():prepare()
            required=read(HERE/'teacher/primary_inputs.jsonl');complete=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in required)
            job=s.get('grade_job');active=any(job and v[0].startswith(job+'_') for v in q)
            if complete:
                for item in q:
                    if job and item[0].startswith(job+'_') and item[2]=='PENDING':run(['scancel',item[0]])
            if complete and not active:
                from systems.b164_cheap_first_native.train import main as train
                if not (HERE/'DEVELOPMENT_SCREEN.json').exists():train()
                s['phase']='cheap_first_heads_screened_starting_actual_development_execution';atomic(path,s)
                from systems.b164_cheap_first_native.measure_workflow import main as measure
                measure()
                s['phase']='actual_development_stage_finished_requires_review';atomic(path,s);return
            if not active:
                if job:
                    states(job)
                    if (HERE/'teacher/claims').exists():shutil.rmtree(HERE/'teacher/claims')
                new=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
                if new:s['grade_job']=new
            jobs=[s.get('grade_job')];s['phase']='offline_cheap_candidate_grading'
        atomic(path,s);route_own([j for j in jobs if j]);time.sleep(20)

if __name__=='__main__':main()
