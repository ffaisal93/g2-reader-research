"""Resume native counterfactual collection, grade, then fit tiny value probes."""
import fcntl,json,shutil,subprocess,time
from systems.b159_native_refinement_value.collect import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b158_native_continuation_value.workflow import run,family

def queue():
    # Slurm's text --array expansion can omit an unmaterialized parent task.
    # Expand structured task ranges ourselves so the shared20-job limit counts
    # every queued task, including mixed materialized/unmaterialized arrays.
    payload=json.loads(run(['squeue','--json','-u','faisalf']));entries={}
    def number(value):
        if isinstance(value,dict):return int(value['number']) if value.get('set') else None
        return int(value) if value is not None else None
    for job in payload['jobs']:
        states=job['job_state'];states=[states] if isinstance(states,str) else states
        state=next((s for s in ['RUNNING','PENDING','COMPLETING','CONFIGURING','SUSPENDED'] if s in states),None)
        if state is None:continue
        array=number(job.get('array_job_id'));task=number(job.get('array_task_id'));spec=job.get('array_task_string') or ''
        ids=[]
        if array is not None and task is not None:ids=[str(array)+'_'+str(task)]
        elif array is not None and spec:
            for part in spec.split('%',1)[0].strip('[]').split(','):
                bounds,*stride=part.split(':');step=int(stride[0]) if stride else 1
                if '-' in bounds:
                    first,last=map(int,bounds.split('-'));values=range(first,last+1,step)
                else:values=[int(bounds)]
                ids.extend(str(array)+'_'+str(t) for t in values)
        else:ids=[str(job['job_id'])]
        for uid in ids:entries[uid]=[uid,job.get('partition',''),state]
    return list(entries.values())
def submit(script,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        room=20-len(queue())
        steal=script in ['collect.sbatch','serve.sbatch']
        if room<=0 or (not steal and room<len(tasks)):return None
        # Collection workers steal unclaimed questions, so an unscheduled
        # preferred shard is still covered. Do not wait for all20 slots when
        # an unrelated user job already occupies one of them.
        selected=tasks[:room] if steal else tasks
        value=run(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,selected)),str(HERE/'frontier'/script)]).split(';')[0]
        print(json.dumps(dict(submitted=value,script=script,actual_tasks=selected,global_user_job_limit=20)),flush=True)
        return value
def main():
    HERE.mkdir(parents=True,exist_ok=True);(HERE/'logs').mkdir(exist_ok=True);guard=(HERE/'coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=HERE/'STATE.json';s=json.loads(path.read_text()) if path.exists() else dict(attempts=[],phase='prepared')
    while True:
        q=queue();done={}
        for f in ['q3','q35','gemma4_e4b']:
            roots=1 if f=='q35' else 2
            done[f]=len(list((HERE/'reference'/f).glob('*.json')))==512 and all(len(list((HERE/'features'/split/f).glob('*.json')))==n*roots for split,n in [('fit',512),('calibration',128)])
        if not all(done.values()):
            job=s.get('collection_job');active=[v for v in q if job and v[0].startswith(job+'_')]
            if active:
                bad=[v for v in run(['sacct','-n','-X','-j',job,'--format=State','--parsable2']).splitlines() if any(x in v for x in ['FAILED','OUT_OF_MEMORY'])]
                if bad:run(['scancel',job]);raise RuntimeError('Inspect native FIT application failure: '+str(bad))
                for v in active:
                    if v[2]=='PENDING' and done[family(int(v[0].rsplit('_',1)[1]))]:run(['scancel',v[0]])
            else:
                if job:
                    states=[v.split('|')[0].strip().split()[0].rstrip('+') for v in run(['sacct','-n','-X','-j',job,'--format=State','--parsable2']).splitlines() if v.strip()]
                    assert states and set(states)<={'COMPLETED','TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL','CANCELLED'},states
                    s['attempts'].append(dict(job=job,states=states));del s['collection_job']
                    if (HERE/'claims').exists():shutil.rmtree(HERE/'claims')
                tasks=[i for i in range(20) if not done[family(i)]];new=submit('collect.sbatch',tasks)
                if new:s.update(collection_job=new,phase='native_fit_counterfactuals_and_frozen_features')
            jobs=[s.get('collection_job')]
        else:
            from systems.b159_native_refinement_value.grade import prepare
            if not (HERE/'teacher/MAP.json').exists():prepare()
            required=read(HERE/'teacher/primary_inputs.jsonl');graded=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in required)
            job=s.get('grade_job');active=any(v[0].startswith(str(job)+'_') for v in q) if job else False
            if graded and not active:
                from systems.b159_native_refinement_value.train import main as train
                if not (HERE/'VALUE_PROBE_COMPARISON.json').exists():train()
                s['phase']='value_probes_calibrated_fresh_confirmation_untouched';atomic(path,s)
                from systems.b159_native_refinement_value.measure_workflow import main as measure
                measure();return
            if not active:
                if job:
                    states=run(['sacct','-n','-X','-j',job,'--format=State','--parsable2']);assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
                new=submit('grade.sbatch',[0,1])
                if new:s.update(grade_job=new,phase='offline_native_fit_continuation_grading')
            jobs=[s.get('grade_job')]
        atomic(path,s)
        from systems.b152_repair_coverage.workflow import route_own
        route_own([j for j in jobs if j]);time.sleep(20)

if __name__=='__main__':main()
