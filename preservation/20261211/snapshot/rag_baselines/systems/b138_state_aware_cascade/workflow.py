"""Bounded, resumable controller; total queued plus running jobs never exceeds20."""
import fcntl,json,os,subprocess,time,re
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b138_state_aware_cascade';PY='/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python'
FAMILIES=['q3','q35','gemma4_e4b'];ARMS=['direct','text_repair','full','fusion','b116_visual','b108_priority']
def atomic(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def counts():
    p=EXP/'canonical/MANIFEST.json'
    if not p.exists():return {f:{a:0 for a in ARMS} for f in FAMILIES}
    manifest=json.loads(p.read_text());done={p.name.removeprefix('anonymous__').removesuffix('.json') for p in (EXP/'canonical/judgments').glob('anonymous__*.json')}
    return {f:{a:sum(uid in done for uid in manifest['routes'][f].get(a,[])) for a in ARMS} for f in FAMILIES}
def enough(n):
    if not all(v>=n for arms in counts().values() for v in arms.values()):return False
    manifest=json.loads((EXP/'canonical/MANIFEST.json').read_text())
    done={p.name.removeprefix('anonymous__').removesuffix('.json') for p in (EXP/'canonical/judgments').glob('anonymous__*.json')}
    return manifest['questions']>=n and set(manifest['requests'])<=done
def run(module):
    with (EXP/'logs'/(module+'.log')).open('a') as out:subprocess.run([PY,'-m','systems.b138_state_aware_cascade.'+module],cwd=ROOT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(ROOT)},stdout=out,stderr=subprocess.STDOUT,check=True)
def submit_second():
    path=EXP/'JOBS.json';jobs=json.loads(path.read_text())
    if 'confirmation_array' in jobs:return
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        live=len(subprocess.check_output(['squeue','-rh','-u','faisalf'],text=True).splitlines())
        if live+18>20:return
        conf=subprocess.check_output(['sbatch','--parsable',str(EXP/'frontier/confirmation.sbatch')],text=True).strip()
        timing=subprocess.check_output(['sbatch','--parsable',str(EXP/'frontier/timing.sbatch')],text=True).strip()
        judge=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+conf+':'+timing,'--export=ALL,EXPECTED_RECORDS=320',str(EXP/'frontier/canonical_judge.sbatch')],text=True).strip()
        jobs.update(confirmation_array=conf,confirmation_judge_array=judge,timing_array=timing);atomic(path,jobs)
def resume_development_timeouts(jobs):
    if jobs.get('development_retries'):raise RuntimeError('Development exceeded its one permitted checkpoint retry')
    parent=jobs['development_array']
    info=subprocess.check_output(['sacct','-X','-n','-P','-j',parent,'--format=JobID,State'],text=True)
    tasks={}
    for line in info.splitlines():
        fields=line.split('|');m=re.fullmatch(re.escape(parent)+r'_(\d+)',fields[0])
        if m:tasks[int(m.group(1))]=fields[1].split()[0]
    if not tasks or any(v not in ['COMPLETED','TIMEOUT'] for v in tasks.values()):
        if any(v in ['FAILED','OUT_OF_MEMORY','NODE_FAIL'] for v in tasks.values()):raise RuntimeError('Non-timeout generation failure requires diagnosis: '+repr(tasks))
        return
    failed=[i for i,v in tasks.items() if v=='TIMEOUT']
    if not failed:raise RuntimeError('Dependency failed without a recoverable timeout')
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        live=len(subprocess.check_output(['squeue','-rh','-u','faisalf'],text=True).splitlines())
        if live+len(failed)>20:return
        retry_families=sorted(set(i//4 for i in failed))
        for family_index in retry_families:subprocess.run(['scancel',jobs['judge_array']+'_'+str(family_index)],check=True)
        retry=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,failed)),str(EXP/'frontier/development.sbatch')],text=True).strip()
        judge=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,retry_families)),'--dependency=afterok:'+retry,str(EXP/'frontier/judge.sbatch')],text=True).strip()
        jobs.update(development_retries=[retry],judge_array=judge);atomic(EXP/'JOBS.json',jobs)
def retry_canonical_timeout(jobs):
    phase='confirmation' if 'confirmation_judge_array' in jobs else 'development';field='confirmation_judge_array' if phase=='confirmation' else 'judge_array';parent=jobs[field]
    info=subprocess.check_output(['sacct','-X','-n','-P','-j',parent,'--format=JobID,State'],text=True);tasks={}
    for line in info.splitlines():
        v=line.split('|');m=re.fullmatch(re.escape(parent)+r'_(\d+)',v[0])
        if m:tasks[int(m.group(1))]=v[1].split()[0]
    if any(v not in ['COMPLETED','TIMEOUT'] for v in tasks.values()):return False
    failed=[i for i,v in tasks.items() if v=='TIMEOUT']
    if not failed:return False
    retryfield='canonical_'+phase+'_retries'
    if jobs.get(retryfield):raise RuntimeError('Canonical grading exceeded one checkpoint retry')
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        live=len(subprocess.check_output(['squeue','-rh','-u','faisalf'],text=True).splitlines())
        if live+len(failed)>20:return True
        missing=len(set(json.loads((EXP/'canonical/MANIFEST.json').read_text())['requests'])-{p.name.removeprefix('anonymous__').removesuffix('.json') for p in (EXP/'canonical/judgments').glob('anonymous__*.json')})
        small=missing<100
        job=subprocess.check_output(['sbatch','--parsable','--array='+('0' if small else ','.join(map(str,failed))),'--export=ALL,EXPECTED_RECORDS='+('320' if phase=='confirmation' else '224')+',CANONICAL_SHARDS='+('1' if small else '3'),str(EXP/'frontier/canonical_judge.sbatch')],text=True).strip()
        jobs.update({field:job,retryfield:[job]});atomic(EXP/'JOBS.json',jobs);return True
def main():
    lock=(EXP/'WORKFLOW.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.time()
    while time.time()-start<10800:
        status={'updated_unix':time.time(),'judgments':counts(),'elapsed_seconds':time.time()-start,'confirmed_success':False}
        if (EXP/'DEVELOPMENT_NOT_PROMISING.json').exists():
            status['phase']='development_needs_training_improvement_before_confirmation';atomic(EXP/'STATUS.json',status);return
        if enough(224) and not (EXP/'frozen/READY.json').exists():run('learn')
        if (EXP/'frozen/READY.json').exists():submit_second();status['controller_frozen']=True
        timing_ready=all(len(list((EXP/'timing'/f).glob('*.json')))>=16 for f in FAMILIES)
        if enough(320) and timing_ready:
            run('report');status['phase']='confirmation_and_matched_timing_complete';atomic(EXP/'STATUS.json',status);return
        jobs=json.loads((EXP/'JOBS.json').read_text());active_jobs=jobs.get('confirmation_judge_array',jobs['judge_array'])
        failed=subprocess.run(['squeue','-h','-j',active_jobs,'-o','%r'],text=True,capture_output=True).stdout.strip()
        if not failed and not enough(320 if status.get('controller_frozen') else 224) and retry_canonical_timeout(jobs):
            atomic(EXP/'STATUS.json',status);time.sleep(30);continue
        if 'DependencyNeverSatisfied' in failed or (not failed and not status.get('controller_frozen') and not enough(224)):
            if status.get('controller_frozen'):raise RuntimeError('Confirmation prerequisite failed; inspect logs before retry')
            resume_development_timeouts(jobs)
        status['phase']='collecting_fresh_confirmation' if status.get('controller_frozen') else 'collecting_development_outcomes'
        atomic(EXP/'STATUS.json',status);time.sleep(30)
    raise RuntimeError('Three-hour workflow limit reached; inspect STATUS before resuming')
if __name__=='__main__':
    try:main()
    except Exception as e:
        atomic(EXP/'WORKFLOW_ERROR.json',{'error':repr(e),'time':time.time()});raise
