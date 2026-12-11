"""Short allocation-end continuation, never an unbounded training search."""
import argparse,fcntl,hashlib,json,os,subprocess
from systems.b292_trained_source_critic.data import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic

def queue():
    # Same structured array expansion as the shared coordinator. Kept stdlib
    # only here so allocation-end bookkeeping does not initialize Torch.
    payload=json.loads(subprocess.check_output(['squeue','--json','-u','faisalf'],text=True));entries={}
    def number(v):return int(v['number']) if isinstance(v,dict) and v.get('set') else None if isinstance(v,dict) or v is None else int(v)
    for job in payload['jobs']:
        states=job['job_state'];states=[states] if isinstance(states,str) else states
        if not any(s in states for s in ['RUNNING','PENDING','COMPLETING','CONFIGURING','SUSPENDED']):continue
        array=number(job.get('array_job_id'));task=number(job.get('array_task_id'));spec=job.get('array_task_string') or '';ids=[]
        if array is not None and task is not None:ids=[str(array)+'_'+str(task)]
        elif array is not None and spec:
            for part in spec.split('%',1)[0].strip('[]').split(','):
                bounds,*stride=part.split(':');step=int(stride[0]) if stride else 1
                values=range(int(bounds.split('-')[0]),int(bounds.split('-')[1])+1,step) if '-' in bounds else [int(bounds)]
                ids.extend(str(array)+'_'+str(i) for i in values)
        else:ids=[str(job['job_id'])]
        for uid in ids:entries[uid]=job.get('partition','')
    return entries

def submit(script,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        job=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],text=True).strip().split(';')[0];print(json.dumps(dict(submitted=job,script=script,tasks=tasks,expanded_limit=20)),flush=True);return job

def main(exit_code=0):
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=HERE/'STATE.json';state=json.loads(p.read_text());own=os.environ.get('SLURM_ARRAY_JOB_ID','')+'_'+os.environ.get('SLURM_ARRAY_TASK_ID','');active=queue();active.pop(own,None)
        if exit_code:
            state.update(phase='worker_error_requires_inspection',worker=own,exit_code=exit_code);atomic(p,state);return
        train=[];evaluate=[];summary={}
        for i,family in enumerate(FAMILIES):
            complete=(HERE/'training'/family/'TRAINING_COMPLETE.json').exists();ids=[r['id'] for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='validation'];done=sum((HERE/'evaluation'/family/(hashlib.sha256(uid.encode()).hexdigest()+'.json')).exists() for uid in ids);summary[family]=dict(training_complete=complete,validation_scored=done)
            if complete and done==128:continue
            key='evaluation' if complete else 'training';jobs=state[key]
            if any(job+'_'+str(i) in active for job in jobs):continue
            for job in jobs:
                statuses=subprocess.check_output(['sacct','-X','-n','-j',job+'_'+str(i),'--format=State','--parsable2'],text=True)
                if any(word in statuses for word in ['FAILED','OUT_OF_MEMORY','CANCELLED']):state.update(phase='terminal_worker_error_requires_inspection',worker=job+'_'+str(i),accounting=statuses,summary=summary);atomic(p,state);return
            (evaluate if complete else train).append(i)
        state['summary']=summary
        for tasks,key,script in [(train,'training','train.sbatch'),(evaluate,'evaluation','evaluate.sbatch')]:
            if tasks:
                job=submit(script,tasks)
                if job:state[key].append(job)
        if all(v['training_complete'] and v['validation_scored']==128 for v in summary.values()):
            from systems.b292_trained_source_critic.policy import main as policy
            policy()
            from systems.b293_late_source_comparison.run import main as late
            late();state['phase']='trained_role_and_observed_late_comparison_development_checks_complete_no_success_claim'
        else:state['phase']='resumable_verifier_fit_and_read_only_check'
        atomic(p,state)
        parts=set(active.values());pending=subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%P|%T'],text=True).splitlines();ours=[s.split('|')[0] for s in pending if s.endswith('|PENDING') and any(s.split('|')[0].startswith(j+'_') for j in state['training']+state['evaluation'])]
        for part,qos in [('service','develop'),('extended','normal')]:
            if part not in parts and ours:subprocess.run(['scontrol','update','JobId='+ours.pop(0),'Partition='+part,'QOS='+qos],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--exit-code',type=int,default=0);main(p.parse_args().exit_code)
