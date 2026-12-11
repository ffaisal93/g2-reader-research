"""Finite one-epoch continuation/read-only tails, at most20 expanded jobs."""
import fcntl,json,os,subprocess,sys,time
from systems.b156_native_source_clean_policy.native import ROOT,atomic
from systems.b292_trained_source_critic.workflow import queue
from systems.b321_claim_supervision.data import HERE,condition_root
FAMILIES=['q3','q35','gemma4_e4b'];CONDITIONS=['span','matched_control']
def submit(tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        env=os.environ.copy();env['TMPDIR']='/tmp';j=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier/train.sbatch')],env=env,text=True).strip().split(';')[0];print(json.dumps(dict(submitted=j,tasks=tasks)),flush=True);return j
def healthy(jobs,allowed):
    for j in jobs:
        text=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=JobID%40,State%35','--parsable2'],text=True)
        for line in text.splitlines():
            if not line.strip():continue
            uid,state=line.split('|')[:2]
            if any(v in state for v in ['FAILED','OUT_OF_MEMORY','NODE_FAIL','CANCELLED']):assert uid.strip() in allowed,dict(job=uid,state=state)
def step():
    path=HERE/'STATE.json';s=json.loads(path.read_text());q=queue();tasks=[];counts={};active=any(uid==j or uid.startswith(j+'_') for j in s['train_jobs'] for uid in q)
    for k,c in enumerate(CONDITIONS):
        for i,f in enumerate(FAMILIES):
            root=condition_root(c);complete=(root/'training'/f/'TRAINING_COMPLETE.json').exists();n=len(list((root/'features'/f).glob('*.json')));counts[c+'::'+f]=dict(training_complete=complete,feature_records=n)
            if not complete or n<432:tasks.append(3*k+i)
    if tasks:
        if not active:
            healthy(s['train_jobs'],set(s.get('known_cancelled_tasks',[])));assert len(s['train_jobs'])<9,'Inspect unexpectedly long continuation instead of repeating indefinitely';j=submit(tasks)
            if j:s['train_jobs'].append(j)
        s.update(phase='fixed_continuation_and_read_only_states',counts=counts,unix=time.time());atomic(path,s);return False
    if not (HERE/'RESULTS.json').exists():
        healthy(s['train_jobs'],set(s.get('known_cancelled_tasks',[])));s.update(phase='frozen_FIT_readouts_and_public_train_dev_CAL',counts=counts,unix=time.time());atomic(path,s);subprocess.run([sys.executable,'-m','systems.b321_claim_supervision.postfit'],check=True,cwd=ROOT)
    s.update(phase='matched_experiment_complete_review_results',counts=counts,unix=time.time());atomic(path,s);return True
def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not step():time.sleep(20)
if __name__=='__main__':main()
