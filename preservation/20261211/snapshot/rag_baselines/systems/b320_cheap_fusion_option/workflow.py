"""Finish only the predeclared CAL experiment; never launch a new test here."""
import fcntl,hashlib,json,os,subprocess,sys,time
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
from systems.b320_cheap_fusion_option.collect import HERE
FAMILIES=['q3','q35','gemma4_e4b']
def submit(script,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        env=os.environ.copy();env['TMPDIR']='/tmp';j=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],env=env,text=True).strip().split(';')[0];print(json.dumps(dict(submitted=j,script=script,tasks=tasks)),flush=True);return j
def active(jobs,q):return any(k==j or k.startswith(j+'_') for j in jobs for k in q)
def healthy(jobs):
    for j in jobs:
        text=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State%35','--parsable2'],text=True);assert not any(v in text for v in ['FAILED','OUT_OF_MEMORY','CANCELLED','NODE_FAIL']),dict(job=j,state=text)
def step():
    p=HERE/'STATE.json';s=json.loads(p.read_text());q=queue();counts={};tasks=[]
    for k,f in enumerate(FAMILIES):
        rows=read(HERE/'inputs'/(f+'.jsonl'));assert len(rows)==134;counts[f]=sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/'records'/f).glob('*.json'))
        for node in [0,1]:
            assigned=[r for i,r in enumerate(rows) if (i%16)//8==node]
            if any(not (HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() or not json.loads((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()).get('complete') for r in assigned):tasks.append(2*k+node)
    prep=HERE/'teacher/PRIMARY_PREPARATION.json'
    if sum(counts.values()) and (not prep.exists() or json.loads(prep.read_text())['groups']!=sum(counts.values())):subprocess.run([sys.executable,'-m','systems.b320_cheap_fusion_option.primary','prepare'],check=True,cwd=ROOT)
    missing=[]
    if prep.exists():
        missing=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
        if missing and not active(s['grade_jobs'],q):
            healthy(s['grade_jobs']);assert len(s['grade_jobs'])<4;j=submit('grade.sbatch',sorted({int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%2 for r in missing}))
            if j:s['grade_jobs'].append(j)
    if tasks:
        if not active(s['collect_jobs'],q):
            healthy(s['collect_jobs']);assert len(s['collect_jobs'])<4;j=submit('collect.sbatch',tasks)
            if j:s['collect_jobs'].append(j)
        s.update(phase='train_dev_CAL_collection',counts=counts,unix=time.time());atomic(p,s);return False
    if missing:s.update(phase='train_dev_CAL_offline_grading',counts=counts,labels_remaining=len(missing),unix=time.time());atomic(p,s);return False
    assert prep.exists() and json.loads(prep.read_text())['groups']==402
    subprocess.run([sys.executable,'-m','systems.b320_cheap_fusion_option.calibrate'],check=True,cwd=ROOT);s.update(phase='CAL_complete_no_test_launched',counts=counts,labels_remaining=0,unix=time.time());atomic(p,s);return True
def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not step():time.sleep(20)
if __name__=='__main__':main()
