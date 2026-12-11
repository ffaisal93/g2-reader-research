"""Completion-only scheduling within20 expanded jobs; never select on grades."""
import fcntl,hashlib,json,os,subprocess,sys,time
from systems.b322_scope_fullbenchmark.data import HERE,ROOT,FAMILIES,read,atomic
from systems.b292_trained_source_critic.workflow import queue
def submit(script,tasks):
    if not tasks:return None
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        env=os.environ.copy();env['TMPDIR']='/tmp';j=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],env=env,text=True).strip().split(';')[0]
        print(json.dumps(dict(submitted=j,script=script,tasks=tasks)),flush=True);return j
def active_task(jobs,task,q):return any(j+'_'+str(task) in q for j in jobs)
def healthy(jobs):
    for j in jobs:
        text=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=JobID%40,State%35','--parsable2'],text=True)
        assert not any(v in text for v in ['FAILED','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','TIMEOUT']),dict(job=j,accounting=text)
def step():
    path=HERE/'STATE.json';s=json.loads(path.read_text());q=queue();rows=read(HERE/'INPUTS.jsonl');records={f:{} for f in FAMILIES}
    for f in FAMILIES:
        for p in (HERE/'records'/f).glob('*.json'):
            r=json.loads(p.read_text())
            if r.get('complete'):records[f][r['id']]=r
    counts={f:len(r) for f,r in records.items()};smoke=s.get('smoke_jobs',[])
    if smoke and any(active_task(smoke,i,q) for i in range(3)):
        s.update(phase='technical_smoke_actual_source_and_QA_parity',counts=counts);atomic(path,s);return False
    if not s.get('smoke_passed'):
        healthy(smoke);assert smoke and all(all(r['id'] in records[f] for r in rows[:8]) for f in FAMILIES),'Finish technical smoke before full production.'
        assert all(all(records[f][r['id']]['checks'].values()) for f in FAMILIES for r in rows[:8]);s['smoke_passed']=True;atomic(HERE/'TECHNICAL_PREFLIGHT.json',dict(cases_per_family=8,families=FAMILIES,all_actual_adaptive_reference_and_standalone_J_parity=True,no_quality_grades_used=True,base_QA_weights_unchanged=True,policy_weights_and_thresholds_unchanged=True))
    healthy(s['collect_jobs']);healthy(s['grade_jobs'])
    missing_tasks=[];remaining={f:2271-counts[f] for f in FAMILIES};work={}
    for k,f in enumerate(FAMILIES):
        for node in range(6):
            # A legacy24-shard owner and its96-shard children never overlap
            # in time. Each child is exactly one residue class of its parent.
            if active_task(s['collect_jobs'],6*k+node,q):continue
            for part in range(4):
                task=100+24*k+4*node+part
                if active_task(s['collect_jobs'],task,q):continue
                owned=[r for i,r in enumerate(rows) if (i%24)//4==node and (i%96)//24==part]
                n=sum(r['id'] not in records[f] for r in owned)
                if n:missing_tasks.append(task);work[task]=(remaining[f],n)
    missing_tasks.sort(key=lambda task:(-work[task][0],-work[task][1],task))
    free=max(0,20-len(q));take=missing_tasks[:free]
    if take:
        attempts=s.setdefault('task_attempts',{})
        assert len(s['collect_jobs'])<200 and all(attempts.get(str(t),0)<12 for t in take),'Unexpectedly many continuation rounds; inspect.'
        j=submit('collect.sbatch',take)
        if j:
            s['collect_jobs'].append(j)
            for t in take:attempts[str(t)]=attempts.get(str(t),0)+1
        q=queue()
    prep=HERE/'teacher/PRIMARY_PREPARATION.json';groups=sum(counts.values())
    if groups and (not prep.exists() or json.loads(prep.read_text())['groups']!=groups) and time.time()-s.get('last_primary_prepare',0)>60:
        subprocess.run([sys.executable,'-m','systems.b322_scope_fullbenchmark.primary','prepare'],check=True,cwd=ROOT);s['last_primary_prepare']=time.time()
    missing=[]
    if prep.exists():
        missing=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
        owners=sorted({int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%16 for r in missing})
        available=[i for i in owners if not active_task(s['grade_jobs'],i,q)];take=available[:max(0,20-len(q))]
        if take:
            assert len(s['grade_jobs'])<80,'Unexpected grading continuation count; inspect.'
            j=submit('grade.sbatch',take)
            if j:s['grade_jobs'].append(j)
    complete=all(n==2271 for n in counts.values())
    if complete and prep.exists() and json.loads(prep.read_text())['groups']==6813 and not missing:
        subprocess.run([sys.executable,'-m','systems.b322_scope_fullbenchmark.report'],check=True,cwd=ROOT);s.update(phase='full_frozen_benchmark_complete_ready_for_separate_development',counts=counts,labels_remaining=0,unix=time.time());atomic(path,s);return True
    s.update(phase='full_frozen_collection_and_offline_grading',counts=counts,labels_remaining=len(missing),unix=time.time());atomic(path,s);return False
def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not step():time.sleep(30)
if __name__=='__main__':main()
