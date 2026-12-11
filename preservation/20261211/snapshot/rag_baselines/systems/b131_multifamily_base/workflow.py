#!/usr/bin/env python3
"""Bounded unattended 20-job generation/judging/report workflow."""
from __future__ import annotations
import fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b131_multifamily_base'
STATE=EXP/'WORKFLOW_STATE.json'
ARMS=['base','visdom','b116_visual','b116_text']
MODEL_INFO=json.loads((EXP/'MODELS.json').read_text())
FAMILIES=list(MODEL_INFO)
TASK_FAMILIES=FAMILIES
ACTIVE_TASKS=list(range(50))
def save(s):
    s['updated_unix']=time.time();p=STATE.with_suffix('.tmp');p.write_text(json.dumps(s,indent=2)+'\n');p.replace(STATE)
def log(t):print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),t,flush=True)
def queue():return set(subprocess.run(['squeue','-u',os.environ.get('USER','faisalf'),'-h','-r','-o','%i'],capture_output=True,text=True,check=True,timeout=30).stdout.split())
def active(s,kind,task,live):return any(task in r['tasks'] and (r['id']+'_'+str(task) in live or r['id'] in live) for r in s[kind+'_arrays'])
def submit(s,kind,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared_lock:
        fcntl.flock(shared_lock,fcntl.LOCK_EX)
        tasks=tasks[:max(0,20-len(queue()))]
        if not tasks:return
        v=subprocess.run(['sbatch','--parsable','--array='+','.join(map(str,tasks))+'%20',str(EXP/'frontier'/('generate.sbatch' if kind=='generation' else 'judge.sbatch'))],cwd=ROOT,capture_output=True,text=True,check=True,timeout=60)
        job=v.stdout.strip().split(';')[0];assert job.isdigit(),v.stdout
        s[kind+'_arrays'].append({'id':job,'tasks':tasks})
        for task in tasks:s[kind+'_attempts'][str(task)]=s[kind+'_attempts'].get(str(task),0)+1
        save(s);log('Submitted '+kind+' '+job+' tasks '+str(tasks))

def main():
    lock=(EXP/'WORKFLOW.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (EXP/'WORKFLOW.pid').write_text(str(os.getpid())+'\n')
    s=json.loads(STATE.read_text()) if STATE.exists() else {'status':'running','job_limit':20,'generation_arrays':[],'generation_attempts':{},'judge_arrays':[],'judge_attempts':{},'scope':'four base-only methods x five additional model families x 2271 questions'}
    if s['status']=='complete':return
    ids=[json.loads(l)['id'] for l in (EXP/'data/questions.jsonl').open()];assert len(ids)==2271
    s['status']='running';save(s);deadline=time.time()+172800;last_log=0;missing_polls={}
    while time.time()<deadline:
        try:
            live=queue()
            counts={kind:{f:{arm:len(list((EXP/'evaluation'/f/arm/kind).glob('*.json'))) for arm in ARMS} for f in FAMILIES} for kind in ['records','judgments']}
            s['counts']=counts;s['active_user_jobs']=len(live);save(s)
            complete_families=[f for f in FAMILIES if all(v==2271 for v in counts['judgments'][f].values())]
            if complete_families and complete_families!=s.get('reported_families',[]):
                with (EXP/'report.log').open('a') as stream:subprocess.run([sys.executable,str(ROOT/'systems/b131_multifamily_base/run.py'),'report'],cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1800)
                s['reported_families']=complete_families;save(s)
            if all(v==2271 for f in FAMILIES for v in counts['judgments'][f].values()):
                with (EXP/'report.log').open('w') as stream:subprocess.run([sys.executable,str(ROOT/'systems/b131_multifamily_base/run.py'),'report'],cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1800)
                s['status']='complete';s['completed_unix']=time.time();save(s);log('Complete: all 45420 predictions and judgments; five main tables added');return
            todo=[]
            for task in ACTIVE_TASKS:
                f=TASK_FAMILIES[task//10];node=task%10
                if f in s.get('model_errors',{}):continue
                if not (EXP/'downloads'/(f+'.complete.json')).exists() or active(s,'generation',task,live):continue
                if node and not all((EXP/'evaluation'/f/arm/'records'/(hashlib.sha256(ids[0].encode()).hexdigest()+'.json')).exists() for arm in ARMS):continue
                qs=[q for i,q in enumerate(ids) if node*8<=i%80<node*8+8]
                missing=any(not(EXP/'evaluation'/f/arm/'records'/(hashlib.sha256(q.encode()).hexdigest()+'.json')).exists() for q in qs for arm in ARMS)
                if not missing:continue
                key=('g',task);missing_polls[key]=missing_polls.get(key,0)+1
                if s['generation_attempts'].get(str(task),0) and missing_polls[key]<2:continue
                if s['generation_attempts'].get(str(task),0)>=3:
                    s.setdefault('model_errors',{})[f]='Generation task '+str(task)+' incomplete after three attempts';save(s);continue
                todo.append(task)
            submit(s,'generation',sorted(todo,key=lambda t:(t%10!=0,t)));live=queue();todo=[]
            for task in ACTIVE_TASKS:
                f=TASK_FAMILIES[task//10];shard=task%10
                if not all(v==2271 for v in counts['records'][f].values()) or active(s,'judge',task,live):continue
                qs=[q for i,q in enumerate(ids) if i%10==shard]
                missing=any(not(EXP/'evaluation'/f/arm/'judgments'/('b131_'+f+'_'+arm+'__'+q+'.json')).exists() for q in qs for arm in ARMS)
                if not missing:continue
                if s['judge_attempts'].get(str(task),0)>=3:raise RuntimeError('Judge task '+str(task)+' incomplete after three attempts')
                todo.append(task)
            submit(s,'judge',todo)
            if time.time()-last_log>60:log(json.dumps(counts));last_log=time.time()
            time.sleep(20)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            s['last_command_error']=str(e);save(s);log(str(e));time.sleep(30)
    raise RuntimeError('48-hour deadline exceeded')
if __name__=='__main__':
    try:main()
    except Exception as e:
        log('Stopped: '+repr(e))
        if STATE.exists():s=json.loads(STATE.read_text());s['status']='needs_attention';s['error']=repr(e);save(s)
        raise
