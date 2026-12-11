#!/usr/bin/env python3
"""Unattended submission, bounded retries and final reporting; at most 20 jobs."""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'experiments/b128_matched_512'
STATE=EXP/'WORKFLOW_STATE.json'
ARMS=['b47draft_visual512','b47draft_text512','b47draft_aware512','b108_base512','b108_b47512']

def save(state):
    state['updated_unix']=time.time()
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(STATE)

def event(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),message,flush=True)

def queue():
    p=subprocess.run(['squeue','-u',os.environ.get('USER','faisalf'),'-h','-r','-o','%i'],capture_output=True,text=True,check=True,timeout=30)
    return set(p.stdout.split())

def submit(script,tasks,state,kind):
    available=max(0,20-len(queue()));tasks=tasks[:available]
    if not tasks:return []
    array=','.join(map(str,tasks))+'%'+str(len(tasks))
    p=subprocess.run(['sbatch','--parsable','--array='+array,str(script)],cwd=ROOT,capture_output=True,text=True,check=True,timeout=60)
    array_id=p.stdout.strip().split(';')[0];assert array_id.isdigit(),p.stdout
    state[kind+'_arrays'].append({'id':array_id,'tasks':tasks})
    for task in tasks:state[kind+'_attempts'][str(task)]=state[kind+'_attempts'].get(str(task),0)+1
    save(state);event('Submitted '+kind+' array '+array_id+' tasks '+str(tasks));return tasks

def active_task(state,kind,task,live):
    return any(task in r['tasks'] and (r['id']+'_'+str(task) in live or r['id'] in live) for r in state[kind+'_arrays'])

def main():
    lock=(EXP/'WORKFLOW.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (EXP/'WORKFLOW.pid').write_text(str(os.getpid())+'\n')
    state=json.loads(STATE.read_text()) if STATE.exists() else {
        'status':'running','generation_arrays':[{'id':'5778231','tasks':list(range(20))}],
        'generation_attempts':{str(t):1 for t in range(20)},'judge_arrays':[],'judge_attempts':{},
        'job_limit':20,'scope':'five configurations x two model families x 2271 questions',
        'final_tables':'four selected model-specific comparisons, short method names, shared 512-token text/solver limits'}
    if state.get('status')=='complete':event('Already complete');return
    save(state)
    ids={f:[json.loads(l)['id'] for l in (EXP/('data/'+f+'_base.jsonl')).open()] for f in ['q3','q35']}
    assert len(ids['q3'])==len(ids['q35'])==2271
    gentasks={}
    for task in range(20):
        if task<6:f,profile,node,shards='q3','base',task,48
        elif task<12:f,profile,node,shards='q35','base',task-6,48
        elif task<16:f,profile,node,shards='q3','b47',task-12,32
        else:f,profile,node,shards='q35','b47',task-16,32
        gentasks[task]=(f,ARMS[:4] if profile=='base' else ARMS[4:],
            [q for i,q in enumerate(ids[f]) if node*8<=i%shards<node*8+8])
    missing_polls={};deadline=time.time()+86400;last_log=0
    env=dict(os.environ,PYTHONPATH=str(ROOT))
    event('Workflow active; remaining submissions and table generation are automatic')
    while time.time()<deadline:
        try:
            live=queue()
            predictions={f:{a:len(list((EXP/('evaluation/'+f+'/'+a+'/records')).glob('*.json'))) for a in ARMS} for f in ids}
            judged={f:{a:len(list((EXP/('evaluation/'+f+'/'+a+'/judgments')).glob('*.json'))) for a in ARMS} for f in ids}
            state['predictions']=predictions;state['judgments']=judged;state['active_user_jobs']=len(live)
            ready={f:all(n==2271 for n in predictions[f].values()) for f in ids}
            if all(all(n==2271 for n in judged[f].values()) for f in ids):
                state['status']='finalizing';save(state)
                with (EXP/'report.log').open('w') as stream:
                    subprocess.run([sys.executable,str(ROOT/'systems/b128_matched_512/run.py'),'report'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=1800)
                with (EXP/'table_update.log').open('a') as stream:
                    subprocess.run([sys.executable,str(ROOT/'systems/b128_matched_512/update_tables.py'),'--apply'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=300)
                state['status']='complete';state['completed_unix']=time.time();save(state)
                event('Complete: all 22710 judgments, reports and four final tables recorded');return
            retry_gen=[]
            for task,(f,arms,questions) in gentasks.items():
                if ready[f] or active_task(state,'generation',task,live):continue
                missing=any(not (EXP/('evaluation/'+f+'/'+a+'/records')/(hashlib.sha256(q.encode()).hexdigest()+'.json')).exists() for a in arms for q in questions)
                if not missing:continue
                key='g'+str(task);missing_polls[key]=missing_polls.get(key,0)+1
                if missing_polls[key]<2:continue
                if state['generation_attempts'].get(str(task),0)>=3:raise RuntimeError('Generation task '+str(task)+' needs attention after three attempts')
                retry_gen.append(task)
            submit(EXP/'frontier/generate.sbatch',retry_gen,state,'generation')
            todo=[]
            live=queue()
            for task in range(20):
                f='q3' if task<10 else 'q35';shard=task%10
                if not ready[f] or active_task(state,'judge',task,live):continue
                questions=[q for i,q in enumerate(ids[f]) if i%10==shard]
                missing=any(not (EXP/('evaluation/'+f+'/'+a+'/judgments')/('b128_'+f+'_'+a+'__'+q+'.json')).exists() for a in ARMS for q in questions)
                if not missing:continue
                if state['judge_attempts'].get(str(task),0)>=3:raise RuntimeError('Judge task '+str(task)+' needs attention after three attempts')
                todo.append(task)
            submit(EXP/'frontier/judge.sbatch',todo,state,'judge')
            save(state)
            if time.time()-last_log>=60:event('Progress '+json.dumps({'predictions':predictions,'judgments':judged}));last_log=time.time()
            time.sleep(20)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
            event('Transient command failure: '+str(error));state['last_command_error']=str(error);save(state);time.sleep(30)
    raise RuntimeError('Workflow submission deadline reached; see saved state')

if __name__=='__main__':
    try:main()
    except Exception as error:
        event('Workflow stopped: '+repr(error))
        if STATE.exists():
            state=json.loads(STATE.read_text());state['status']='needs_attention';state['error']=repr(error);save(state)
        raise
