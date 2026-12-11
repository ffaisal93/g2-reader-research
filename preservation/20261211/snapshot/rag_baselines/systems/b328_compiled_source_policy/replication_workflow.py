"""Bounded fixed80-case cost replication, shared20-job submission cap."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from systems.b328_compiled_source_policy.cost_replication import HERE, POLICY, ROOT, read, atomic
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        p=HERE/'WORKFLOW_STATE.json';s=json.loads(p.read_text()) if p.exists() else dict(jobs=[])
        if s['jobs']:
            status=subprocess.check_output(['sacct','-n','-X','-j',','.join(s['jobs']),'--format=JobID%40,State%35','--parsable2'],text=True)
            assert not any(w in status for w in ['FAILED','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','TIMEOUT']),status
        rows=read(HERE/'INPUTS.jsonl');done={v['id'] for p in (HERE/'records').glob('*.json') if (v:=json.loads(p.read_text()))['complete']};active=queue()
        tasks=[t for t in range(20) if not any(j+'_'+str(t) in active for j in s['jobs']) and any(rows[4*t+i]['id'] not in done for i in range(4))]
        if tasks:
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared,fcntl.LOCK_EX);tasks=tasks[:max(0,20-len(queue()))]
                if tasks:
                    env=os.environ.copy();env['TMPDIR']='/tmp'
                    for k in ['RUNTIME','HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_HOME']:env.pop(k,None)
                    job=subprocess.check_output(['sbatch','--parsable','--export=ALL','--array='+','.join(map(str,tasks)),str(POLICY/'frontier/cost_replication.sbatch')],env=env,text=True).strip().split(';')[0];s['jobs'].append(job)
                    print(json.dumps(dict(job=job,tasks=tasks)),flush=True)
        # Keep the single allowed short-job service slot useful if batch is
        # priority-blocked. Only this workflow's own pending tasks may move.
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX)
            listing=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%P|%q|%T'],text=True)
            items=[line.split('|') for line in listing.splitlines() if line.strip()]
            if not any(partition=='service' or qos=='develop' for uid,partition,qos,status in items):
                pending=[uid for uid,partition,qos,status in items if status=='PENDING' and any(uid.startswith(j+'_') for j in s['jobs'])]
                if pending:
                    uid=sorted(pending)[0]
                    moved=subprocess.run(['scontrol','update','JobId='+uid,'Partition=service','QOS=develop'],capture_output=True,text=True)
                    if moved.returncode==0:
                        s.setdefault('service_moves',[]).append(dict(job=uid,unix=time.time(),reason='Use the one allowed idle develop slot; no new allocation or actor change.'))
                        print(json.dumps(dict(service_move=uid)),flush=True)
        complete=len(done)==80;s.update(unix=time.time(),complete=len(done),expected=80,max_expanded_jobs=20,phase='fixed_replication_complete_requires_report' if complete else 'fixed_replication_collection');atomic(p,s);return complete


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    while not step():
        if a.once:break
        time.sleep(20)
