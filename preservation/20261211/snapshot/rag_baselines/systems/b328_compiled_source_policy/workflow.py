"""Frozen confirmation continuation; up to19 QA nodes plus1 offline teacher."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

from systems.b328_compiled_source_policy.policy import HERE as POLICY, ROOT, FAMILIES
from systems.b328_compiled_source_policy.fresh import HERE
from systems.b323_drvt_completion.run import read,atomic
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        state=json.loads((HERE/'WORKFLOW_STATE.json').read_text())
        jobs=state['collect_jobs']+state['grade_jobs']
        if jobs:
            status=subprocess.check_output(['sacct','-n','-X','-j',','.join(jobs),'--format=JobID%40,State%35','--parsable2'],text=True)
            assert not any(w in status for w in ['FAILED','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','TIMEOUT']),status
        rows=read(HERE/'INPUTS.jsonl')
        done={f:{json.loads(p.read_text())['id'] for p in (HERE/'records'/f).glob('*.json') if json.loads(p.read_text()).get('complete')} for f in FAMILIES}
        active=queue()
        def owner_active(kind,task):
            return any(j+'_'+str(task) in active for j in state[kind])
        def submit(script,tasks,kind):
            if not tasks:
                return
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared,fcntl.LOCK_EX)
                capacity=max(0,20-len(queue()))
                if kind=='collect_jobs':
                    qa=sum(any(uid.startswith(j+'_') for j in state['collect_jobs']) for uid in queue())
                    capacity=min(capacity,max(0,19-qa))
                tasks=tasks[:capacity]
                if not tasks:
                    return
                env=os.environ.copy();env['TMPDIR']='/tmp'
                for key in ['RUNTIME','HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_HOME']:
                    env.pop(key,None)
                job=subprocess.check_output(['sbatch','--parsable','--export=ALL','--array='+','.join(map(str,tasks)),str(POLICY/'frontier'/script)],env=env,text=True).strip().split(';')[0]
                state[kind].append(job)
                print(json.dumps(dict(job=job,script=script,tasks=tasks)),flush=True)
        missing=[]
        for task in range(36):
            family=FAMILIES[task%3];node=task//3
            if not owner_active('collect_jobs',task) and any(rows[4*node+i]['id'] not in done[family] for i in range(4)):
                missing.append(task)
        submit('confirm.sbatch',missing,'collect_jobs')
        count=sum(map(len,done.values()))
        prepared=HERE/'teacher/PREPARATION.json'
        if count and (not prepared.exists() or json.loads(prepared.read_text())['groups']!=count):
            subprocess.run([sys.executable,'-B','-m','systems.b328_compiled_source_policy.primary','prepare'],cwd=ROOT,check=True)
        remaining=[]
        if prepared.exists():
            remaining=[r for r in read(HERE/'teacher/primary_inputs.jsonl') if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
            if remaining and not owner_active('grade_jobs',0):
                submit('confirm_grade.sbatch',[0],'grade_jobs')
        complete=count==144 and prepared.exists() and json.loads(prepared.read_text())['groups']==144 and not remaining
        state.update(unix=time.time(),phase='frozen_confirmation_complete_requires_report' if complete else 'frozen_actual_confirmation_and_grading',
            counts={f:len(v) for f,v in done.items()},labels_remaining=len(remaining),max_expanded_jobs=20)
        atomic(HERE/'WORKFLOW_STATE.json',state)
        return complete


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');a=parser.parse_args()
    while not step():
        if a.once:
            break
        time.sleep(20)
