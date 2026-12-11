"""Resume intact paired cost windows while respecting the shared20-job cap."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from systems.b328_compiled_source_policy.target_cost import HERE, POLICY, ROOT, read, atomic
from systems.b328_compiled_source_policy.policy import FAMILIES
from systems.b292_trained_source_critic.workflow import queue


def step():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return False
        path=HERE/'WORKFLOW_STATE.json'
        state=json.loads(path.read_text()) if path.exists() else dict(jobs=[])
        if state['jobs']:
            status=subprocess.check_output(['sacct','-n','-X','-j',','.join(state['jobs']),'--format=JobID%40,State%35','--parsable2'],text=True)
            assert not any(w in status for w in ['FAILED','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','TIMEOUT']),status
        rows=read(HERE/'INPUTS.jsonl')
        done={f:{json.loads(p.read_text())['id'] for p in (HERE/'records'/f).glob('*.json') if json.loads(p.read_text()).get('complete')} for f in FAMILIES}
        active=queue()
        tasks=[t for t in range(15) if not any(j+'_'+str(t) in active for j in state['jobs']) and any(rows[4*(t//3)+i]['id'] not in done[FAMILIES[t%3]] for i in range(4))]
        if tasks:
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared,fcntl.LOCK_EX)
                tasks=tasks[:max(0,20-len(queue()))]
                if tasks:
                    env=os.environ.copy();env['TMPDIR']='/tmp'
                    for k in ['RUNTIME','HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_HOME']:env.pop(k,None)
                    job=subprocess.check_output(['sbatch','--parsable','--export=ALL','--array='+','.join(map(str,tasks)),str(POLICY/'frontier/target_cost.sbatch')],env=env,text=True).strip().split(';')[0]
                    state['jobs'].append(job)
                    print(json.dumps(dict(job=job,tasks=tasks)),flush=True)
        complete=all(len(v)==20 for v in done.values())
        state.update(unix=time.time(),counts={f:len(v) for f,v in done.items()},phase='paired_cost_complete_requires_report' if complete else 'paired_actual_cost_collection',max_expanded_jobs=20)
        atomic(path,state)
        return complete


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    while not step():
        if a.once:break
        time.sleep(20)
