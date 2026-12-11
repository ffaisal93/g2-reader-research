"""Advance only after per-family cache parity; never tune on port outcomes."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from systems.b329_split_vllm_critic.run import ROOT, HERE, POLICY, FAMILIES, atomic, sha, row_for, finished_window


def queue():
    return [line.split('|') for line in subprocess.check_output(
        ['squeue','-h','-r','-u','faisalf','-o','%i|%P|%q|%T'],text=True).splitlines() if line.strip()]


def step():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        path=HERE/'STATE.json';state=json.loads(path.read_text());state.setdefault('pilot_jobs',{})
        gates={f:[json.loads(p.read_text()) for p in (HERE/'technical'/f).glob('*.json')] for f in FAMILIES}
        state['technical_counts']={f:len(v) for f,v in gates.items()}
        state['passed']={f:len(v)==4 and all(r['passed'] for r in v) for f,v in gates.items()}
        assert sha(POLICY/'FROZEN.json')==json.loads((HERE/'PROTOCOL.json').read_text())['frozen_scope_c_sha256']
        for f in FAMILIES:
            if state['passed'][f] and f not in state['pilot_jobs']:
                with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                    fcntl.flock(shared,fcntl.LOCK_EX)
                    if len(queue())>=20:continue
                    job=subprocess.check_output(['sbatch','--parsable','--array='+str(FAMILIES.index(f)),str(HERE/'frontier/pilot.sbatch')],text=True).strip().split(';')[0]
                    state['pilot_jobs'][f]=job
                    print(json.dumps(dict(pilot_job=job,family=f,technical_gate='passed4of4')),flush=True)
        # Use at most the single permitted develop slot (QOS permits two hours).
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
            fcntl.flock(shared,fcntl.LOCK_EX);items=queue()
            if not any(partition=='service' or qos=='develop' for uid,partition,qos,status in items):
                pending=[uid for uid,partition,qos,status in items if uid.startswith(state['technical_job']+'_') and status=='PENDING']
                if not pending:
                    pending=[uid for uid,partition,qos,status in items if status=='PENDING' and any(uid.startswith(j+'_') for j in state['pilot_jobs'].values())]
                if not pending and state.get('grade_job'):
                    pending=[uid for uid,partition,qos,status in items if status=='PENDING' and uid==state['grade_job']]
                if pending:
                    subprocess.run(['scontrol','update','JobId='+sorted(pending)[0],'Partition=service','QOS=develop'],check=True)
        # Preserve whole paired windows, never splice backends across hosts.
        state['counts']={phase:{f:sum(finished_window(f,row_for(i)) for i in range(4))
            for f in FAMILIES} for phase in ['native','split']}
        complete=all(n==4 for phase in state['counts'].values() for n in phase.values())
        graded=(HERE/'teacher/COMPLETE.json').exists()
        if complete and not graded and not state.get('grade_job'):
            from systems.b329_split_vllm_critic.grade import prepare
            prepare()
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as shared:
                fcntl.flock(shared,fcntl.LOCK_EX)
                if len(queue())<20:
                    state['grade_job']=subprocess.check_output(['sbatch','--parsable',str(HERE/'frontier/grade.sbatch')],text=True).strip().split(';')[0]
                    print(json.dumps(dict(offline_grade_job=state['grade_job'])),flush=True)
        state.update(unix=time.time(),phase='pilot_complete' if graded else 'pilot_collected_requires_quality_audit' if complete else 'gated_backend_port',max_expanded_jobs=20)
        atomic(path,state)
        if complete:
            from systems.b329_split_vllm_critic.report import main
            main()
        return complete and graded


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    while not step():
        if a.once:break
        time.sleep(20)
