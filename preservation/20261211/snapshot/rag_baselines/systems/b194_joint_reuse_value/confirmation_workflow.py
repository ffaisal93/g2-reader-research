"""Launch only after all mechanics checks, resume incomplete fixed shards."""
import fcntl,hashlib,json,time
from systems.b194_joint_reuse_value.collect import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run

def pending():
    rows=sorted(read(SOURCE/'splits/confirmation/generation.jsonl'),key=lambda r:hashlib.sha256(('joint-first-shard191'+r['id']).encode()).hexdigest())
    todo=[]
    for task in range(32):
        family=['q3','q35'][task%2];node=task//2
        ids=[r['id'] for s in range(node*4,node*4+4) for r in rows[s::64]]
        if any(not (HERE/'confirmation_serving'/family/(hashlib.sha256(q.encode()).hexdigest()+'.json')).exists() for q in ids):todo.append(task)
    return todo

def main():
    lock=(HERE/'confirmation_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        smoke=[json.loads(p.read_text()) for f in ['q3','q35'] for p in (HERE/'integrated_smoke'/f).glob('*.json')]
        assert all(all(r['checks'].values()) for r in smoke), 'Mechanics failed; no confirmation launch'
        if len(smoke)==8:break
        time.sleep(20)
    atomic(HERE/'MECHANICS_PASS.json',dict(questions=8,all_checks_pass=True,quality_outcomes_inspected=False,cost_quality_success_claim=False))
    statepath=HERE/'CONFIRMATION_JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[])
    while True:
        q=queue();todo=pending();owned=[v for v in q if any(v[0]==j or v[0].startswith(j+'_') for j in state['jobs'])];active=bool(owned)
        active_tasks={int(v[0].rsplit('_',1)[1]) for v in owned}
        atomic(HERE/'CONFIRMATION_STATE.json',dict(complete={f:len(list((HERE/'confirmation_serving'/f).glob('*.json'))) for f in ['q3','q35']},pending_tasks=todo,quality_outcomes_inspected=False))
        if not todo and not active:return
        launchable=[t for t in todo if t not in active_tasks]
        if launchable:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            tasks=launchable[:max(0,20-len(q))]
            if tasks:
                j=submit(str(HERE/'frontier/confirmation.sbatch'),tasks)
                if j:state['jobs'].append(j);atomic(statepath,state)
        time.sleep(25)

if __name__=='__main__':main()
