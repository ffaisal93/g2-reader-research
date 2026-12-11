"""Pack remaining whole comparisons onto all four reader pairs per node."""
import fcntl,hashlib,json,time
from systems.b191_joint_first_value.collect import HERE,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run

def main():
    lock=(HERE/'confirmation_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    statepath=HERE/'CONFIRMATION_JOBS.json';state=json.loads(statepath.read_text());oldjobs=list(state['jobs'])
    for row in queue():
        if row[2]=='PENDING' and any(row[0]==j or row[0].startswith(j+'_') for j in oldjobs):run(['scancel',row[0]])
    while True:
        q=queue();owned=[v for v in q if any(v[0]==j or v[0].startswith(j+'_') for j in state['jobs'])]
        if owned:time.sleep(20);continue
        todo=[];counts={}
        for i,f in enumerate(['q3','q35']):
            ids=[r['id'] for r in read(SOURCE/'splits/confirmation/generation.jsonl') if not (HERE/'confirmation_serving'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
            counts[f]=200-len(ids);atomic(HERE/('packed_pending_'+f+'.json'),ids)
            if ids:todo.append(i)
        atomic(HERE/'CONFIRMATION_STATE.json',dict(complete=counts,packed_remaining=True,quality_outcomes_inspected=False))
        if not todo:return
        for j in state['jobs']:
            status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
        if len(q)+len(todo)<=20:
            j=submit(str(HERE/'frontier/packed.sbatch'),todo)
            if j:state['jobs'].append(j);atomic(statepath,state)
        time.sleep(20)
if __name__=='__main__':main()
