"""Resume frozen confirmation generation; grading requires a separate release."""
import fcntl,hashlib,json,math,time
from systems.b178_solver_prefill_value.data import HERE,SOURCE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own

def main():
    lock=(HERE/'confirmation_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        state=json.loads((HERE/'CONFIRMATION_JOBS.json').read_text());q=queue();rows=read(SOURCE/'splits/confirmation/generation.jsonl')
        generated={json.loads(p.read_text())['id'] for p in (HERE/'confirmation_serving/q3').glob('*.json')};assert len(generated)<=200
        jobs=[j for j in state['jobs'] if j];active=any(any(v[0]==j or v[0].startswith(j+'_') for j in jobs) for v in q)
        atomic(HERE/'CONFIRMATION_STATE.json',dict(completed=len(generated),expected=200,generation_active=active,threshold_and_weights_frozen=True,quality_outcomes_not_used_for_selection=True,verified_success=False))
        if len(generated)==200 and not active:return
        if not active:
            for j in jobs:
                states=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                if any(x in states for x in ['FAILED','OUT_OF_MEMORY']):raise RuntimeError('Inspect confirmation failure before retry: '+j+' '+states)
            room=20-len(q)
            if room>0:
                pending=[r['id'] for r in rows if r['id'] not in generated];wave=len(state['jobs']);nodes=min(room,max(1,math.ceil(len(pending)/8)))
                ids=HERE/('CONFIRMATION_PENDING_WAVE'+str(wave)+'.json');atomic(ids,pending)
                worker=(HERE/'frontier/confirmation_worker.sh').read_text().rstrip()+' --pending-ids "'+str(ids)+'"\n'
                wp=HERE/'frontier'/('confirmation_wave'+str(wave)+'_worker.sh');wp.write_text(worker)
                script=(HERE/'frontier/confirmation.sbatch').read_text().replace('CASCADE_SHARDS=64','CASCADE_SHARDS='+str(nodes*4)).replace('frontier/confirmation_worker.sh','frontier/'+wp.name)
                sp=HERE/'frontier'/('confirmation_wave'+str(wave)+'.sbatch');sp.write_text(script)
                j=submit(str(sp),list(range(nodes)))
                if j:
                    state['jobs'].append(j);state.setdefault('scheduling_only_waves',[]).append(dict(job=j,pending=len(pending),nodes=nodes,pending_ids_sha256=hashlib.sha256(ids.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(wp.read_bytes()).hexdigest()))
                    atomic(HERE/'CONFIRMATION_JOBS.json',state)
        route_own(jobs);time.sleep(25)
if __name__=='__main__':main()
