"""Matched graph method, with grouped Slurm allocations and global node limits."""
import fcntl,subprocess,traceback,socket
from systems.b358_global_qwen35_4b.common import *

def phase_name_is_bulk(stage):
    return stage.startswith('nodes_') or stage=='full'

def queue():
    return [s.split('|') for s in subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%P|%D'],text=True).splitlines() if s.strip()]

def counts(iteration):
    files={int(p.stem) for p in (HERE/'node_parts'/str(iteration)).glob('*.json') if p.stem.isdigit()}
    n=json.loads((HERE/'MANIFEST.json').read_text())['nodes']
    done={b for b in range(BATCHES) if all(i in files for w in range(WORKERS) for i in range(b*WORKERS+w,n,BATCHES*WORKERS))}
    atomic(HERE/'legacy_shards'/(str(iteration)+'.json'),dict(protected_shards=[],unix=time.time()))
    return done,len(files)

def report(state,final=False):
    from systems.b358_global_qwen35_4b.report import main
    main(state)

def advance(state):
    if not (HERE/'SMOKE_PASS.json').exists():return 'smoke',0,[0]
    state.setdefault('ingestion_started_unix',time.time())
    for iteration in range(4):
        done,n=counts(iteration);state.update(iteration=iteration,completed_nodes=n,completed_node_batches=len(done),node_batches=BATCHES)
        if len(done)<BATCHES:return 'nodes_'+str(iteration),iteration,[i for i in range(BATCHES) if i not in done]
        if not (graph_dir(iteration)/'COMPLETE.json').exists():
            state['phase']='merge_'+str(iteration);atomic(HERE/'STATE.json',state)
            subprocess.run([str(ROOT.parent/'multilingual_uncertainty/.venv/bin/python'),'-u','-B','-c',
                'from systems.b358_global_qwen35_4b.graph import merge; merge('+str(iteration)+')'],check=True)
    if not (HERE/'INGESTION_TIMING.json').exists():
        from systems.b358_global_qwen35_4b.audit import ingestion_timing
        ingestion_timing()
    state.setdefault('ingestion_finished_unix',time.time())
    rows=read(HERE/'INPUTS.jsonl');done={i for i in range(BATCHES) if all((HERE/'full'/FAMILY/stem(r)).exists() for w in range(WORKERS) for r in rows[i*WORKERS+w::BATCHES*WORKERS])}
    state['answers']=sum((HERE/'full'/FAMILY/stem(r)).exists() for r in rows)
    if len(done)<BATCHES:return 'full',0,[i for i in range(BATCHES) if i not in done]
    if not (HERE/'teacher/PREPARATION.json').exists():
        from systems.b358_global_qwen35_4b.grade import prepare
        prepare()
    todo=[i for i in range(8) if not (HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists()]
    if todo:return 'grade',0,todo
    from systems.b358_global_qwen35_4b.audit import main
    main();return None,0,[]

def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic(HERE/'CONTROLLER.json',dict(host=socket.gethostname(),pid=os.getpid(),job=os.environ.get('SLURM_JOB_ID'),unix=time.time()))
        start=time.time()
        while True:
            state=json.loads((HERE/'STATE.json').read_text())
            try:
                q=queue();active={r[0] for r in q}
                own=any(s['job']+'_0' in active for s in state['submissions'])
                if not own:
                    stage,iteration,pending=advance(state)
                    if stage is None:
                        state['phase']='complete';atomic(HERE/'STATE.json',state);report(state,True)
                        subprocess.run([str(ROOT.parent/'multilingual_uncertainty/.venv/bin/python'),'-B','-m','systems.b349_updated_refine_suite.comparison'],check=True)
                        return
                    state['phase']=stage;atomic(HERE/'STATE.json',state)
                    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
                        fcntl.flock(submit_lock,fcntl.LOCK_EX);q=queue();used=sum(int(r[3]) for r in q if r[2]!='service')
                        selected=pending[:max(0,25-used)]
                        # One extended allocation can run at a time. Avoid a
                        # one-node graph allocation blocking a queued large run.
                        if phase_name_is_bulk(stage) and len(selected)<min(8,len(pending)):
                            selected=[]
                            state['waiting_for_bulk_node_capacity']=True
                        if selected:
                            assert all(sum(i in s['indices'] and s['stage']==stage for s in state['submissions'])<12 for i in selected),'Retries exhausted'
                            phase='nodes' if stage.startswith('nodes_') else stage
                            cmd=['sbatch','--parsable','--nodes='+str(len(selected)),'--ntasks='+str(len(selected)),
                                 '--array=0','--export=ALL,G2_PHASE='+phase+',G2_ITERATION='+str(iteration)+',G2_BATCH_LIST='+':'.join(map(str,selected)),
                                 str(HERE/'frontier/group.sbatch')]
                            job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
                            state['submissions'].append(dict(stage=stage,indices=selected,job=job,nodes=len(selected),grouped=True,unix=time.time()))
                state['unix']=time.time();atomic(HERE/'STATE.json',state);report(state)
                if time.time()-start>6000:
                    job=subprocess.check_output(['sbatch','--parsable','--dependency=afterany:'+os.environ['SLURM_JOB_ID'],str(HERE/'frontier/controller.sbatch')],text=True).strip()
                    atomic(HERE/'NEXT_CONTROLLER.json',dict(job=job));return
            except Exception:
                state['last_error']=traceback.format_exc();print(state['last_error'],flush=True);atomic(HERE/'STATE.json',state)
                if 'Retries exhausted' in state['last_error']:raise
            time.sleep(30)
if __name__=='__main__':main()
