"""Bounded complete G2 run: pilot -> probe -> all graphs -> all QA -> judge."""
import fcntl,hashlib,json,subprocess,time,traceback
from systems.b333_g2_reader.driver import ROOT,HERE,FAMILIES,read,atomic,stem,pool_ready
from systems.b333_g2_reader.graph import path_for


def queue():
    raw=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%P'],text=True)
    return [r.split('|') for r in raw.splitlines() if r.strip() and 'gpu' in r.split('|')[2].lower()]


def submit(script,indices):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=queue()
        indices=indices[:max(0,25-len(current))]
        if not indices:return None
        extended=script in {'graphs.sbatch','full.sbatch','grade.sbatch'} and not any('extended' in row[3].split(',') for row in current)
        if extended:indices=indices[:1]
        options=['--time-min=01:00:00'] if script=='graphs.sbatch' and any(i//3<2 for i in indices) else []
        if extended:options+=['--partition=extended']
        result=subprocess.run(['sbatch','--parsable',*options,'--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)],text=True,capture_output=True)
        if result.returncode:
            with (HERE/'SUBMISSION_ERRORS.jsonl').open('a') as stream:stream.write(json.dumps(dict(unix=time.time(),script=script,indices=indices,error=result.stderr))+'\n')
            print('Submission deferred: '+result.stderr.strip(),flush=True)
            return None
        job=result.stdout.strip().split(';')[0]
        return dict(job=job,indices=indices,unix=time.time())


def stage(state,name,total,done,active,script,attempt_limit=8,ready=None):
    submissions=state.setdefault(name+'_submissions',[])
    running={i for s in submissions for i in s['indices'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['indices'] and i not in s.get('superseded_indices',[]) for s in submissions) for i in range(total)}
    failed=[i for i in range(total) if i not in done and i not in running and attempts[i]>=attempt_limit and (ready is None or i in ready)]
    if failed:
        state.update(phase='requires_'+name+'_repair',failed_tasks=failed);return 'failed'
    pending=[i for i in range(total) if i not in done and i not in running and (ready is None or i in ready)]
    # Finish cached partial batches before spending another model startup on
    # fresh work; this also prevents interrupted backfill batches starving.
    pending.sort(key=lambda i:(0 if attempts[i] else 1,attempts[i],i))
    result=submit(script,pending)
    if result:
        submissions.append(result);atomic(HERE/'STATE.json',state)
    return 'done' if len(done)==total else 'running'


def prepare():
    for path in ['logs','probe','full','teacher/primary','graphs']:(HERE/path).mkdir(parents=True,exist_ok=True)
    state=json.loads((HERE/'STATE.json').read_text()) if (HERE/'STATE.json').exists() else {}
    if 'graph_pilot_submissions' not in state:
        retry=json.loads((HERE/'PILOT_RETRY_JOB.json').read_text())
        state['graph_pilot_submissions']=[retry]
        atomic(HERE/'STATE.json',state)


def freeze():
    path=HERE/'RUN_PROTOCOL.json'
    if path.exists():return
    prep=json.loads((HERE/'PREPARATION.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    atomic(path,dict(questions=2271,families=FAMILIES,graph_documents_per_family=1277,
        source_pool_sha256=sha(ROOT/'experiments/b332_question_pool/POOLS.json'),inputs_sha256=sha(HERE/'INPUTS.jsonl'),
        pinned_upstream_commit=prep['upstream_commit'],parsed_source_revision=prep['parsed_revision'],
        no_qa_training=True,no_teacher_or_references_online=True,model_roles='Each family uses its own frozen small reader in every VLM role; shared BGE-base-en-v1.5 encoder.',
        graph_evolution_iterations=3,retrieval_candidates_per_query_including_neighbors=5,maximum_planning_rounds=3,
        graph_node_initialization='Pinned upstream MinerU text splitting and figure/context prompts; graph built per source document and combined only within allowed question pool.',
        generation='Online greedy temperature0, thinking disabled; upstream online role caps. Offline initialization cap8192, evolution2048, structured-output failures may retry at native graph temperature0.7; all attempts recorded. <=12 image crops, per-image1003520 pixels, max_model_len32768.',
        graph_cache='Offline initialization and evolution checkpoints reused only for the same source document/reader. Online answers and stages are always freshly generated.',
        timing='Online includes graph load/retrieval/query encoding; excludes graph building/model load/warmup. Graph-build attempts journaled separately including failed attempts.',
        gpu_job_limit=25,gpus_per_node=8,cpu_job_limit=25,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in list((ROOT/'systems/b333_g2_reader').glob('*.py'))+list((HERE/'frontier').glob('*'))}))


def step():
    from systems.b333_g2_reader.report import main as report
    state=json.loads((HERE/'STATE.json').read_text());active={r[0] for r in queue()}
    pilot=read(HERE/'PILOT_DOCUMENTS.jsonl')
    pilot_done={i for i,f in enumerate(FAMILIES) if all(path_for(d,f).exists() for d in pilot)}
    status=stage(state,'graph_pilot',3,pilot_done,active,'pilot.sbatch')
    if status=='failed':
        state['unix']=time.time();atomic(HERE/'STATE.json',state);report();return True
    state['phase']='graph_pilot'
    probes=[dict(id='g2_technical_'+str(i)) for i in range(8)]
    probe_done={i for i,f in enumerate(FAMILIES) if all((HERE/'probe'/f/stem(r)).exists() for r in probes)
        and any(json.loads((HERE/'probe'/f/stem(r)).read_text())['modes']['g2_reader']['answer'].strip() for r in probes)}
    status=stage(state,'probe',3,probe_done,active,'probe.sbatch',ready=pilot_done)
    if status=='failed':
        state['unix']=time.time();atomic(HERE/'STATE.json',state);report();return True
    if pilot_done:state['phase']='online_probe'
    files={f:{p.name for p in (HERE/'graphs'/f).glob('*.json')} for f in FAMILIES}
    state['graph_counts']={f:len(files[f]) for f in FAMILIES}
    if (HERE/'INVENTORY_COMPLETE.json').exists() and probe_done:
        freeze()
        bins=json.loads((HERE/'GRAPH_SHARDS.json').read_text())
        graph_done={i for i in range(144) if all(path_for(r,FAMILIES[i%3]).name in files[FAMILIES[i%3]] for worker in range(8) for r in bins[8*(i//3)+worker])}
        status=stage(state,'graphs',144,graph_done,active,'graphs.sbatch',ready={i for i in range(144) if i%3 in probe_done})
        if status=='failed':
            state['unix']=time.time();atomic(HERE/'STATE.json',state);report();return True
        state['phase']='full_graph_construction'
        rows=read(HERE/'INPUTS.jsonl');outputs={f:{p.name for p in (HERE/'full'/f).glob('*.json')} for f in FAMILIES}
        full_done={i for i in range(144) if all(stem(r) in outputs[FAMILIES[i%3]] for worker in range(8) for r in rows[8*(i//3)+worker::384])}
        full_ready={i for i in range(144) if any(stem(r) not in outputs[FAMILIES[i%3]] and pool_ready(r,FAMILIES[i%3],files[FAMILIES[i%3]]) for worker in range(8) for r in rows[8*(i//3)+worker::384])}
        status=stage(state,'full',144,full_done,active,'full.sbatch',ready=full_ready)
        state['qa_counts']={f:len(outputs[f]) for f in FAMILIES}
        if status=='failed':
            state['unix']=time.time();atomic(HERE/'STATE.json',state);report();return True
        if state.get('full_submissions'):state['phase']='full_qa_generation'
        if status=='done':
            from systems.b333_g2_reader.grade import prepare as prepare_grade
            if not (HERE/'teacher/PREPARATION.json').exists():prepare_grade()
            done={i for i in range(25) if (HERE/'teacher'/f'COMPLETE_{i}.json').exists()}
            status=stage(state,'grade',25,done,active,'grade.sbatch')
            if status!='failed':state['phase']='complete' if status=='done' else 'offline_grading'
            if status in ['done','failed']:
                state['unix']=time.time();atomic(HERE/'STATE.json',state);report();return True
    state['full_graph_construction_started']=bool(state.get('graphs_submissions'))
    state['full_qa_evaluation_started']=bool(state.get('full_submissions'))
    state['unix']=time.time();atomic(HERE/'STATE.json',state);report()
    print(json.dumps({k:state[k] for k in ['phase','graph_counts','qa_counts','failed_tasks'] if k in state}),flush=True)
    return False


def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        while True:
            try:
                if step():return
            except Exception:
                error=traceback.format_exc();print(error,flush=True)
                with (HERE/'CONTROLLER_ERRORS.jsonl').open('a') as stream:stream.write(json.dumps(dict(unix=time.time(),error=error))+'\n')
                time.sleep(30)
                continue
            time.sleep(10)


if __name__=='__main__':main()
