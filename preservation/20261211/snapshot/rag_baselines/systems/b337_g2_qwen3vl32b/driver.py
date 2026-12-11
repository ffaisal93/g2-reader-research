"""G2 graph and QA stages, using all eight independent reader GPUs per node."""
import argparse,asyncio,hashlib,json,os,socket,time,fcntl
from contextlib import closing
from systems.b337_g2_qwen3vl32b.bootstrap import ROOT,HERE
from systems.b337_g2_qwen3vl32b.backend import Runtime
from systems.b337_g2_qwen3vl32b.graph import build,path_for
FAMILIES=['q3vl_32b'];METHODS=['g2_reader'];SOURCE=ROOT/'experiments/b330_scope_deployment'


def read(path):return [json.loads(line) for line in path.open() if line.strip()]
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
def stem(row):return hashlib.sha256(row['id'].encode()).hexdigest()+'.json'


def pool_ready(row,family,files):
    """A question can start only after every allowed source graph is complete."""
    return bool(row['allowed_documents']) and all(
        path_for(dict(dataset=row['dataset'],document=document),family).name in files
        for document in row['allowed_documents'])


def claimed_rows(rows,folder,family):
    """Distribute one fixed node batch without duplicate generation.

    Locks live through warmup, generation and atomic output publication. They
    are released automatically after an interrupted worker exits.
    """
    locks=HERE/'qa_locks'/family;locks.mkdir(parents=True,exist_ok=True)
    for row in rows:
        destination=folder/stem(row)
        if destination.exists():continue
        with (locks/(stem(row)+'.lock')).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if destination.exists():continue
            yield row


def collect(args):
    family=FAMILIES[args.task%1];runtime=Runtime(args.endpoint,family)
    if args.phase=='probe':
        documents=read(HERE/'PILOT_DOCUMENTS.jsonl')
        rows=[dict(id='g2_technical_'+str(i),dataset=d['dataset'],question='What is the main subject discussed in this document?',allowed_documents=[d['document']]) for i,d in enumerate(documents)]
        rows=rows[args.worker::4];folder=HERE/'probe'/family
    elif args.phase=='graphs':
        shard=4*(args.task//1)+args.worker
        rows=json.loads((HERE/'GRAPH_SHARDS.json').read_text())[shard]
        for row in rows:
            if path_for(row,family).exists():continue
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:break
            tick=time.perf_counter();status='failed'
            try:
                asyncio.run(build(row,runtime));status='complete'
            finally:
                journal=HERE/'graph_attempts'/family/(path_for(row,family).stem+'.jsonl');journal.parent.mkdir(parents=True,exist_ok=True)
                with journal.open('a') as stream:stream.write(json.dumps(dict(status=status,wall_seconds=time.perf_counter()-tick,job=os.environ.get('SLURM_JOB_ID')))+'\n')
        return
    else:
        shard=4*(args.task//1)+args.worker
        all_rows=read(HERE/'INPUTS.jsonl')
        # The batch script opts new jobs in at submission time, so an older
        # running job cannot mix fixed-slice and shared-batch workers.
        balanced=os.environ.get('G2_BALANCED_QA')=='1'
        rows=([r for index,r in enumerate(all_rows) if (index%192)//4==args.task//1]
              if balanced else all_rows[shard::192])
        folder=HERE/'full'/family
    from systems.b337_g2_qwen3vl32b.online import execute
    missing=[r for r in rows if not (folder/stem(r)).exists()]
    if args.phase=='full':
        files={p.name for p in (HERE/'graphs'/family).glob('*.json')}
        missing=[r for r in missing if pool_ready(r,family,files)]
    if not missing:return
    shared=args.phase=='full' and balanced
    work=claimed_rows(missing,folder,family) if shared else (r for r in missing)
    with closing(work) as selected:
        warmed=False
        for row in selected:
            if not warmed:
                execute(row,runtime,phase='warm');warmed=True
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-240:break
            value=execute(row,runtime)
            assert value['retrievals']
            if args.phase=='probe' and not value['answer'].strip():assert value['model_format_failure']
            assert all(r['nodes']<=5 for r in value['retrievals'])
            atomic(folder/stem(row),dict(id=row['id'],dataset=row['dataset'],family=family,modes=dict(g2_reader=value),complete=True,
                no_online_reference_or_teacher=True,job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),
                worker_dispatch='balanced_locked_batch_v1' if shared else 'fixed_shard'))
            print(json.dumps(dict(phase=args.phase,family=family,id=row['id'],complete=True,wall_seconds=value['wall_seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['probe','graphs','full']);p.add_argument('--task',type=int,required=True);p.add_argument('--worker',type=int,required=True);p.add_argument('--endpoint',required=True)
    collect(p.parse_args())
