"""Resumable distributed graph passes and one-run QA."""
import argparse,asyncio,fcntl,json,os,socket,time
from collections import deque
from systems.b340_global_content_graph.bootstrap import ROOT,HERE
from systems.b340_global_content_graph.common import *
FAMILIES=[FAMILY];METHODS=['g2_reader'];SOURCE=ROOT/'experiments/b330_scope_deployment'

def append(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:stream.write(json.dumps(value)+'\n')

def claim_node(iteration,index):
    """Hold this file lock until the node's atomic checkpoint is published."""
    folder=HERE/'node_locks'/str(iteration);folder.mkdir(parents=True,exist_ok=True)
    stream=(folder/(str(index)+'.lock')).open('a')
    try:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if part(iteration,index).exists():stream.close();return None
        return stream
    except BlockingIOError:
        stream.close();return None

async def node_work(indices,nodes,runtime,iteration,neighbors=None):
    from systems.b340_global_content_graph.graph import process_node
    runtime.embed(['technical initialization'])
    own_shard=indices[0]%(BATCHES*WORKERS) if indices else -1
    protection=HERE/'legacy_shards'/(str(iteration)+'.json')
    protected=set(json.loads(protection.read_text())['protected_shards']) if protection.exists() else set(range(BATCHES*WORKERS))
    completed={int(p.stem) for p in (HERE/'node_parts'/str(iteration)).glob('*.json') if p.stem.isdigit()}
    own=[i for i in indices if i not in completed]
    offset=(max(0,own_shard)*977)%max(1,len(nodes))
    candidates=list(range(offset,len(nodes)))+list(range(offset))
    extra=[i for i in candidates if i not in completed and i%(BATCHES*WORKERS)!=own_shard and i%(BATCHES*WORKERS) not in protected]
    pending=deque(own+extra)
    async def consume():
        while pending and not deadline():
            index=pending.popleft()
            if part(iteration,index).exists():continue
            lock=claim_node(iteration,index)
            if lock is None:continue
            try:
                if deadline():return
                await process_node(index,nodes,runtime,iteration,neighbors)
            finally:lock.close()
    await asyncio.gather(*(consume() for _ in range(8)))

def smoke(runtime):
    import numpy as np
    from systems.b340_global_content_graph.graph import process_node,metadata
    from systems.b340_global_content_graph.online import execute
    sources=json.loads((HERE/'SOURCES.json').read_text());rows=read(HERE/'INPUTS.jsonl')
    row=rows[0];chosen=[]
    # Include every allowed document, with a small mix of text and image nodes.
    for doc in row['allowed_documents']:
        for visual in [False,True]:
            sample=[n for n in sources if n['dataset']==row['dataset'] and n['document']==doc and n['visual']==visual]
            chosen.extend(sample[:1])
    assert chosen and len(chosen)<=36
    chosen=[dict(n,index=i,initial_links=[]) for i,n in enumerate(chosen)]
    async def run():
        nodes=chosen
        for iteration in range(4):
            runtime.salt='b340:technical_smoke:'+str(iteration)
            if iteration:
                vectors=runtime.embed([metadata(n) for n in nodes]);queries=runtime.embed([metadata(n) for n in nodes],True)
                scores=queries@vectors.T;np.fill_diagonal(scores,-np.inf)
                neighbors=np.argsort(-scores,axis=1,kind='stable')[:,:min(5,len(nodes)-1)]
            else:neighbors=None
            values=[]
            # Batched to avoid sharing an uninitialized encoder between threads.
            runtime.embed(['technical initialization'])
            for start in range(0,len(nodes),8):
                values.extend(await asyncio.gather(*(process_node(i,nodes,runtime,iteration,neighbors,False) for i in range(start,min(start+8,len(nodes))))))
            nodes=[v['node'] for v in values]
        return nodes
    nodes=asyncio.run(run());vectors=runtime.embed([metadata(n) for n in nodes])
    value=execute(row,runtime,phase='technical_smoke',snapshot=(nodes,vectors))
    assert value['retrievals'] and all(r['nodes']<=5 for r in value['retrievals'])
    assert isinstance(value['answer'],str)
    atomic(HERE/'SMOKE_PASS.json',dict(complete=True,model='Qwen3-VL-32B-Instruct',nodes=len(nodes),
        graph_passes=3,source_filter_checked=True,neighbor_filter_checked=True,answer=value,
        format_failure=value['model_format_failure'],no_quality_based_parameter_selection=True,unix=time.time()))

def main(args):
    import numpy as np
    from systems.b340_global_content_graph.backend import Runtime
    runtime=Runtime(args.endpoint,FAMILY);start=time.perf_counter()
    if args.phase=='smoke':
        if args.worker==0:smoke(runtime)
        return
    if args.phase=='nodes':
        iteration=args.iteration
        nodes=json.loads(((HERE/'SOURCES.json') if iteration==0 else graph_dir(iteration-1)/'nodes.json').read_text())
        neighbors=None if iteration==0 else np.load(graph_dir(iteration-1)/'neighbors.npy',mmap_mode='r')
        indices=list(range(args.task*4+args.worker,len(nodes),BATCHES*WORKERS))
        runtime.salt='b340:offline:'+str(iteration)+':'+str(args.task)+':'+str(args.worker)
        try:asyncio.run(node_work(indices,nodes,runtime,iteration,neighbors))
        finally:append(HERE/'attempts'/('nodes_'+str(iteration)+'_'+str(args.task)+'_'+str(args.worker)+'.jsonl'),dict(wall_seconds=time.perf_counter()-start,job=os.environ.get('SLURM_JOB_ID'),unix=time.time()))
        if all(part(iteration,i).exists() for i in indices):atomic(HERE/'done'/('nodes_'+str(iteration)+'_'+str(args.task)+'_'+str(args.worker)+'.json'),dict(complete=True))
        return
    assert args.phase=='full' and (HERE/'GRAPH_READY.json').exists()
    from systems.b340_global_content_graph.online import execute
    runtime.salt='b340:synthetic_warmup'
    runtime.call('Reply ready.',cap=8,stage='synthetic_warmup')
    runtime.embed(['technical initialization'],True)
    folder=HERE/'full'/FAMILY;rows=read(HERE/'INPUTS.jsonl')[args.task*4+args.worker::BATCHES*WORKERS]
    for row in rows:
        path=folder/stem(row)
        if path.exists():continue
        if deadline():break
        locks=HERE/'qa_locks';locks.mkdir(exist_ok=True)
        with (locks/(stem(row)+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists():continue
            value=execute(row,runtime)
            atomic(path,dict(id=row['id'],dataset=row['dataset'],family=FAMILY,complete=True,modes=dict(g2_reader=value),
                no_online_reference_or_teacher=True,job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname()))
    if all((folder/stem(r)).exists() for r in rows):atomic(HERE/'done'/('full_'+str(args.task)+'_'+str(args.worker)+'.json'),dict(complete=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['nodes','smoke','full']);parser.add_argument('--iteration',type=int,default=0)
    parser.add_argument('--task',type=int,required=True);parser.add_argument('--worker',type=int,required=True);parser.add_argument('--endpoint',required=True)
    main(parser.parse_args())
