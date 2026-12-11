"""Deterministic source-boundary, full-coverage and grading audit."""
import json,math,time,subprocess
import numpy as np
from systems.b358_global_qwen35_4b.common import *

def ingestion_timing():
    state=json.loads((HERE/'STATE.json').read_text())
    attempts=[v for p in (HERE/'attempts').glob('*.jsonl') for v in read(p)]
    merges=[json.loads((graph_dir(i)/'COMPLETE.json').read_text()) for i in range(4)]
    calls=[json.loads(p.read_text()) for p in (HERE/'generation_calls').glob('*/*.json')]
    calls=[c for c in calls if c.get('salt','').startswith('b340:offline:')]
    ready=json.loads((HERE/'GRAPH_READY.json').read_text())
    requested=[s for s in state.get('submissions',[]) if s['stage'].startswith(('nodes_','merge_'))]
    expected={s['job']+'_'+str(i) for s in requested for i in ([0] if s.get('grouped') else s['indices'])}
    requested_gpus={s['job']+'_'+str(i): (8*s.get('nodes',1) if s['stage'].startswith('nodes_') else 0) for s in requested for i in ([0] if s.get('grouped') else s['indices'])}
    accounting=[];accounting_error=None
    try:
        raw=subprocess.check_output(['sacct','--allocations','-n','-P','-j',','.join(sorted({s['job'] for s in requested})),
            '-o','JobID,State,ElapsedRaw,AllocTRES,Start,End'],text=True,timeout=60)
        (HERE/'INGESTION_SLURM_ACCOUNTING.txt').write_text(raw)
        for line in raw.splitlines():
            columns=line.split('|')
            if len(columns)<6 or columns[0] not in expected:continue
            job,status,elapsed,tres,start,end=columns[:6]
            resources=dict(item.split('=',1) for item in tres.split(',') if '=' in item)
            gpu=int(resources.get('gres/gpu',requested_gpus.get(job,0)))
            accounting.append(dict(job=job,state=status,elapsed_seconds=int(elapsed),gpus=gpu,start=start,end=end,gpu_count_source='Slurm AllocTRES' if 'gres/gpu' in resources else 'fixed job request (GPU TRES absent from site accounting)'))
    except Exception as error:accounting_error=str(error)
    accounting_final=(len(accounting)==len(expected) and all(a['state'].split()[0] in ['COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL'] for a in accounting))
    value=dict(complete=True,started_unix=state['ingestion_started_unix'],finished_unix=ready['unix'],
        elapsed_seconds_including_queue=ready['unix']-state['ingestion_started_unix'],
        elapsed_hours_including_queue=(ready['unix']-state['ingestion_started_unix'])/3600,
        aggregate_worker_hours=(sum(a['wall_seconds'] for a in attempts)+sum(m['merge_seconds'] for m in merges))/3600,
        worker_hours_are_recorded_attempt_lower_bound=True,worker_journals_may_miss_hard_killed_attempts=True,
        merge_seconds=sum(m['merge_seconds'] for m in merges),generation_request_seconds=sum(c['wall_seconds'] for c in calls),
        generation_calls=len(calls),prompt_tokens=sum(c.get('prompt_tokens',0) for c in calls),completion_tokens=sum(c.get('completion_tokens',0) for c in calls),
        allocation_accounting=accounting,allocation_accounting_final=accounting_final,allocation_accounting_error=accounting_error,
        allocated_gpu_hours=sum(a['elapsed_seconds']*a['gpus'] for a in accounting)/3600,
        allocated_gpu_hours_include_startup_idle_and_interrupted_jobs=True,
        elapsed_includes_queue_server_startup_and_stage_barriers=True,
        worker_hours_exclude_server_startup=True,excludes_shared_pdf_parsing=True,excludes_smoke_qa_and_grading=True,
        not_gpu_busy_time=True,unix=time.time())
    atomic(HERE/'INGESTION_TIMING.json',value);return value

def main():
    manifest=json.loads((HERE/'MANIFEST.json').read_text());assert sha(HERE/'INPUTS.jsonl')==manifest['input_sha256']
    assert sha(HERE/'SOURCES.json')==manifest['sources_sha256']
    ready=json.loads((HERE/'GRAPH_READY.json').read_text());assert ready['complete'] and ready['graph_count']==1
    nodes=json.loads((graph_dir(3)/'nodes.json').read_text());vectors=np.load(graph_dir(3)/'embeddings.npy',mmap_mode='r')
    assert len(nodes)==manifest['nodes'] and vectors.shape==(len(nodes),768) and np.isfinite(vectors).all()
    assert len({(n['dataset'],n['document']) for n in nodes})==1277
    assert sha(graph_dir(3)/'nodes.json')==ready['nodes_sha256'] and sha(graph_dir(3)/'embeddings.npy')==ready['embeddings_sha256']
    rows=read(HERE/'INPUTS.jsonl');assert len(rows)==2271
    mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text())
    for row in rows:
        record=json.loads((HERE/'full'/FAMILY/stem(row)).read_text());value=record['modes']['g2_reader']
        assert record['complete'] and value['allowed_documents']==row['allowed_documents']
        assert value['source_pool_filter'] and value['neighbor_filter'] and value['no_online_reference_or_teacher']
        assert math.isfinite(value['wall_seconds']) and value['wall_seconds']>=0
        for retrieval in value['retrievals']:
            assert retrieval['nodes']<=5 and len(retrieval['sources'])==retrieval['nodes']
            for s in retrieval['sources']:
                assert s['dataset']==row['dataset'] and s['document'] in row['allowed_documents']
                n=nodes[s['global_index']];assert n['document']==s['document'] and n['dataset']==s['dataset']
        label=json.loads((HERE/'teacher/primary'/(mapping[FAMILY+'::g2_reader::'+row['id']]+'.json')).read_text())
        assert label.get('finish_reason','stop')=='stop'
        assert all(type(label['judge'].get(k)) is bool for k in ['correct','factually_correct','complete'])
    ingestion_timing()
    from systems.b358_global_qwen35_4b.report import main as report
    report(dict(phase='complete'))
    atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,questions=2271,repetitions=1,documents=1277,graphs=1,
        source_pool_and_neighbor_filter_verified=True,global_attributes_disclosed=True,no_online_reference_or_teacher=True,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'systems/b358_global_qwen35_4b').glob('*.py')},unix=time.time()))
if __name__=='__main__':main()
