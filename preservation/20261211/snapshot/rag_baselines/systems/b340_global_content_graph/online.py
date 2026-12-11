"""Reuse the adapted planner with a hard-induced per-question source subgraph."""
import json,time
import numpy as np
from systems.b340_global_content_graph.common import HERE,FAMILY,graph_dir,restricted_indices,restricted_links
from systems.b340_global_content_graph.backend import image_b64
from systems.b337_g2_qwen3vl32b.online import Planner as BasePlanner
from systems.b337_g2_qwen3vl32b.graph import Graph
from prebuild.memory_layer import MemoryNote

def induced_graph(nodes,vectors,row,runtime):
    indices=restricted_indices(nodes,row['dataset'],row['allowed_documents'])
    assert indices,'No source nodes in allowed pool'
    links=restricted_links(nodes,indices)
    graph=Graph(runtime);metadata=[];provenance={}
    for local,i in enumerate(indices):
        n=nodes[i];uid=n['dataset']+'::'+n['document']+'::'+str(n['local_index'])
        graph.memories[uid]=MemoryNote(content=n['content'],context=n['context'],keywords=n['keywords'],tags=n['tags'],
            text_content=n.get('source_context',''),visual=n['visual'],category='image' if n['visual'] else 'text',id=uid,links=links[local])
        provenance[uid]=dict(document=n['document'],dataset=n['dataset'],global_index=i)
        metadata.append(n['context']+' keywords: '+', '.join(n['keywords']))
    graph.retriever.add_documents(metadata,np.asarray(vectors[indices],dtype=np.float32))
    graph.source_provenance=provenance
    assert {p['document'] for p in provenance.values()}==set(row['allowed_documents'])
    assert all(all(0<=j<len(indices) for j in note.links) for note in graph.memories.values())
    return graph

class Planner(BasePlanner):
    def retriever(self,*args,**kwargs):
        answer=super().retriever(*args,**kwargs)
        entry=self.retrievals[-1]
        entry['sources']=[self.graph.source_provenance[n] for n in entry['node_ids']]
        assert all(s['document'] in self.allowed and s['dataset']==self.dataset for s in entry['sources'])
        return answer

def execute(row,runtime,phase='measured',snapshot=None):
    tick=time.perf_counter();runtime.trace=[];runtime.salt='b340:online:'+phase+':'+row['id']
    graph_load_start=time.perf_counter();loaded_global_index=False
    if snapshot is None:
        if not hasattr(runtime,'global_snapshot'):
            loaded_global_index=True
            folder=graph_dir(3)
            assert (HERE/'GRAPH_READY.json').exists()
            runtime.global_snapshot=(json.loads((folder/'nodes.json').read_text()),np.load(folder/'embeddings.npy',mmap_mode='r'))
        snapshot=runtime.global_snapshot
    graph_load_seconds=time.perf_counter()-graph_load_start
    filter_start=time.perf_counter()
    graph=induced_graph(*snapshot,row,runtime)
    pool_filter_seconds=time.perf_counter()-filter_start
    planner=Planner(runtime,graph,HERE/'online_traces'/FAMILY/row['id']/phase)
    planner.allowed=set(row['allowed_documents']);planner.dataset=row['dataset']
    error=None;planning_start=time.perf_counter()
    try:answer=planner.run(row)
    except RuntimeError as exc:
        if 'DAG' not in str(exc):raise
        answer='';error=str(exc)
    planning_seconds=time.perf_counter()-planning_start
    return dict(answer=answer,wall_seconds=time.perf_counter()-tick,trace=runtime.trace,retrievals=planner.retrievals,
        timing=dict(global_index_load_seconds=graph_load_seconds,pool_filter_seconds=pool_filter_seconds,
            planning_and_answering_seconds=planning_seconds,loaded_global_index_this_question=loaded_global_index,
            generation_request_seconds=sum(t['wall_seconds'] for t in runtime.trace),
            retrieval_seconds=sum(t['wall_seconds'] for t in planner.retrievals)),
        model_format_failure=error,allowed_documents=row['allowed_documents'],no_online_reference_or_teacher=True,
        graph_count=1,global_documents=1277,source_pool_filter=True,neighbor_filter=True,
        global_offline_attributes=True,generator_receives_only_permitted_raw_sources=True,
        max_candidates_per_query=5,maximum_planning_rounds=3,
        includes_graph_load_and_query_embedding=True,global_index_reused_within_worker=True,
        excludes_offline_graph_construction=True,dag_attempts=planner.dag_attempts)
