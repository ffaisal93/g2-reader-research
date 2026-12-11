"""Fresh source initialization and globally connected, checkpointed evolution.

Each pass reads one immutable corpus snapshot. This differs from the native
asynchronous within-pass update schedule and is recorded in the protocol.
"""
import asyncio, copy, json, time
import numpy as np
from systems.b340_global_content_graph.bootstrap import HERE
from systems.b340_global_content_graph.common import atomic,part,graph_dir
from systems.b340_global_content_graph.backend import image_b64
from config.config import PROMPTS,RESPONSE_FORMAT

EVOLVE_SCHEMA=dict(type='json_schema',json_schema=dict(name='response',strict=True,schema=dict(type='object',
    properties=dict(suggested_connections=dict(type='array',items=dict(type='integer')),
        should_update=dict(type='boolean'),new_summary=dict(type='string'),new_keywords=dict(type='array',items=dict(type='string'))),
    required=['suggested_connections','should_update','new_summary','new_keywords'],additionalProperties=False)))

def metadata(n):return n['context']+' keywords: '+', '.join(n['keywords'])

def evolution_request(index,nodes,semantic):
    node=nodes[index]
    neighbors=sorted(({int(j) for j in semantic}|set(node['links']))-{index})
    assert all(0<=j<len(nodes) for j in neighbors)
    lines=[];images=[]
    if node['visual']:images.append(node['content'])
    image_number=1
    for j in neighbors:
        other=nodes[j]
        if other['visual']:
            content='image '+str(image_number)+' attached below';image_number+=1;images.append(other['content'])
        else:content=other['content']
        lines.append(f"memory id: {j}, memory content: {content}, memory summary: {other['context']}, memory keywords: {other['keywords']}\n")
    template=PROMPTS['evolve']
    prompt=template.replace('{context}',str(node['context'])).replace('{content}','image 0 attached below' if node['visual'] else node['content']).replace('{keywords}',', '.join(node['keywords'])).replace('{neighbors}',''.join(lines)).replace('{neighbor_number}',str(len(neighbors)))
    content=[dict(type='text',text=prompt)]
    # Preserve the native image numbers: target is 0, neighbor images start at 1.
    for p,path in enumerate(images):
        number=p if node['visual'] else p+1
        content.extend([dict(type='text',text='Here is image '+str(number)+':'),dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+image_b64(path)))])
    return [dict(role='system',content='You must respond with a JSON object.'),dict(role='user',content=content)],neighbors

async def process_node(index,nodes,runtime,iteration,neighbors=None,save=True):
    target=part(iteration,index)
    if save and target.exists():return
    start=time.perf_counter();old=nodes[index];failure=None;fallback=False
    offset=len(runtime.trace)
    try:
        if iteration==0:
            if old['visual']:
                prompt=PROMPTS['image_mineru']+'\nContext:\n'+old['source_context']+'\nCaption:\n'+old['caption'];images=[image_b64(old['content'])]
            else:prompt=PROMPTS['text']+'\n'+old['content'];images=[]
            value=await asyncio.to_thread(runtime.call,prompt,images,8192,RESPONSE_FORMAT,stage='graph_initialize')
            assert isinstance(value['summary'],str) and isinstance(value['keywords'],list)
            current=dict(old,context=value['summary'],keywords=value['keywords'],tags=value.get('tags',[]),links=old['initial_links'])
            supplied=[]
        else:
            messages,supplied=evolution_request(index,nodes,neighbors[index])
            value=await asyncio.to_thread(runtime.call,messages=messages,cap=2048,schema=EVOLVE_SCHEMA,stage='graph_evolve')
            current=copy.deepcopy(old)
            current['links']=list(dict.fromkeys(int(j) for j in value['suggested_connections'] if isinstance(j,int) and j in supplied))[:5]
            if value['should_update']:
                current['context']=value['new_summary'];current['keywords']=value['new_keywords']
    except RuntimeError as error:
        if 'Structured graph response invalid or truncated' not in str(error):raise
        failure=str(error);fallback=True
        if iteration==0:current=dict(old,context='content analysis failed',keywords=['unknown'],tags=['error'],links=old['initial_links']);supplied=[]
        else:current=copy.deepcopy(old)
    assert isinstance(current['context'],str) and all(isinstance(s,str) for s in current['keywords'])
    # Separate vectors avoid re-embedding the corpus on the CPU merge node.
    vector=await asyncio.to_thread(runtime.embed,[metadata(current)])
    query=await asyncio.to_thread(runtime.embed,[metadata(current)],True)
    result=dict(index=index,iteration=iteration,node=current,embedding=vector[0].tolist(),query_embedding=query[0].tolist(),
        seconds=time.perf_counter()-start,format_failure=failure,fallback=fallback,semantic_neighbors=list(map(int,neighbors[index])) if iteration else [],
        neighbor_documents=sorted({nodes[j]['dataset']+'::'+nodes[j]['document'] for j in supplied}),
        source_only=True,question_or_reference_used=False)
    # Runtime traces are persisted per request by the backend; trace slicing here
    # would misattribute concurrent requests, so only node wall time is recorded.
    if save:atomic(target,result)
    return result

def merge(iteration):
    """CPU-only deterministic barrier, embeddings and exact corpus-wide neighbors."""
    from systems.b340_global_content_graph.common import read,sha
    start=time.perf_counter();sources=json.loads((HERE/'SOURCES.json').read_text());nodes=[];vectors=[];queries=[];seconds=0;failures=0
    for i in range(len(sources)):
        value=json.loads(part(iteration,i).read_text());n=value['node']
        assert value['iteration']==iteration and value['index']==i and value['source_only'] and not value['question_or_reference_used']
        for k in ['index','content','dataset','document','visual']:assert n[k]==sources[i][k]
        assert all(0<=j<len(sources) and j!=i for j in n['links'])
        nodes.append(n);vectors.append(value['embedding']);queries.append(value['query_embedding']);seconds+=value['seconds'];failures+=bool(value['format_failure'])
    vectors=np.asarray(vectors,dtype=np.float32);queries=np.asarray(queries,dtype=np.float32)
    assert vectors.shape==queries.shape==(len(nodes),768) and np.isfinite(vectors).all() and np.isfinite(queries).all()
    folder=graph_dir(iteration);folder.mkdir(parents=True,exist_ok=True)
    atomic(folder/'nodes.json',nodes)
    for name,array in [('embeddings',vectors),('queries',queries)]:
        with (folder/(name+'.npy.tmp')).open('wb') as stream:np.save(stream,array)
        (folder/(name+'.npy.tmp')).replace(folder/(name+'.npy'))
    # Exact dot product on normalized vectors, batched to avoid an N x N allocation.
    k=min(5,len(nodes)-1);nearest=np.empty((len(nodes),k),dtype=np.int32)
    if iteration<3:
        for left in range(0,len(nodes),128):
            right=min(left+128,len(nodes));scores=queries[left:right]@vectors.T
            scores[np.arange(right-left),np.arange(left,right)]=-np.inf
            candidates=np.argpartition(-scores,k-1,axis=1)[:,:k]
            for local,ids in enumerate(candidates):nearest[left+local]=sorted(ids,key=lambda j:(-float(scores[local,j]),int(j)))
        with (folder/'neighbors.npy.tmp').open('wb') as stream:np.save(stream,nearest)
        (folder/'neighbors.npy.tmp').replace(folder/'neighbors.npy')
    stats=dict(complete=True,iteration=iteration,documents=1277,nodes=len(nodes),format_failures=failures,node_processing_seconds=seconds,
        merge_seconds=time.perf_counter()-start,unix=time.time(),cross_document_links=sum(nodes[i]['document']!=nodes[j]['document'] for i,n in enumerate(nodes) for j in n['links']),
        nodes_sha256=sha(folder/'nodes.json'),embeddings_sha256=sha(folder/'embeddings.npy'),question_or_reference_used=False)
    atomic(folder/'COMPLETE.json',stats)
    if iteration==3:atomic(HERE/'GRAPH_READY.json',dict(**stats,graph_count=1,repetitions=1,source_pool_filter_required=True))
    print(json.dumps(stats),flush=True)
