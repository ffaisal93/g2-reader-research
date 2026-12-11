"""Pinned G2 memory initialization/evolution with local readers and BGE."""
import asyncio,hashlib,json,time,os,uuid,copy,contextvars
from pathlib import Path
import numpy as np
from systems.b337_g2_qwen3vl32b.bootstrap import HERE
from systems.b337_g2_qwen3vl32b.backend import image_b64
from prebuild.memory_layer import AgenticMemorySystem,SimpleEmbeddingRetriever,MemoryNote
from config.config import PROMPTS,RESPONSE_FORMAT
from utils.mineru_utils import extract_chunk_from_mineru,extract_image_from_mineru


def stem(row):return hashlib.sha256((row['dataset']+'::'+row['document']).encode()).hexdigest()
def path_for(row,family):return HERE/'graphs'/family/(stem(row)+'.json')


class LocalRetriever(SimpleEmbeddingRetriever):
    def __init__(self,runtime):
        super().__init__('BAAI/bge-base-en-v1.5');self.runtime=runtime
    def search_original(self,query,k=5):
        q=self.runtime.embed([query],query=True)[0]
        return np.argsort(-(self.embeddings @ q),kind='stable')[:k]
    async def search(self,query,k=5):return self.search_original(query,k)


class Graph(AgenticMemorySystem):
    def __init__(self,runtime):
        super().__init__('BAAI/bge-base-en-v1.5','scope-generator')
        self.runtime=runtime;self.retriever=LocalRetriever(runtime);self.failures=[];self.model_format_failures=[]
        self._evolve_semaphore=asyncio.Semaphore(8 if os.environ.get('G2_GRAPH_SERVER_POOL')=='1' else 4)
        self.evolution_cache_dir=None;self.evolution_cache_hits=0;self._evolution_locks={}
        self.evolution_input_version=None;self._evolution_images={}
        self._current_node=contextvars.ContextVar('g2_evolution_node',default=None)
    def reset_retriever(self):self.retriever=LocalRetriever(self.runtime)
    async def process_memory_single(self,note):
        token=self._current_node.set(note.id)
        try:return await super().process_memory_single(note)
        finally:self._current_node.reset(token)

    def _snapshot_messages(self,messages):
        value=copy.deepcopy(messages)
        for message in value:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')!='image_url':continue
                url=part['image_url']['url'];key=hashlib.sha256(url.encode()).hexdigest()
                self._evolution_images[key]=url
                part['image_url']['url']='g2_image_sha256:'+key
        return value

    def _restore_messages(self,messages):
        value=copy.deepcopy(messages)
        for message in value:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')!='image_url':continue
                key=part['image_url']['url'].removeprefix('g2_image_sha256:')
                part['image_url']['url']=self._evolution_images[key]
        return value

    async def _call_llm_evolve(self,messages,response_format,temperature=0,max_tokens=2048):
        if self.evolution_cache_dir is None:
            return await self._evolve_uncached(messages,response_format,max_tokens)
        # A native pass prepares asynchronous requests in an arbitrary set
        # order. Preserve each original request, not just its response hash.
        node=self._current_node.get()
        checkpoint=node is not None and self.evolution_input_version is not None
        identity=dict(node=node,input_version=self.evolution_input_version) if checkpoint else dict(messages=messages)
        key=hashlib.sha256(json.dumps(dict(**identity,response_format=response_format,
            max_tokens=max_tokens,temperature_argument=temperature,
            transport='b333-bf16-greedy-json-retry07-v2'),ensure_ascii=False).encode()).hexdigest()
        cached=self.evolution_cache_dir/(key+'.json')
        def save(value):
            temporary=cached.with_name(cached.name+'.'+uuid.uuid4().hex+'.tmp')
            temporary.write_text(json.dumps(value));temporary.replace(cached)
        try:
            async with self._evolution_locks.setdefault(key,asyncio.Lock()):
                if checkpoint:
                    if cached.exists():entry=json.loads(cached.read_text())
                    else:
                        entry=dict(request=self._snapshot_messages(messages));save(entry)
                    messages=self._restore_messages(entry['request'])
                    if 'response' in entry:
                        self.evolution_cache_hits+=1;return entry['response']
                    if 'model_failure' in entry:
                        self.model_format_failures.append(entry['model_failure'])
                        raise RuntimeError(entry['model_failure'])
                elif cached.exists():
                    self.evolution_cache_hits+=1;return json.loads(cached.read_text())
                try:value=await self._evolve_uncached(messages,response_format,max_tokens)
                except RuntimeError as error:
                    if checkpoint and 'Structured graph response invalid or truncated' in str(error):
                        entry['model_failure']=str(error);save(entry)
                    raise
                if checkpoint:entry['response']=value;save(entry)
                else:save(value)
                return value
        except Exception as error:
            if 'Structured graph response invalid or truncated' not in str(error) and str(error) not in self.failures:
                self.failures.append(str(error))
            raise

    async def _evolve_uncached(self,messages,response_format,max_tokens):
        async with self._evolve_semaphore:
            try:return await asyncio.to_thread(self.runtime.call,messages=messages,schema=response_format,cap=max_tokens,stage='graph_evolve')
            except Exception as error:
                if 'Structured graph response invalid or truncated' in str(error):self.model_format_failures.append(str(error))
                else:self.failures.append(str(error))
                raise


def parsed_directory(row):
    manifest=json.loads((HERE/'parsed_manifests'/row['dataset']/(row['document']+'.json')).read_text())
    files=[HERE/'parsed'/f['path'] for f in manifest['files'] if f['path'].endswith('_content_list.json')]
    assert len(files)==1,row
    return files[0].parent


def node_sources(row):
    from systems.b337_g2_qwen3vl32b.repair_images import repair_document
    (HERE/'image_recovery_tmp').mkdir(parents=True,exist_ok=True)
    repair_document(row)
    directory=parsed_directory(row)
    texts=extract_chunk_from_mineru(str(directory))
    images,contexts,captions=extract_image_from_mineru(str(directory))
    # Locate the image files in precisely the upstream parser's iteration order.
    content=json.loads(next(directory.glob('*_content_list.json')).read_text())
    paths=[str((directory/item['img_path']).resolve()) for item in content if item.get('type') in ['image','table'] and item.get('img_path')]
    assert len(paths)==len(images)==len(contexts)==len(captions),(row,len(paths),len(images))
    return [dict(content=t,visual=False) for t in texts]+[dict(content=p,visual=True,context=c,caption=cap) for p,c,cap in zip(paths,contexts,captions)]


async def build(row,runtime):
    destination=path_for(row,runtime.family)
    if destination.exists():return
    tick=time.perf_counter();runtime.trace=[];runtime.salt='g2:build:'+runtime.family+':'+stem(row)
    nodes=node_sources(row);assert nodes,'No document nodes'
    graph=Graph(runtime);semaphore=asyncio.Semaphore(8 if os.environ.get('G2_GRAPH_SERVER_POOL')=='1' else 4)
    stage_dir=HERE/'graph_stages'/runtime.family/stem(row);stage_dir.mkdir(parents=True,exist_ok=True)
    async def initialize(index,node):
        source_key=hashlib.sha256(json.dumps(node,sort_keys=True).encode()).hexdigest()
        key=hashlib.sha256((str(index)+'::'+source_key).encode()).hexdigest()
        cached=stage_dir/('initialize_'+key+'.json')
        legacy=stage_dir/('initialize_'+source_key+'.json')
        if cached.exists():return json.loads(cached.read_text())
        if legacy.exists():return json.loads(legacy.read_text())
        async with semaphore:
            if node['visual']:
                body=PROMPTS['image_mineru']+'\nContext:\n'+node['context']+'\nCaption:\n'+node['caption']
                images=[image_b64(node['content'])]
            else:body=PROMPTS['text']+'\n'+node['content'];images=[]
            try:
                value=await asyncio.to_thread(runtime.call,body,images,8192,RESPONSE_FORMAT,stage='graph_initialize')
            except RuntimeError as error:
                if 'Structured graph response invalid or truncated' not in str(error):raise
                # Match upstream construct_memory's documented per-node failure
                # placeholder; retain the actual source content for online reading.
                value=dict(summary='content analysis failed',keywords=['unknown'],tags=['error'],model_format_failure=True)
            assert isinstance(value['summary'],str) and isinstance(value['keywords'],list)
            tmp=cached.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(cached)
            return value
    analyses=await asyncio.gather(*[initialize(i,node) for i,node in enumerate(nodes)])
    metadata=[a['summary']+' keywords: '+', '.join(a['keywords']) for a in analyses]
    embeddings=runtime.embed(metadata)
    for i,(node,a) in enumerate(zip(nodes,analyses)):
        graph.add_note(content=image_b64(node['content']) if node['visual'] else node['content'],
            context=a['summary'],keywords=a['keywords'],tags=a['tags'],text_content=node.get('context',''),
            visual=node['visual'],category='image' if node['visual'] else 'text',
            id='node_'+str(i),pre_embeddings=embeddings[i:i+1])
    text_count=sum(not n['visual'] for n in nodes)
    for i,note in enumerate(list(graph.memories.values())[:text_count]):
        note.links=[j for j in range(max(0,i-2),min(text_count,i+3)) if j!=i]
    for iteration in range(3):
        completed=stage_dir/('iteration_'+str(iteration+1)+'.json')
        if completed.exists():
            cached=json.loads(completed.read_text())
            graph.model_format_failures=list(cached.get('model_format_failures',[]))
            for note,value in zip(graph.memories.values(),cached['notes']):
                note.context=value['context'];note.keywords=value['keywords'];note.links=value['links']
            graph.reset_retriever();graph.retriever.add_documents([n.context for n in graph.memories.values()],np.asarray(cached['embeddings'],dtype=np.float32))
            continue
        graph.evolution_cache_dir=stage_dir/'evolution_calls'/str(iteration+1)
        graph.evolution_cache_dir.mkdir(parents=True,exist_ok=True)
        snapshot=[dict(id=n.id,content=n.content,context=n.context,keywords=n.keywords,links=n.links) for n in graph.memories.values()]
        graph.evolution_input_version=hashlib.sha256(json.dumps(snapshot,ensure_ascii=False).encode()).hexdigest()
        graph._evolution_images={}
        for note in graph.memories.values():
            if note.visual:
                url='data:image/jpeg;base64,'+note.content
                graph._evolution_images[hashlib.sha256(url.encode()).hexdigest()]=url
        await graph.process_memory_all()
        assert not graph.failures,graph.failures
        notes=list(graph.memories.values())
        for i,note in enumerate(notes):note.links=[j for j in note.links if 0<=j<len(notes) and j!=i]
        meta=[n.context+' keywords: '+', '.join(n.keywords) for n in notes]
        graph.reset_retriever();graph.retriever.add_documents(meta,runtime.embed(meta))
        checkpoint=dict(model_format_failures=graph.model_format_failures,notes=[dict(context=n.context,keywords=n.keywords,links=n.links) for n in graph.memories.values()],embeddings=graph.retriever.embeddings.tolist())
        tmp=completed.with_suffix('.tmp');tmp.write_text(json.dumps(checkpoint));tmp.replace(completed)
    saved=[]
    for i,note in enumerate(graph.memories.values()):
        saved.append(dict(content=nodes[i]['content'],context=note.context,keywords=note.keywords,tags=note.tags,
            text_content=note.text_content,visual=note.visual,category=note.category,id=note.id,links=note.links,
            document=row['document'],dataset=row['dataset']))
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(dataset=row['dataset'],document=row['document'],family=runtime.family,
        nodes=saved,embeddings=graph.retriever.embeddings.tolist(),evolution_iterations=3,model_format_failure_count=len(graph.model_format_failures)+sum(bool(a.get('model_format_failure')) for a in analyses),
        wall_seconds=time.perf_counter()-tick,trace=runtime.trace,offline_stage_cache_may_be_reused=True,offline_timing_is_final_attempt_only=True,source_only=True,query_or_reference_used=False,
        offline_server_pool=os.environ.get('G2_GRAPH_SERVER_POOL')=='1',graph_generation_concurrency=8 if os.environ.get('G2_GRAPH_SERVER_POOL')=='1' else 4,
        reused_evolution_responses=graph.evolution_cache_hits,offline_evolution_call_cache=True,
        evolution_request_checkpoint_version=2,
        initialization='Pinned upstream MinerU extraction/prompts; normalized BGE CLS; frozen local reader.',
        evolution='Pinned upstream VLM neighbor-based attribute and topology updates, 3 iterations; greedy local transport.'),ensure_ascii=False))
    tmp.replace(destination)
    print(json.dumps(dict(graph_complete=True,family=runtime.family,document=row['document'],nodes=len(nodes),wall_seconds=time.perf_counter()-tick)),flush=True)


def load_pool(row,runtime):
    graph=Graph(runtime);offset=0
    allowed=set(row['allowed_documents']);loaded=set();vectors=[];metadata=[]
    for document in row['allowed_documents']:
        source=dict(dataset=row['dataset'],document=document)
        data=json.loads(path_for(source,runtime.family).read_text())
        assert data['document'] in allowed and data['family']==runtime.family
        loaded.add(data['document'])
        for i,(node,vector) in enumerate(zip(data['nodes'],data['embeddings'])):
            uid=data['document']+'::'+str(i)
            # Only selected image nodes are decoded online. Graph search uses
            # summary embeddings and links, not raw image bytes.
            graph.memories[uid]=MemoryNote(content=node['content'],context=node['context'],keywords=node['keywords'],
                tags=node['tags'],text_content=node['text_content'],visual=node['visual'],category=node['category'],id=uid,
                links=[offset+j for j in node['links']])
            metadata.append(node['context']+' keywords: '+', '.join(node['keywords']))
            vectors.append(vector)
        offset+=len(data['nodes'])
    assert loaded==allowed
    graph.retriever.add_documents(metadata,np.asarray(vectors,dtype=np.float32))
    return graph
