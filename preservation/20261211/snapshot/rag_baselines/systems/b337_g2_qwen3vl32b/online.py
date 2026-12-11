"""Pinned G2 planning/execution, top5 graph candidates and three total rounds."""
import json,time
from types import SimpleNamespace
from systems.b337_g2_qwen3vl32b.bootstrap import HERE
from systems.b337_g2_qwen3vl32b.graph import load_pool
from systems.b337_g2_qwen3vl32b.backend import image_b64
from agent_search.pred_kw import DAGPred
from agent_search.logging import setup_logging
import tiktoken


class Planner(DAGPred):
    def __init__(self,runtime,graph,folder):
        args=SimpleNamespace(save_dir=str(folder),top_k=5,num_runs=1,model='scope-generator',use_dag=True)
        super().__init__(args)
        self.runtime=runtime;self.graph=graph;self.retrievals=[];self.image_cache={};self.dag_attempts=[];self.dag_calls=0
        self.logger=setup_logging(str(folder))

    def query_llm(self,prompt,model,tokenizer,client=None,temperature=0,max_new_tokens=128,stop=None,images=None,track_usage=True):
        is_dag=max_new_tokens==1000 and '<dag>' in prompt
        tokens=tokenizer.encode(prompt)
        if len(tokens)>4096:prompt=tokenizer.decode(tokens[:2048]+tokens[-2048:])
        if is_dag:
            # Transport the native planner's JSON through constrained decoding;
            # its XML wrapper is supplied locally for the unchanged parser.
            schema=dict(type='object',properties=dict(
                nodes=dict(type='array',minItems=1,maxItems=8 if 'adjustment round' in prompt.lower() else 6,
                    items=dict(type='object',properties=dict(id=dict(type='string'),task=dict(type='string'),
                        type=dict(type='string',enum=['question','subquestion']),children=dict(type='array',items=dict(type='string'))),
                        required=['id','task','type','children'],additionalProperties=False)),
                edges=dict(type='array',items=dict(type='object',properties={'from':dict(type='string'),'to':dict(type='string')},
                    required=['from','to'],additionalProperties=False))),required=['nodes','edges'],additionalProperties=False)
            prompt+='\nTransport format: Return the DAG JSON object directly. The application supplies the <dag> tags.'
            self.dag_calls+=1
            value=self.runtime.call(prompt,images,max_new_tokens,schema=dict(type='json_schema',json_schema=dict(name='g2_dag',strict=True,schema=schema)),stage='g2_dag',temperature=temperature,seed=self.dag_calls-1)
            self.dag_attempts.append(value)
            return '<dag>'+json.dumps(value,ensure_ascii=False)+'</dag>'
        return self.runtime.call(prompt,images,max_new_tokens,stage='g2_planner_reader')

    def _validate_dag(self,dag,max_depth,max_nodes):
        # Upstream resets a child's accumulated indegree when visiting its
        # node definition. Validate topology independently of JSON node order.
        nodes=dag.get('nodes',[])
        if not nodes or len(nodes)>max_nodes:return False
        by_id={n['id']:n for n in nodes}
        if len(by_id)!=len(nodes):return False
        visiting=set();depths={}
        def depth(nid):
            if nid not in by_id or nid in visiting:raise ValueError('Invalid DAG edge or cycle')
            if nid in depths:return depths[nid]
            visiting.add(nid)
            value=1+max((depth(child) for child in by_id[nid].get('children',[])),default=0)
            visiting.remove(nid);depths[nid]=value
            return value
        # Match upstream's node-count/cycle checks; depth is prompt-controlled.
        try:
            for nid in by_id:depth(nid)
            return True
        except ValueError:return False

    def retriever(self,query,link,top_k=5,cache_flag=False,save_retrieval=False,item=None):
        # Enforce the declared graph-candidate budget even in upstream fallback calls.
        tick=time.perf_counter()
        _,notes=self.graph.find_related_notes_original(query,k=5)
        assert len(notes)<=5
        texts=[];images=[]
        for note in notes:
            if note.visual:
                if note.content not in self.image_cache:self.image_cache[note.content]=image_b64(note.content)
                images.append(self.image_cache[note.content])
            else:texts.append(note.content)
        self.retrievals.append(dict(query=query,node_ids=[n.id for n in notes],nodes=len(notes),images=len(images),wall_seconds=time.perf_counter()-tick))
        return '\n\n'.join(f'Related Memory [{i}]\n{t}' for i,t in enumerate(texts)),images

    def run(self,row):
        # Native planner/reasoner/checker prompts and DAG execution are retained.
        tokenizer=tiktoken.get_encoding('o200k_base')
        item=dict(_id=row['id'],question=row['question'])
        context,images=self.retriever(row['question'],row['id'])
        dag=self.dag_decomposer(context,row['question'],'scope-generator',tokenizer,None,images=images)
        self.node_results={}
        response=self._execute_dag(dag,row['question'],'scope-generator',tokenizer,None,context,row['id'],0,item,images,max_adjust_rounds=2)
        return self.extract_output(response) or response


def execute(row,runtime,phase='measured'):
    tick=time.perf_counter();runtime.trace=[];runtime.salt='g2:online:'+phase+':'+runtime.family+':'+row['id']
    graph=load_pool(row,runtime)
    planner=Planner(runtime,graph,HERE/'online_traces'/runtime.family/row['id']/phase)
    model_failure=None
    try:answer=planner.run(row)
    except RuntimeError as error:
        if 'DAG' not in str(error):raise
        answer='';model_failure=str(error)
    return dict(answer=answer,model_format_failure=model_failure,wall_seconds=time.perf_counter()-tick,trace=runtime.trace,retrievals=planner.retrievals,
        cumulative_candidates=sum(x['nodes'] for x in planner.retrievals),max_candidates_per_query=5,
        maximum_planning_rounds=3,allowed_documents=row['allowed_documents'],no_online_reference_or_teacher=True,
        includes_graph_load_and_query_embedding=True,excludes_offline_graph_construction=True,
        planner_transport='constrained_native_dag_json_v2_native_planner_temperature',dag_attempts=planner.dag_attempts)
