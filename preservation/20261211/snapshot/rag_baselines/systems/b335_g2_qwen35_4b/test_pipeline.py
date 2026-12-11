"""CPU tests of graph checkpoint recovery and native planner source access."""
import asyncio,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from systems.b335_g2_qwen35_4b import graph as core


class FakeRuntime:
    family='test'
    def __init__(self):self.trace=[];self.calls=0
    def embed(self,texts,query=False):
        values=np.ones((len(texts),768),dtype=np.float32)
        return values/np.linalg.norm(values,axis=1,keepdims=True)
    def call(self,*args,**kwargs):
        self.calls+=1;self.trace.append(dict(stage=kwargs.get('stage','mock')))
        if kwargs.get('stage')=='graph_evolve':
            return dict(suggested_connections=[0,1],should_update=True,new_summary='Updated source summary',new_keywords=['source'])
        return dict(summary='Source summary',keywords=['source'],tags=['text'])


class GraphTests(unittest.TestCase):
    def test_native_request_checkpoint_restores_text_and_image_order(self):
        import copy,hashlib
        class CapturingRuntime(FakeRuntime):
            def __init__(self):super().__init__();self.inputs=[]
            def call(self,*args,**kwargs):
                self.inputs.append(copy.deepcopy(kwargs['messages']))
                return super().call(*args,**kwargs)
        first_messages=[dict(role='user',content=[dict(type='text',text='Original neighbor attributes'),
            dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,AAA')),
            dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,BBB'))])]
        reordered=copy.deepcopy(first_messages);reordered[0]['content'][0]['text']='Later neighbor attributes'
        reordered[0]['content'][1:]=reversed(reordered[0]['content'][1:])
        with tempfile.TemporaryDirectory() as folder:
            async def run():
                def create(runtime,version):
                    graph=core.Graph(runtime);graph.evolution_cache_dir=Path(folder)
                    graph.evolution_input_version=version;graph._current_node.set('node_0')
                    for item in first_messages[0]['content'][1:]:
                        url=item['image_url']['url'];graph._evolution_images[hashlib.sha256(url.encode()).hexdigest()]=url
                    return graph
                first=CapturingRuntime();original=create(first,'same-source-state')
                value=await original._call_llm_evolve(first_messages,{})
                path=next(Path(folder).glob('*.json'));entry=json.loads(path.read_text())
                self.assertNotIn('AAA',json.dumps(entry['request']),'Snapshots should reference existing images without duplicating them')
                entry.pop('response');path.write_text(json.dumps(entry))
                second=CapturingRuntime();resumed=create(second,'same-source-state')
                self.assertEqual(await resumed._call_llm_evolve(reordered,{}),value)
                self.assertEqual(second.inputs,[first_messages],'Resume must finish the original pending request')
                third=CapturingRuntime();cached=create(third,'same-source-state')
                self.assertEqual(await cached._call_llm_evolve(reordered,{}),value)
                self.assertEqual(third.calls,0,'A completed native update must survive a restart')
                changed=CapturingRuntime();fresh=create(changed,'changed-source-state')
                await fresh._call_llm_evolve(reordered,{})
                self.assertEqual(changed.inputs,[reordered],'Changed source state must be processed afresh')
            asyncio.run(run())

    def test_completed_evolution_calls_survive_mid_pass_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            async def run():
                first=FakeRuntime();graph=core.Graph(first);graph.evolution_cache_dir=Path(folder)
                messages=[dict(role='user',content='Unmodified source evidence')]
                expected=await graph._call_llm_evolve(messages,{},max_tokens=2048)
                self.assertEqual(first.calls,1)
                second=FakeRuntime();resumed=core.Graph(second);resumed.evolution_cache_dir=Path(folder)
                self.assertEqual(await resumed._call_llm_evolve(messages,{},max_tokens=2048),expected)
                self.assertEqual(second.calls,0)
                self.assertEqual(resumed.evolution_cache_hits,1)
                await resumed._call_llm_evolve([dict(role='user',content='Different source evidence')],{},max_tokens=2048)
                self.assertEqual(second.calls,1,'Changed evidence must be freshly processed')
                await resumed._call_llm_evolve(messages,{},max_tokens=1024)
                self.assertEqual(second.calls,2,'Changed generation cap must not reuse a response')
            asyncio.run(run())

    def test_full_evolution_and_retry_reuse(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(core,'HERE',Path(folder)),patch.object(core,'node_sources',return_value=[dict(content='first source paragraph',visual=False),dict(content='second source paragraph',visual=False)]):
            row=dict(dataset='test',document='source');runtime=FakeRuntime()
            asyncio.run(core.build(row,runtime))
            output=core.path_for(row,'test');value=json.loads(output.read_text())
            self.assertEqual(value['evolution_iterations'],3)
            self.assertEqual(runtime.calls,8)
            self.assertTrue(value['source_only']);self.assertFalse(value['query_or_reference_used'])
            self.assertEqual(len(value['nodes']),2)
            output.unlink();runtime.calls=0
            asyncio.run(core.build(row,runtime))
            self.assertEqual(runtime.calls,0,'Completed offline stages must not be regenerated on retry')

    def test_upstream_format_failure_fallback_retains_source(self):
        class FailingRuntime(FakeRuntime):
            def call(self,*args,**kwargs):
                raise RuntimeError('Structured graph response invalid or truncated after three recorded attempts')
        with tempfile.TemporaryDirectory() as folder,patch.object(core,'HERE',Path(folder)),patch.object(core,'node_sources',return_value=[dict(content='Actual unmodified source paragraph.',visual=False)]):
            row=dict(dataset='test',document='source');runtime=FailingRuntime()
            asyncio.run(core.build(row,runtime))
            value=json.loads(core.path_for(row,'test').read_text())
            self.assertEqual(value['nodes'][0]['content'],'Actual unmodified source paragraph.')
            self.assertEqual(value['nodes'][0]['context'],'content analysis failed')
            self.assertEqual(value['model_format_failure_count'],4)
            self.assertEqual(value['evolution_iterations'],3)

    def test_pool_loader_uses_only_allowed_documents(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(core,'HERE',Path(folder)),patch.object(core,'node_sources',return_value=[dict(content='source paragraph',visual=False)]):
            runtime=FakeRuntime()
            for document in ['allowed','outside']:
                asyncio.run(core.build(dict(dataset='test',document=document),runtime))
            value=core.load_pool(dict(dataset='test',allowed_documents=['allowed']),runtime)
            self.assertEqual(set(value.memories),{'allowed::0'})


class PlannerTests(unittest.TestCase):
    def test_dag_validation_accepts_either_node_order_and_rejects_cycles(self):
        from systems.b335_g2_qwen35_4b.online import Planner
        planner=Planner.__new__(Planner)
        root=dict(id='root',task='Question',type='question',children=['n1'])
        child=dict(id='n1',task='Evidence',type='subquestion',children=[])
        for nodes in [[root,child],[child,root]]:
            self.assertTrue(planner._validate_dag(dict(nodes=nodes),4,12))
        child['children']=['root']
        self.assertFalse(planner._validate_dag(dict(nodes=[root,child]),4,12))

    def test_native_plan_and_checks_need_no_gold_answer(self):
        from systems.b335_g2_qwen35_4b.online import Planner
        class Runtime:
            def call(self,prompt,images=None,cap=2048,stage=None,schema=None,temperature=0,seed=0):
                if cap==1000:
                    assert schema['json_schema']['schema']['properties']['nodes']['maxItems']==6
                    assert temperature==0.5 and seed==0
                    return {"nodes":[{"id":"root","task":"What does the source say?","type":"question","children":[]}],"edges":[]}
                if cap==216:return '<check>{"sufficient":true,"gaps":[]}</check>'
                return '<output>Source-grounded answer.</output>'
        class Graph:
            def find_related_notes_original(self,query,k):
                assert k==5
                from types import SimpleNamespace
                return [0],[SimpleNamespace(content='Only the allowed source.',visual=False,id='allowed::0')]
        with tempfile.TemporaryDirectory() as folder:
            planner=Planner(Runtime(),Graph(),Path(folder))
            answer=planner.run(dict(id='technical',question='What does the source say?'))
            self.assertEqual(answer,'Source-grounded answer.')
            self.assertTrue(all(r['node_ids']==['allowed::0'] for r in planner.retrievals))


class BackendTests(unittest.TestCase):
    def test_port_block_skips_occupied_range_and_is_shared_by_all_workers(self):
        from concurrent.futures import ThreadPoolExecutor
        from systems.b335_g2_qwen35_4b import ports
        attempts=[]
        def available(base):
            attempts.append(base);return base!=10008
        with tempfile.TemporaryDirectory() as folder,patch.object(ports,'block_available',side_effect=available):
            with ThreadPoolExecutor(max_workers=8) as pool:
                values=list(pool.map(lambda _:ports.choose('1',folder),range(8)))
        self.assertEqual(values,[10016]*8)
        self.assertEqual(attempts,[10008,10016])

    def test_graph_pool_uses_all_eight_servers_and_keeps_online_calls_local(self):
        import io
        from systems.b335_g2_qwen35_4b.backend import Runtime
        endpoints=[]
        def response(request,timeout):
            endpoints.append(request.full_url)
            return io.BytesIO(json.dumps(dict(choices=[dict(finish_reason='stop',message=dict(content='source'))],usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))).encode())
        with patch.dict('os.environ',{'G2_GRAPH_SERVER_POOL':'1','G2_SERVER_PORT_BASE':'12000','SLURM_LOCALID':'0'}),patch('urllib.request.urlopen',side_effect=response):
            runtime=Runtime('http://127.0.0.1:12003','test')
            for _ in range(8):runtime.call('Source only',stage='graph_evolve')
            runtime.call('Question',stage='g2_planner_reader')
        self.assertEqual({e.split(':')[-1].split('/')[0] for e in endpoints[:8]},{str(i) for i in range(12000,12008)})
        self.assertEqual(endpoints[-1],'http://127.0.0.1:12003/v1/chat/completions')

    def test_structured_retry_records_truncation_and_uses_native_temperature(self):
        import io
        from systems.b335_g2_qwen35_4b import backend
        values=[dict(choices=[dict(finish_reason='length',message=dict(content='{"broken":'))],usage=dict(prompt_tokens=2,completion_tokens=3,total_tokens=5)),
                dict(choices=[dict(finish_reason='stop',message=dict(content='{"summary":"source"}'))],usage=dict(prompt_tokens=2,completion_tokens=4,total_tokens=6))]
        requests=[]
        def response(request,timeout):
            requests.append(json.loads(request.data))
            return io.BytesIO(json.dumps(values.pop(0)).encode())
        with tempfile.TemporaryDirectory() as folder,patch.object(backend,'HERE',Path(folder)),patch('urllib.request.urlopen',side_effect=response),patch('time.sleep'):
            runtime=backend.Runtime('http://local','test')
            value=runtime.call('Source only',schema={'type':'json_object'})
            self.assertEqual(value,{'summary':'source'})
            self.assertEqual([r['temperature'] for r in requests],[0,0.7])
            self.assertEqual(len(runtime.trace),2)
            self.assertEqual(runtime.trace[0]['finish_reason'],'length')
            self.assertEqual(len(list((Path(folder)/'generation_errors/test').glob('*.json'))),1)


class DispatchTests(unittest.TestCase):
    def test_eight_workers_generate_every_case_once(self):
        import concurrent.futures,threading,time
        from contextlib import closing
        from systems.b335_g2_qwen35_4b import driver
        rows=[dict(id='case_'+str(i)) for i in range(48)]
        barrier=threading.Barrier(8);seen=[];mutex=threading.Lock()
        with tempfile.TemporaryDirectory() as folder,patch.object(driver,'HERE',Path(folder)):
            output=Path(folder)/'full';output.mkdir()
            def worker():
                barrier.wait()
                with closing(driver.claimed_rows(rows,output,'test')) as selected:
                    for row in selected:
                        with mutex:seen.append(row['id'])
                        time.sleep(0.03 if row['id']=='case_0' else 0.001)
                        driver.atomic(output/driver.stem(row),dict(complete=True))
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda _:worker(),range(8)))
            self.assertCountEqual(seen,[r['id'] for r in rows])
            self.assertEqual(len(list(output.glob('*.json'))),48)
            self.assertEqual(list(driver.claimed_rows(rows,output,'test')),[])

    def test_worker_death_releases_unfinished_case(self):
        import subprocess,sys
        from contextlib import closing
        from systems.b335_g2_qwen35_4b import driver
        row=dict(id='interrupted-case')
        with tempfile.TemporaryDirectory() as folder,patch.object(driver,'HERE',Path(folder)):
            lock=Path(folder)/'qa_locks/test'/(driver.stem(row)+'.lock');lock.parent.mkdir(parents=True)
            child=subprocess.Popen([sys.executable,'-B','-c',
                'import fcntl,sys; f=open(sys.argv[1],"a"); fcntl.flock(f,fcntl.LOCK_EX); print("locked",flush=True); sys.stdin.read()',str(lock)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'locked')
                self.assertEqual(list(driver.claimed_rows([row],Path(folder)/'full','test')),[])
            finally:
                child.kill();child.wait(timeout=5);child.stdin.close();child.stdout.close()
            with closing(driver.claimed_rows([row],Path(folder)/'full','test')) as resumed:
                self.assertEqual(next(resumed),row)

    def test_shared_batches_preserve_existing_question_assignment(self):
        from systems.b335_g2_qwen35_4b import driver
        rows=driver.read(driver.HERE/'INPUTS.jsonl')
        for group in range(48):
            original={r['id'] for worker in range(8) for r in rows[8*group+worker::384]}
            balanced={r['id'] for index,r in enumerate(rows) if (index%384)//8==group}
            self.assertEqual(original,balanced)


if __name__=='__main__':unittest.main()
