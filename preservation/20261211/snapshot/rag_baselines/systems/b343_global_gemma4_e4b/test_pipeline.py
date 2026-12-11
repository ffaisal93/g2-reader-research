"""CPU checks for source isolation, global evolution and immutable pass semantics."""
import asyncio,copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from systems.b343_global_gemma4_e4b.common import restricted_indices,restricted_links,atomic,WORKERS
from systems.b343_global_gemma4_e4b.online import induced_graph
from systems.b343_global_gemma4_e4b import graph,common

class Runtime:
    family='q3vl_32b'
    def __init__(self):self.trace=[];self.messages=[]
    def embed(self,texts,query=False):
        out=np.zeros((len(texts),768),dtype=np.float32);out[:,0]=1;return out
    def call(self,*args,**kw):
        if kw.get('stage')=='graph_initialize':return dict(summary='source summary',keywords=['source'],tags=['test'])
        self.messages.append(kw['messages'])
        return dict(should_update=True,new_summary='evolved description',new_keywords=['updated'],suggested_connections=[1,999,-1])

def nodes():
    return [dict(index=i,dataset='test',document=d,local_index=i,content='raw source '+d,visual=False,
        source_context='',caption='',context='summary '+d,keywords=['source'],tags=[],initial_links=[],links=links)
        for i,(d,links) in enumerate([('allowed',[1,2]),('forbidden',[0]),('allowed2',[1])])]

class Tests(unittest.TestCase):
    def test_workers_steal_without_duplicate_node_processing(self):
        from systems.b343_global_gemma4_e4b import driver
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);calls=[]
            with patch.object(common,'HERE',folder),patch.object(driver,'HERE',folder),patch.object(driver,'deadline',return_value=False):
                atomic(folder/'legacy_shards/0.json',dict(protected_shards=[]))
                async def fake(index,nodes,runtime,iteration,neighbors):
                    calls.append(index);await asyncio.sleep(.001);atomic(common.part(iteration,index),dict(complete=True))
                async def run():
                    await asyncio.gather(driver.node_work([0],[None]*16,Runtime(),0),driver.node_work([1],[None]*16,Runtime(),0))
                with patch.object(graph,'process_node',side_effect=fake):asyncio.run(run())
                self.assertEqual(sorted(calls),list(range(16)))
                self.assertEqual(len(calls),len(set(calls)))
    def test_legacy_workers_nodes_are_not_stolen(self):
        from systems.b343_global_gemma4_e4b import driver
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);calls=[]
            with patch.object(common,'HERE',folder),patch.object(driver,'HERE',folder),patch.object(driver,'deadline',return_value=False):
                atomic(folder/'legacy_shards/0.json',dict(protected_shards=[1]))
                async def fake(index,nodes,runtime,iteration,neighbors):
                    calls.append(index);atomic(common.part(iteration,index),dict(complete=True))
                with patch.object(graph,'process_node',side_effect=fake):asyncio.run(driver.node_work([0],[None]*3,Runtime(),0))
                self.assertEqual(set(calls),{0,2})
    def test_image_cache_keeps_identical_bytes(self):
        from PIL import Image
        from systems.b343_global_gemma4_e4b.backend import image_b64
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'image.png');Image.new('RGB',(64,32),(40,100,200)).save(path)
            expected=image_b64.__wrapped__(path);self.assertEqual(image_b64(path),expected)
            hits=image_b64.cache_info().hits;self.assertEqual(image_b64(path),expected)
            self.assertEqual(image_b64.cache_info().hits,hits+1)
    def test_online_timer_preserves_total_and_components(self):
        from systems.b343_global_gemma4_e4b import online
        class FakePlanner:
            def __init__(self,runtime,graph,folder):
                self.runtime=runtime;self.retrievals=[];self.dag_attempts=[]
            def run(self,row):
                self.runtime.trace.append(dict(wall_seconds=.1))
                self.retrievals.append(dict(wall_seconds=.01))
                return 'test answer'
        n=nodes();v=np.ones((3,768),dtype=np.float32);r=Runtime()
        with patch.object(online,'Planner',FakePlanner):
            result=online.execute(dict(id='timing_test',dataset='test',allowed_documents=['allowed','allowed2']),r,snapshot=(n,v))
        self.assertGreaterEqual(result['wall_seconds'],0)
        self.assertEqual(result['timing']['generation_request_seconds'],.1)
        self.assertEqual(result['timing']['retrieval_seconds'],.01)
        self.assertFalse(result['timing']['loaded_global_index_this_question'])
        for key in ['global_index_load_seconds','pool_filter_seconds','planning_and_answering_seconds']:self.assertGreaterEqual(result['timing'][key],0)
    def test_ingestion_timing_excludes_smoke_and_accounts_gpu_allocations(self):
        from systems.b343_global_gemma4_e4b import audit
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch.object(common,'HERE',folder),patch.object(audit,'HERE',folder):
                atomic(folder/'STATE.json',dict(ingestion_started_unix=100,submissions=[dict(stage='nodes_0',job='123',indices=[0])]))
                atomic(folder/'GRAPH_READY.json',dict(unix=200))
                for i in range(4):atomic(common.graph_dir(i)/'COMPLETE.json',dict(merge_seconds=1))
                (folder/'attempts').mkdir();(folder/'attempts/x.jsonl').write_text(json.dumps(dict(wall_seconds=5))+'\n')
                atomic(folder/'generation_calls/123/offline.json',dict(salt='b340:offline:0',wall_seconds=6))
                atomic(folder/'generation_calls/111/smoke.json',dict(salt='b340:technical_smoke:0',wall_seconds=999))
                with patch.object(audit.subprocess,'check_output',return_value='123_0|COMPLETED|120|cpu=56,gres/gpu=8|start|end\n'):
                    result=audit.ingestion_timing()
                self.assertEqual(result['elapsed_seconds_including_queue'],100)
                self.assertEqual(result['generation_calls'],1)
                self.assertEqual(result['generation_request_seconds'],6)
                self.assertAlmostEqual(result['allocated_gpu_hours'],120*8/3600)
                self.assertTrue(result['allocation_accounting_final'])
    def test_all_43325_nodes_assigned_once_per_pass(self):
        assignments=[list(range(batch*WORKERS+worker,43325,48*WORKERS)) for batch in range(48) for worker in range(WORKERS)]
        flat=[i for group in assignments for i in group]
        self.assertEqual(len(flat),43325)
        self.assertEqual(len(set(flat)),43325)
        self.assertEqual(sorted(flat),list(range(43325)))
    def test_next_pass_waits_for_merge_complete_marker(self):
        from systems.b343_global_gemma4_e4b import workflow
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);atomic(folder/'SMOKE_PASS.json',dict(complete=True))
            called=[]
            atomic(folder/'experiments/b340_global_content_graph/QA_GENERATION_READY.json',dict(complete=True))
            def stage(state,name,*args,**kwargs):
                called.append(name)
                return name=='nodes_0'
            with patch.object(workflow,'ROOT',folder),patch.object(common,'HERE',folder),patch.object(workflow,'HERE',folder),patch.object(workflow,'queue',return_value=[]),patch.object(workflow,'stage',side_effect=stage):
                self.assertFalse(workflow.step({}))
            self.assertEqual(called,['nodes_0','merge_0'])
    def test_incomplete_merge_cannot_publish_complete_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with patch.object(common,'HERE',folder),patch.object(graph,'HERE',folder):
                atomic(folder/'SOURCES.json',nodes())
                with self.assertRaises(FileNotFoundError):graph.merge(0)
                self.assertFalse((folder/'graph/0/COMPLETE.json').exists())
    def test_filtered_nodes_and_remapped_links(self):
        n=nodes();ids=restricted_indices(n,'test',['allowed','allowed2'])
        self.assertEqual(ids,[0,2]);self.assertEqual(restricted_links(n,ids),[[1],[]])
    def test_no_forbidden_node_even_when_similarity_highest(self):
        n=nodes();v=np.zeros((3,768),dtype=np.float32);v[:,0]=[.5,1,.2]
        r=Runtime();g=induced_graph(n,v,dict(dataset='test',allowed_documents=['allowed','allowed2']),r)
        _,selected=g.find_related_notes_original('question',k=5)
        self.assertEqual({g.source_provenance[s.id]['document'] for s in selected},{'allowed','allowed2'})
        self.assertTrue(all(s.content!='raw source forbidden' for s in selected))
        self.assertEqual([s.links for s in g.memories.values()],[[1],[]])
    def test_same_document_name_in_other_dataset_excluded(self):
        n=nodes();n[1]['document']='allowed';n[1]['dataset']='other'
        self.assertEqual(restricted_indices(n,'test',['allowed']),[0])
    def test_global_evolution_can_read_other_document(self):
        n=nodes();snapshot=copy.deepcopy(n);r=Runtime()
        nearest=np.asarray([[1,2],[0,2],[0,1]])
        value=asyncio.run(graph.process_node(0,n,r,1,nearest,False))
        self.assertEqual(n,snapshot)
        self.assertEqual(value['node']['context'],'evolved description')
        self.assertEqual(value['node']['links'],[1])
        self.assertIn('test::forbidden',value['neighbor_documents'])
        self.assertIn('raw source forbidden',r.messages[0][1]['content'][0]['text'])
        self.assertFalse(value['question_or_reference_used'])
    def test_initialization_uses_raw_source(self):
        n=nodes();r=Runtime();value=asyncio.run(graph.process_node(0,n,r,0,save=False))
        self.assertEqual(value['node']['context'],'source summary')
        self.assertEqual(value['node']['content'],'raw source allowed')
        self.assertEqual(len(value['embedding']),768)
    def test_global_neighbor_merge_and_no_self_edges(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(common,'HERE',Path('/tmp/unused')):
            folder=Path(tmp)
            with patch.object(common,'HERE',folder),patch.object(graph,'HERE',folder):
                n=nodes();atomic(folder/'SOURCES.json',n)
                for i,item in enumerate(n):
                    item['links']=[]
                    vec=np.zeros(768);vec[0]=1;vec[1]=i*.1;vec/=np.linalg.norm(vec)
                    atomic(common.part(0,i),dict(index=i,iteration=0,node=item,embedding=vec.tolist(),query_embedding=vec.tolist(),seconds=1,format_failure=None,source_only=True,question_or_reference_used=False))
                graph.merge(0)
                nearest=np.load(folder/'graph/0/neighbors.npy')
                self.assertEqual(nearest.shape,(3,2))
                self.assertTrue(all(i not in row for i,row in enumerate(nearest)))
                self.assertTrue((folder/'graph/0/COMPLETE.json').exists())

if __name__=='__main__':unittest.main()
