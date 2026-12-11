import unittest
from types import SimpleNamespace
from unittest.mock import patch
from systems.b361_matched_all_method_timing.common import *
from systems.b361_matched_all_method_timing.graph import run_prepared
from systems.b361_matched_all_method_timing.run import execution

class Tests(unittest.TestCase):
 def test_all_models_cover_same_fixed_cohort_once(self):
  expected={r['id'] for r in read(HERE/'INPUTS.jsonl')};self.assertEqual(len(expected),64)
  for f in MODELS:
   assigned_ids=[r['id'] for b in range(BATCHES[f]) for r in assigned(f,b)]
   self.assertEqual(len(assigned_ids),64);self.assertEqual(set(assigned_ids),expected)
  self.assertEqual(sum(BATCHES.values()),25)
 def test_initial_retrieval_is_outside_but_followups_are_inside(self):
  class Clock:
   value=0
   def __call__(self):return self.value
  clock=Clock()
  class Planner:
   calls=0
   def retriever(self,q,link):
    self.calls+=1;clock.value+=9 if self.calls==1 else 4;return ('evidence',[])
   def run(self,row):
    self.retriever(row['question'],row['id']);self.retriever('subquestion',row['id']);clock.value+=6;return 'answer'
  planner=Planner();v=run_prepared(planner,dict(question='q',id='id'),clock)
  self.assertEqual(planner.calls,2);self.assertEqual(v['wall_seconds'],10);self.assertEqual(v['initial_retrieval_seconds'],9);self.assertEqual(v['answer'],'answer')
 def test_bad_plans_still_get_a_measured_empty_answer(self):
  class Planner:
   def retriever(self,*args):return '',[]
   def run(self,row):self.retriever(row['question'],row['id']);raise RuntimeError('Invalid DAG')
  v=run_prepared(Planner(),dict(question='q',id='id'));self.assertEqual(v['answer'],'');self.assertIsNotNone(v['model_format_failure']);self.assertGreaterEqual(v['wall_seconds'],0)
 def test_nine_methods_use_distinct_warm_and_measured_salts(self):
  class Backend:
   def execute(self,row,method):return dict(answer='answer',trace=[],wall_seconds=1)
   def scope(self,row):return self.execute(row,'check')
   def execute_policy(self,row):return self.execute(row,'adaptive')
   def call(self,*args):return dict(answer='joint',stage='joint')
  class Graph:
   def execute(self,row,salt):return dict(answer='graph',trace=[],wall_seconds=1)
  modules={'systems.b183_joint_cheap_control.run':SimpleNamespace(VISUAL_PRIORITY='joint'),
    'systems.b139_shared_prefix_controller.run':SimpleNamespace(context=lambda chunks:'text')}
  salts=[];b=Backend()
  with patch.dict('sys.modules',modules):
   for phase in ['warm','measured']:
    for m in METHODS:
     v=execution(dict(id='x',question='q',policy_chunks=[],candidate_pages=[]),m,phase,'q3',b,b,Graph(),'job')
     salts.append(v['cache_salt']);self.assertEqual(v['clock_boundary'],'warm_answering_after_initial_evidence_retrieval')
  self.assertEqual(len(set(salts)),18)
if __name__=='__main__':unittest.main()
