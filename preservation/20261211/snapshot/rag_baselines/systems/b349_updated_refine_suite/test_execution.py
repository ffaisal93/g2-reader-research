import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
from systems.b349_updated_refine_suite.execution import Executor
from systems.b349_updated_refine_suite.route_policy import costs,execution_cost

ROW=dict(id='test',question='What value?',candidate_pages=[dict(id='p0',path='/d/a.png',document='d')],policy_chunks=[dict(rank=1,rank_in_document=0,document='d',text='facts')],allowed_documents=['d'],dataset='test')

class FakePair:
 def __init__(self,low=False):
  self.family='q3';self.config=dict(threshold=.5);self.root=None;self.adapted=None
  self.cache_pool=ThreadPoolExecutor(max_workers=1);self.calls=[];self.checks=[];self.low=low
 def call(self,device,stage,system,user,pages=None,cap=512):
  self.calls.append((stage,user,cap))
  body=dict(direct='V',text='T',search='request',locate='p0',ground='facts',dr_visual='final_answer: R',text_ground='text facts',dr_visual_text='final_answer: RT')[stage]
  return dict(stage=stage,answer=body,wall_seconds=.1)
 def verify(self,state,question,body,stage):
  self.checks.append(body);p=.1 if self.low and body=='T' else .9
  return dict(quality_probabilities=[p]*3,minimum_quality=p,ranking_score={'V':1.,'T':2.,'R':3.}.get(body,0.),hidden=[.1,.2,.3,.4],wall_seconds=.1)

class ExecutionTests(unittest.TestCase):
 def exercise(self,tree,low=False):
  pair=FakePair(low);e=Executor(pair,ROW,'test',{})
  with patch('systems.b349_updated_refine_suite.critic.source_state',return_value={}) as prefix,patch('systems.b349_updated_refine_suite.execution.sha',return_value='test'):
   try:r=e.adaptive(dict(tree=tree));return r,e.check_result,pair.calls,pair.checks,prefix.call_count
   finally:e.close();pair.cache_pool.shutdown()
 def test_visual_or_text_leaf_skips_all_checking(self):
  for action,body in [(1,'V'),(2,'T')]:
   r,c,calls,checks,n=self.exercise(dict(action=action));self.assertEqual(r['answer'],body);self.assertIsNone(c);self.assertEqual(len(calls),1);self.assertEqual(checks,[]);self.assertEqual(n,0)
 def test_checker_rule_obtains_features_then_reuses_visual_draft(self):
  tree=dict(feature=19,threshold=3,left=dict(action=1),right=dict(action=0))
  r,c,calls,checks,n=self.exercise(tree);self.assertEqual(r['answer'],'V');self.assertEqual(c['selected'],'text');self.assertEqual(Counter(k for k,_,_ in calls),dict(direct=1,text=1));self.assertEqual(len(checks),2);self.assertEqual(n,1)
 def test_refinement_keeps_visual_anchor_when_text_was_selected(self):
  r,c,calls,checks,n=self.exercise(dict(action=0),low=True);self.assertEqual(c['initial_selected'],'text');self.assertTrue(c['refinement_executed']);self.assertEqual(c['selected'],'refined');self.assertEqual(r['answer'],'R');self.assertEqual(n,1)
  edit=next(user for stage,user,_ in calls if stage=='dr_visual');self.assertIn('Direct visual answer draft:\nV',edit);self.assertNotIn('Direct visual answer draft:\nT',edit);self.assertEqual(Counter(checks),dict(V=1,T=1,R=1));self.assertEqual(len(c['features']),41)
 def test_cost_charges_feature_acquisition_and_shared_work(self):
  w=dict(direct=1.,text=2.,search=3.,locate=4.,ground=5.,dr_visual=6.,text_ground=7.,dr_visual_text=8.,fusion_visual=9.,fusion_text=10.,fusion=11.)
  root,extra,standalone=costs(w,True);self.assertEqual(root,21.);self.assertEqual(extra[1],0.);self.assertEqual(extra[2],0.);self.assertEqual(extra[4],0.)
  self.assertEqual(execution_cost(dict(action=1),[0]*41,root,extra,standalone,[True]*6),1.)
  t=dict(feature=19,threshold=1,left=dict(action=1),right=dict(action=0));self.assertEqual(execution_cost(t,[0]*41,root,extra,standalone,[True]*6),21.)
 def test_sixth_action_runs_text_retrieval_inside_allowed_pool(self):
  class Bound:
   def __init__(self):self.allowed=None;self.query=None
   def for_pool(self,allowed):self.allowed=allowed;return self
   def retrieve(self,query):self.query=query;return ROW['policy_chunks']
  pair=FakePair();index=Bound();e=Executor(pair,ROW,'test',dict(test=index))
  try:
   answer=e.refine(True);self.assertEqual(answer,'RT');self.assertEqual(index.allowed,ROW['allowed_documents']);self.assertEqual(index.query,'request');self.assertEqual(len(pair.calls),6)
  finally:e.close();pair.cache_pool.shutdown()
 def test_empty_optional_text_falls_back_to_check_without_repeating_text(self):
  pair=FakePair();original=pair.call
  def call(*a,**kw):
   value=original(*a,**kw)
   if value['stage']=='text':value['answer']=''
   return value
  pair.call=call;e=Executor(pair,ROW,'test',{})
  with patch('systems.b349_updated_refine_suite.critic.source_state',return_value={}),patch('systems.b349_updated_refine_suite.execution.sha',return_value='test'):
   try:
    r=e.adaptive(dict(tree=dict(action=2)));self.assertTrue(r['empty_optional_fallback']);self.assertEqual(r['answer'],'V');self.assertEqual(Counter(k for k,_,_ in pair.calls),dict(direct=1,text=1))
   finally:e.close();pair.cache_pool.shutdown()
 def test_tree_can_select_both_new_and_last_actions(self):
  import numpy as np
  from systems.b327_full_information_policy.run import tree_fit,tree_predict
  x=np.r_[np.zeros(32),np.ones(32)].reshape(-1,1);u=np.zeros((64,6));u[:32,5]=1;u[32:,2]=1
  tree=tree_fit(x,u,depth=1);self.assertEqual(set(tree_predict(tree,x)),{2,5});self.assertEqual(tree['threshold'],.5)

if __name__=='__main__':unittest.main()
