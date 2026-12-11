import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from systems.b344_check_refine_candidate_pilot.common import choose,choose_final,VARIANTS,read,HERE
from systems.b344_check_refine_candidate_pilot import run

class Tests(unittest.TestCase):
 def test_empty_secondary_cannot_win(self):
  answers=dict(joint='J',text='');scores={'J':dict(ranking_score=1),'':dict(ranking_score=100)}
  self.assertEqual(choose(['joint','text'],answers,scores),'joint')
 def test_rank_ties_retain_first(self):
  answers=dict(joint='J',text='T',refined='R');scores={b:dict(ranking_score=1) for b in answers.values()}
  self.assertEqual(choose_final(list(answers),answers,scores),'joint')
 def test_pilot_is_64_questions_without_outcome_selection(self):
  rows=read(HERE/'INPUTS.jsonl');self.assertEqual(len(rows),64);self.assertEqual(len({r['id'] for r in rows}),64)
  m=json.loads((HERE/'MANIFEST.json').read_text());self.assertTrue(m['selected_without_outcomes']);self.assertFalse(m['checker_training'])
  self.assertEqual(set(m['variants']),set(VARIANTS))
 def test_request_identity_includes_input_modality(self):
  a=run.stage_request('q3','joint','s','q',[dict(id='p',path='/x')],512)
  b=run.stage_request('q3','text','s','q',None,512);self.assertNotEqual(a,b)
 def test_end_to_end_six_choices_and_duplicate_scoring(self):
  row=dict(id='unit',question='question',dataset='test',candidate_pages=[],policy_chunks=[],allowed_documents=[])
  class Pair:
   config=dict(threshold=.5);root=None;adapted=None;pilot_corpora={}
   def __init__(self):self.seen=[]
   def call(self,device,key,system,user,pages=None,cap=512):
    bodies=dict(joint='J',text='T',visual='V',search='find',locate='none',ground='facts',text_ground='text facts',refined_joint='final_answer: RJ',refined_visual='final_answer: RV',refined_visual_text='final_answer: RVT')
    return dict(stage=key,answer=bodies[key],max_tokens=cap,wall_seconds=1)
   def verify(self,state,q,body,stage):
    self.seen.append(body);rank={'J':.8,'T':.7,'V':.6,'RJ':.95,'RV':.85,'RVT':.99}[body]
    return dict(ranking_score=rank,minimum_quality=.9 if body=='T' or body.startswith('R') else .1,quality_probabilities=[.9]*3,wall_seconds=.01)
  class Corpus:
   def __init__(self,*args):pass
   def for_pool(self,*args):return self
   def retrieve(self,*args):return []
  pair=Pair()
  with tempfile.TemporaryDirectory() as tmp,patch.object(run,'HERE',Path(tmp)),patch.object(run,'existing',return_value=({},None)),patch('systems.b329_split_vllm_critic.run.source_prefill',return_value=({},dict(wall_seconds=.1))),patch('systems.b334_bge7.retrieval.Corpus',Corpus):
   run.process(row,'q3',pair)
   values=list((Path(tmp)/'full/q3').glob('*.json'));self.assertEqual(len(values),1)
   r=json.loads(values[0].read_text());self.assertTrue(r['reference_blind']);self.assertFalse(r['checker_retrained'])
   self.assertEqual(r['modes']['current_jt']['answer'],'RJ')
   self.assertEqual(r['modes']['visual_text_pair']['answer'],'T')
   self.assertEqual(r['modes']['visual_only']['answer'],'RV')
   self.assertEqual(r['modes']['visual_text_refinement']['answer'],'RVT')
   self.assertEqual(r['modes']['three_drafts']['answer'],'RJ')
   self.assertEqual(len(pair.seen),len(set(pair.seen)))
   self.assertEqual(r['modes']['current_jt']['generation_calls_proxy'],6)

if __name__=='__main__':unittest.main()
