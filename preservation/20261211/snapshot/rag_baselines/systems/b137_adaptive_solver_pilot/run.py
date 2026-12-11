import argparse,concurrent.futures,hashlib,json,re,time
from pathlib import Path
from systems.b131_multifamily_base.run import post
from systems.b126_b116_text_supplement.run import SOLVER,atomic
from systems.b82_modular_agent.build_datasets import PROMPTS
from systems.b82_modular_agent.run_modular_eval import visual_content,parse_page_ids
from systems.b23_evidence_family_sft.run import SYSTEM as DIRECT
from systems.b105_prompt_b82_vt.run_shared_search import TEXT_SYSTEM
import systems.b125_b108_all_b47.run as bm
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b137_adaptive_solver_pilot'
COMMON='''You are the final answer editor for document question answering. You receive the original question, a direct visual answer draft, a grounded visual evidence note, and a textual evidence note. Answer every requested part and retain necessary entities, values, units, comparisons, and explanations. Ignore irrelevant material, not-found statements, template echoes, and unsupported speculation. Do not show analysis or use square brackets.\n\n{policy}\n\nReturn exactly one line beginning with:\nfinal_answer: <complete answer>'''
POLICIES={'preserve':SOLVER,
'evidence_first':COMMON.format(policy='Treat the visual draft and textual evidence without a default preference for either. Preserve facts on which they agree. For disagreements, select the claim with explicit support matching the question entity, field, and conditions. Use precise visual grounding to resolve chart, table, or spatial bindings only when it explicitly establishes the disputed fact. A vague, missing, or unbound visual note must not override explicit source-matched text. Do not prefer a candidate merely because it is longer. If neither note establishes a correction, retain the draft. Preserve every other supported requested item.'),
'conservative':COMMON.format(policy='Use the direct draft as the default. Edit it only when a note explicitly supplies the exact source statement or bound value that establishes a necessary correction or a missing requested answer item. Descriptions of relevance, general interpretations, captions without the requested fact, and ambiguous conflicting evidence are insufficient to change the draft. Preserve all other draft content and do not add background.')}

POLICIES['unanchored']=COMMON.format(policy='Reconstruct the answer from the available evidence without making the draft the default. The draft is a candidate answer, not an authoritative source. Compare visual and textual facts for the exact entity, field, units and conditions. Resolve conflicts using explicit source bindings rather than a fixed preference for modality. Combine complementary supported facts and answer all requested parts. Use the draft when it is supported or when neither evidence note supplies a supported alternative. Do not invent a resolution to an unresolved conflict.')
POLICIES['adaptive']=COMMON.format(policy='Choose the appropriate editing behavior for this example: preserve a supported complete draft, correct a contradicted claim, supplement an omitted requested item, or reconstruct an answer when the draft is unreliable. Base that decision on specific facts and source bindings in the notes, not on a blanket visual or textual priority. A vague visual caption cannot veto a precise source-matched textual fact; unbound OCR numbers cannot overturn an explicit visual row or chart binding. Agreement alone is insufficient when sources discuss different entities or conditions. Preserve supported draft content while applying only justified changes. If no note establishes an alternative, keep the draft. Return only the final answer, not your policy choice or analysis.')

def generate(a):
 rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()][a.shard_index::a.num_shards]
 # Same corpus and retrieval process for every model; each uses its own SEARCH.
 bm.CHUNKS=EXP/'data/corpus';index=bm.BM25('all')
 def one(r):
  stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';statepath=EXP/'evaluation'/a.family/'stages'/stem
  state=json.loads(statepath.read_text()) if statepath.exists() else {'id':r['id'],'generation':{}}
  def call(name,system,content,cap):
   if name not in state:
    start=time.perf_counter();payload={'model':'runner','messages':[{'role':'system','content':system},{'role':'user','content':content}],'temperature':0,'max_tokens':cap,'chat_template_kwargs':{'enable_thinking':False}}
    v=post(a.endpoint,payload);c=v['choices'][0];state[name]=c['message']['content'].strip();state['generation'][name]={'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'max_tokens':cap,'latency_seconds':time.perf_counter()-start};atomic(statepath,state)
   return state[name]
  pages=visual_content(r['candidate_pages'],'Question: '+r['question'],1003520)
  draft=call('direct',DIRECT,pages,256);search=call('search',PROMPTS['search'],'Original question: '+r['question'],160)
  locate=call('locate',PROMPTS['locate'],visual_content(r['candidate_pages'],'Original question: '+r['question']+'\nEvidence request: '+search,1003520),192)
  ids=parse_page_ids(locate,[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
  visual=call('visual_evidence',PROMPTS['ground'],visual_content([p for p in r['candidate_pages'] if p['id'] in ids],'Question: '+r['question'],1003520),320)
  chunks=index.retrieve(search);state['retrieved_chunks']=chunks;state['selected_ids']=ids;atomic(statepath,state)
  context='\n\n'.join('Rank {}, document {}, chunk-{}:\n{}'.format(c['rank'],c['document'],c['rank_in_document'],c['text']) for c in chunks)
  text=call('text_evidence',TEXT_SYSTEM,'Original question:\n{}\n\nEvidence request generated by B82 SEARCH:\n{}\n\nRetrieved chunks:\n{}'.format(r['question'],search,context),512)
  user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}\n\nTextual evidence note:\n{}'.format(r['question'],draft,visual,text)
  dest=EXP/'evaluation'/a.family/'direct/records'/stem
  if not dest.exists():atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':draft,'response':draft,'arm':'direct','family':a.family,'pilot_split':r['pilot_split'],'source_document':r['document_id'],'generation':state['generation']['direct'],'reference_used_by_generation':False})
  for arm,system in POLICIES.items():
   dest=EXP/'evaluation'/a.family/arm/'records'/stem
   if dest.exists():continue
   raw=call(arm,system,user,512);match=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(match.group(1) if match else raw).strip()
   if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
   atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':answer,'response':raw,'arm':arm,'family':a.family,'pilot_split':r['pilot_split'],'source_document':r['document_id'],'generation':state['generation'][arm],'reference_used_by_generation':False})
  print(json.dumps({'id':r['id'],'family':a.family,'completed':True}),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family');p.add_argument('--endpoint');p.add_argument('--shard-index',type=int);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();generate(a)
