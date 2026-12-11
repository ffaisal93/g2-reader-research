#!/usr/bin/env python3
"""Paired Gemma diagnostic: solver policy versus visual/text branch contribution."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,re,time
from pathlib import Path
from systems.b131_multifamily_base.run import post
from systems.b126_b116_text_supplement.run import ROOT,BASE_SYSTEM,SUPPLEMENT_RULE,SOLVER,atomic,load,metrics
from systems.b105_prompt_b82_vt.run_shared_search import VISUAL_PRIORITY_SYSTEM
from systems.b104_visdom_reader.run_visdom import combine_prompt,final_answer as visdom_answer
EXP=ROOT/'experiments/b132_gemma_solver_diagnosis'
FAMILIES=['gemma3_4b','gemma4_e4b']
ARMS=['policy_only','visual_priority','fusion_visual_only','fusion_text_only','reader_visual_answer','reader_text_answer']
POLICY='''Supplementary textual evidence may fill a missing requested item or correct an existing draft claim only when it explicitly supports the same entity, field, and condition. A complete draft can still be wrong; apply an explicit supported correction while preserving its other supported parts. For table cells, chart values, and row/column or spatial bindings, prefer precise grounded visual evidence over unbound textual claims. When the visual note is vague, do not let that vagueness block an explicit source-matched textual fact. Ignore not-found statements, unsupported interpretations, and irrelevant text. Do not add unsolicited background. If neither evidence note establishes a correction or missing fact, preserve the draft.'''
NEW_SOLVER=SOLVER.replace(SUPPLEMENT_RULE,POLICY)
assert NEW_SOLVER!=SOLVER

def generate(a):
 rows=[json.loads(l) for l in (EXP/'data'/(a.family+'.jsonl')).open()]
 rows=[r for i,r in enumerate(rows) if i%a.num_shards==a.shard_index]
 def one(r):
  stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
  user='Original question:\n{}\n\nDirect visual answer draft:\n{}\n\nGrounded evidence note:\n{}\n\nSupplementary textual evidence:\n{}'.format(r['question'],r['direct'],r['visual_evidence'],r['text_evidence'])
  empty={'Evidence':'','Chain of Thought':'','Answer':''}
  tasks=[('policy_only',NEW_SOLVER,user,512),('visual_priority',VISUAL_PRIORITY_SYSTEM,user,512),
   ('fusion_visual_only',None,combine_prompt(r['question'],r['visdom_visual'],empty),1000),
   ('fusion_text_only',None,combine_prompt(r['question'],empty,r['visdom_text']),1000)]
  for arm,system,body,cap in tasks:
   dest=EXP/'evaluation'/a.family/arm/'records'/stem
   if dest.exists():continue
   messages=([{'role':'system','content':system}] if system else [])+[{'role':'user','content':body}]
   start=time.perf_counter();v=post(a.endpoint,{'model':'runner','messages':messages,'temperature':0,'max_tokens':cap,'chat_template_kwargs':{'enable_thinking':False}});c=v['choices'][0];raw=c['message']['content'].strip()
   if arm.startswith('fusion'):answer=visdom_answer(raw)
   else:
    match=re.search(r'final_answer\s*:\s*(.*)',raw,re.I|re.S);answer=(match.group(1) if match else raw).strip()
    if answer.startswith('[') and answer.endswith(']'):answer=answer[1:-1].strip()
   atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':answer,'response':raw,'arm':arm,'family':a.family,
    'reference_used_by_generation':False,'max_tokens':cap,'generation':{'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start}})
  for arm,key in [('reader_visual_answer','visdom_visual'),('reader_text_answer','visdom_text')]:
   dest=EXP/'evaluation'/a.family/arm/'records'/stem
   if not dest.exists():atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':r[key]['Answer'],'arm':arm,'family':a.family,'reference_used_by_generation':False,'cached_answer_section':True})
  return r['id']
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  for i,q in enumerate(pool.map(one,rows),1):print(json.dumps({'done':i,'total':len(rows),'id':q,'family':a.family}),flush=True)

def report():
 results={};lines=['# Gemma: VisDoM versus preserving B116 diagnosis','',
  'Diagnostic panel: the same 200 questions for both models, 40 per dataset, selected by a fixed question-ID hash without using model outcomes. Existing drafts, visual/text notes and VisDoM reader responses are reused. No prompts are selected from full-test score sweeps. This is benchmark-informed exploratory diagnosis, not an untouched final test. All changed B116 solvers retain a 512-token cap. VisDoM branch-removal ablations retain the original 1,000-token fusion cap and 512-token cached readers. Thinking off. Frozen Qwen3.5-27B evaluation judge.','']
 names={'base':'Base direct (cached)','b116_visual':'B116 visual-only (cached)','b116_text':'B116 + text (cached)','visdom':'VisDoM both branches (cached)',
  'policy_only':'B116: allow explicit textual corrections','visual_priority':'B108-style visual-priority solver, same notes',
  'fusion_visual_only':'VisDoM fusion, visual reader only','fusion_text_only':'VisDoM fusion, text reader only',
  'reader_visual_answer':'VisDoM visual reader Answer section','reader_text_answer':'VisDoM text reader Answer section'}
 for f in FAMILIES:
  rows=[json.loads(l) for l in (EXP/'data'/(f+'.jsonl')).open()];ids={r['id'] for r in rows};assert len(ids)==200
  js={}
  for a in ['base','b116_visual','b116_text','visdom']:
   j=load(ROOT/'experiments/b131_multifamily_base/evaluation'/f/a/'judgments','question_id');js[a]={q:j[q] for q in ids}
  for a in ARMS:
   j=load(EXP/'evaluation'/f/a/'judgments','question_id');assert set(j)==ids,(f,a,len(j));js[a]=j
  result={a:metrics(j.values()) for a,j in js.items()}
  for a in ARMS:
   b='b116_text' if a in ['policy_only','visual_priority'] else 'visdom'
   result[a]['paired_vs_'+b]={k:{'repairs':sum(js[a][q]['judge'][k] and not js[b][q]['judge'][k] for q in ids),'harms':sum(js[b][q]['judge'][k] and not js[a][q]['judge'][k] for q in ids)} for k in ['correct','factually_correct','complete']}
  results[f]=result
  lines+=['## '+f,'','| Configuration | Strict | Factual | Complete | Average |','|---|---:|---:|---:|---:|']
  for a in ['base','b116_visual','b116_text','visdom',*ARMS]:
   v=result[a];lines+=['| '+names[a]+' | '+' | '.join('{:.1f}% ({})'.format(v[k]['percent'],v[k]['count']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(v['average'])]
  lines+=['','Paired strict repairs/harms: '+json.dumps({a:{'baseline':('b116_text' if a in ['policy_only','visual_priority'] else 'visdom'),'paired':result[a]['paired_vs_'+('b116_text' if a in ['policy_only','visual_priority'] else 'visdom')]['correct']} for a in ARMS})+'','']
 lines.insert(2,'Scoring validation: empty final answers count as failures. Original raw judgments are preserved; all cached and new comparisons use the same guard.')
 atomic(EXP/'RESULTS.json',{'status':'complete','questions_per_model':200,'results':results})
 (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','report']);p.add_argument('--family',choices=FAMILIES);p.add_argument('--endpoint');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 if a.action=='generate':generate(a)
 else:report()
