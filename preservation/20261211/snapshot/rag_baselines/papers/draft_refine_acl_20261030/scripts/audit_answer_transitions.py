"""Prepare exact-string, within-question answer transitions; reuse only existing anonymous labels."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,re,os
P=Path(__file__).resolve().parents[1];R=P.parents[1];E=R/'experiments';OUT=P/'data/answer_transitions';OUT.mkdir(exist_ok=True)
F=['q3','q35','q35_4b','gemma4_e4b','q3vl_32b'];K=['correct','factually_correct','complete']
ledger=json.loads((P/'data/main_comparison_verified.json').read_text())['models']
manifest=json.loads((E/'b339_complete_model_suite/MANIFEST.json').read_text())
rows={r['id']:r for r in map(json.loads,(E/'b339_complete_model_suite/INPUTS.jsonl').read_text().splitlines())}
def key(qid,a):return 'cand_'+hashlib.sha256(json.dumps([qid,a.strip()],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def parse(a):
 m=re.search(r'final_answer\s*:\s*(.*)',a,re.I|re.S);t=(m.group(1) if m else a).strip()
 return t[1:-1].strip() if t.startswith('[') and t.endswith(']') else t
cache={}
def records(ex,f):
 if (ex,f) not in cache:
  files=list((E/ex/'full'/f).glob('*.json'))
  with ThreadPoolExecutor(max_workers=12) as pool:cache[ex,f]={v['id']:v for v in pool.map(lambda p:json.loads(p.read_text()),files)}
 return cache[ex,f]
def values(f,m):
 c=ledger[f][m];ex=c['source'];actual=c['source_method'];return {qid:r['modes'][actual] for qid,r in records(ex,f).items()}
transitions=[];requests={};notes={}
def add(f,stage,qid,before,after,gate,extra=None):
 bu,au=key(qid,before),key(qid,after)
 for uid,body in [(bu,before),(au,after)]:requests[uid]=dict(id=uid,question_id=qid,answer=body)
 transitions.append(dict(family=f,stage=stage,id=qid,before_uid=bu,after_uid=au,changed=before.strip()!=after.strip(),gate=bool(gate),**(extra or {})))
for f in F:
 drv=values(f,'dr_v');cr=values(f,'check_refine');ad=values(f,'adaptive_refine')
 for qid,row in rows.items():
  v=drv[qid];st={t['stage']:t for t in v['trace']};draft=st.get('direct_visual',st.get('direct'))['answer']
  add(f,'DR-V',qid,draft,v['answer'],True)
  v=cr[qid];st={t['stage']:t for t in v['trace']};j=st['joint']['answer'];text=st['text']['answer'];scores=v['scores'];choice=max([0,1] if text.strip() else [0],key=lambda k:(scores[str(k)]['ranking_score'],-k));initial=[j,text][choice]
  add(f,'Check-and-Refine',qid,initial,v['answer'],v['refinement_executed'],dict(selected_revision=v['route']==2,initial_choice=choice))
  v=ad[qid];action=v['action'];b=v.get('scope_answer');paired=True
  if b is None:
   if action==0:b=v['answer']
   else:b=cr[qid]['answer'];paired=False
  add(f,'Adaptive-Refine',qid,b,v['answer'],action!=0,dict(action=action,same_execution_control=paired))
 print('Prepared',f,flush=True);cache.clear()
(OUT/'transitions.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in transitions));(OUT/'requests.jsonl').write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in requests.values()))
# Canonical answer hashes may have been judged in several completed experiments.
priority=['b339_complete_model_suite','b334_bge7','b331_matched_baselines','b336_qwen35_4b_baselines','b355_joint_draft_baseline','b349_updated_refine_suite','b354_gemma_original_plus_visual','b347_visual_text_confirmation','b356_gemma_adaptive_refine','b359_gemma_original_reproduction','b357_original_method_reproduction']
folders=[]
for ex in priority:
 for sub in ['teacher/primary','benchmark_teacher/primary']:
  p=E/ex/sub
  if p.exists():folders.append(p)
found={};need=set(requests)
for folder in folders:
 for entry in os.scandir(folder):
  uid=entry.name.removesuffix('.json')
  if uid in need:found[uid]=Path(entry.path);need.remove(uid)
 print('Indexed',folder.parent.parent.name,len(found),'found,',len(need),'unmatched',flush=True)
 if not need:break
with ThreadPoolExecutor(max_workers=16) as pool:
 labels={uid:v for uid,v in zip(found,pool.map(lambda p:json.loads(p.read_text()),found.values()))}
for uid,r in requests.items():
 if not r['answer'].strip():labels[uid]=dict(judge={k:False for k in K},deterministic_empty=True);need.discard(uid)
for uid,v in labels.items():assert all(type(v['judge'].get(k)) is bool for k in K),uid
(OUT/'existing_labels.json').write_text(json.dumps(labels)+'\n');(OUT/'label_sources.json').write_text(json.dumps({uid:str(p.relative_to(R)) for uid,p in found.items()},indent=2)+'\n')
(OUT/'missing_requests.jsonl').write_text(''.join(json.dumps(requests[uid],ensure_ascii=False)+'\n' for uid in sorted(need)))
coverage={}
for f in F:
 coverage[f]={}
 for stage in ['DR-V','Check-and-Refine','Adaptive-Refine']:
  ts=[t for t in transitions if t['family']==f and t['stage']==stage];coverage[f][stage]=dict(n=len(ts),paired_labels=sum(t['before_uid'] in labels and t['after_uid'] in labels for t in ts),gate=sum(t['gate'] for t in ts),changed=sum(t['changed'] for t in ts))
report=dict(unique_candidates=len(requests),missing_candidates=len(need),coverage=coverage)
(OUT/'COVERAGE.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
