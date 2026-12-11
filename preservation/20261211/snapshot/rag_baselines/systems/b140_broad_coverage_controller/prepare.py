"""Broaden controller training with audited natural questions, not test outcomes."""
import collections,concurrent.futures,hashlib,json,re
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');OLD=ROOT/'experiments/b139_shared_prefix_controller';EXP=ROOT/'experiments/b140_broad_coverage_controller'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def norm(v):
 v=str(v).lower().replace('https://','http://');m=re.search(r'\d{4}\.\d{4,5}',v);return m.group(0) if m else v.rstrip('/')
def rank(s):return hashlib.sha256(('b140-fixed-source-selection-v1'+s).encode()).hexdigest()
def main():
 if (EXP/'data/MANIFEST.json').exists():return
 prior=read(OLD/'data/questions.jsonl');test=read(OLD/'natural_transfer/generation.jsonl');forbidden={p['sha256'] for r in prior+test for p in r['candidate_pages']};blocked_docs={norm(r['document_id']) for r in prior+test};blocked_questions={' '.join(r['question'].lower().split()) for r in prior+test};accepted={}
 for sp in ['train','validation']:
  for r in read(ROOT/f'b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/{sp}.jsonl'):accepted[r['family_id']]=[c['image'] for m in r['messages'] if m['role']=='user' for c in m['content'] if c['type']=='image']
 raw=[r for r in read(ROOT/'sft_1000_v2/manifest.jsonl') if r['family_id'] in accepted]
 paths={p for v in accepted.values() for p in v}
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:hashes=dict(pool.map(lambda p:(p,hashlib.sha256(Path(p).read_bytes()).hexdigest()),sorted(paths)))
 parent={norm(r['document_id']):norm(r['document_id']) for r in raw}
 def find(x):
  while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
  return x
 owners={}
 for r in raw:
  doc=norm(r['document_id'])
  for i in r['relevant_positions']:
   sha=hashes[accepted[r['family_id']][i]]
   if sha in owners:
    a,b=find(doc),find(owners[sha]);parent[max(a,b)]=min(a,b)
   owners[sha]=doc
 eligible=[r for r in raw if norm(r['document_id']) not in blocked_docs and ' '.join(r['question'].lower().split()) not in blocked_questions and not any(hashes[accepted[r['family_id']][i]] in forbidden for i in r['relevant_positions'])]
 chosen=[];assignment={};counts={}
 for domain in ['fetaqa','qasper','scigraphqa','spiqa','slidevqa']:
  groups={}
  for r in sorted([r for r in eligible if r['dataset']==domain],key=lambda r:rank(r['family_id'])):groups.setdefault(find(norm(r['document_id'])),r)
  need,nfit=(20,12) if domain=='slidevqa' else (60,40);assert len(groups)>=need,(domain,len(groups))
  for n,(group,r) in enumerate(sorted(groups.items(),key=lambda kv:rank(kv[0]))[:need]):
   split='fit' if n<nfit else 'calibration';assignment[group]=split;chosen.append((r,group,split))
  counts[domain]={'available_source_groups':len(groups),'selected':need,'fit':nfit,'calibration':need-nfit}
 pools=collections.defaultdict(dict)
 for r in raw:
  for path in accepted[r['family_id']]:
   sha=hashes[path]
   if sha in forbidden:continue
   group=find(owners[sha]) if sha in owners else sha;split=assignment.get(group,'calibration' if int(rank(group)[:8],16)%5==0 else 'fit');pools[(r['dataset'],split)][sha]=path
 generation=[];diagnostic=[];used={s:set() for s in ['fit','calibration']}
 for r,group,split in chosen:
  original=accepted[r['family_id']];used_here=set();pages=[];pool=pools[(r['dataset'],split)]
  for i,path in enumerate(original):
   sha=hashes[path]
   if sha not in pool or (sha in used_here and i not in r['relevant_positions']):
    assert i not in r['relevant_positions'],('Relevant pages cannot be replaced',r['family_id'],i,split,sha in pool,sha in used_here,assignment.get(group))
    sha=next(h for h in sorted(pool,key=lambda h:rank(r['family_id']+str(i)+h)) if h not in used_here);path=pool[sha]
   used_here.add(sha);pages.append({'id':f'image_{i+1}','path':path,'sha256':sha})
  used[split]|=used_here;uid='original_'+hashlib.sha256(r['family_id'].encode()).hexdigest()[:24]
  generation.append({'id':uid,'question':r['question'],'dataset':r['dataset'],'document_id':r['document_id'],'source_group_id':'natural_source_'+hashlib.sha256(group.encode()).hexdigest()[:24],'candidate_pages':pages,'cascade_split':split,'origin':'new_audited_original'})
  diagnostic.append({'question_id':uid,'question':r['question'],'dataset':r['dataset'],'reference_answer':r['answer']})
 assert not used['fit']&used['calibration'];assert not (used['fit']|used['calibration'])&forbidden
 oldrefs={r['question_id']:r for r in read(OLD/'data/diagnostic_development.jsonl')}
 for r in prior:
  if r['cascade_split']=='confirmation':continue
  generation.append({**r,'cascade_split':'fit','origin':'prior_development_only'});diagnostic.append(oldrefs[r['id']])
 for name,rows in [('generation.jsonl',generation),('diagnostic.jsonl',diagnostic)]:
  (EXP/'data'/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in rows))
 (EXP/'data/corpus').symlink_to(OLD/'natural_transfer/corpus',target_is_directory=True)
 manifest={'questions':len(generation),'split_counts':dict(collections.Counter(r['cascade_split'] for r in generation)),'new_original_sources':counts,'old_96_confirmation_outcomes_used':False,'natural_80_transfer_questions_used':False,'natural_80_outcomes_inspected_for_design':False,'new_fit_calibration_image_overlap':0,'new_images_overlap_any_prior_supplied_or_transfer_image':0,'distractor_policy':'keep original relevant pages and positions; replace only distractors that violate source split or held-out-image exclusion, from same-dataset same-split audited image pool','corpus':'shared source-pixel OCR index only, no reference/evidence annotations','question_hash':hashlib.sha256((EXP/'data/generation.jsonl').read_bytes()).hexdigest(),'policy':'same learned-head feature families and grouped CV; fixed profile inherited from previous development selection; choose threshold on new natural source/image-disjoint calibration only; never on confirmation outcomes'}
 (EXP/'data/MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
