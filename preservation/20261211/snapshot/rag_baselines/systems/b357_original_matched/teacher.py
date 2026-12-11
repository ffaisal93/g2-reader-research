"""Original B296 source annotation and B300 repair/merge, unchanged rules."""
import concurrent.futures,copy
from systems.b357_original_matched.common import *

def main(args):
 from systems.b296_actual_expert_training.source_audit import request,module,uid
 from systems.b300_extractable_source_labels.run import finalize,request as repair_request
 from systems.b339_complete_model_suite.teacher import primary,primary_key
 mod=module();gold={r['question_id']:r for r in read(BASE/'PUBLIC_GOLD.jsonl')}
 split=json.loads((BASE/'SPLITS.json').read_text());fit=set(split['fit']);cal=set(split['cal'])
 gate=HERE/'source_teacher'/('PREFLIGHT_'+str(args.batch)+'.json')
 if not gate.exists():
  for fixture in read(ROOT/'experiments/b296_actual_expert_training/teacher/SOURCE_PREFLIGHT.jsonl'):
   value=request(mod,args.endpoint,fixture);labels={x['id']:x for x in value['teacher'].get('candidates',[])}
   assert all(value['annotation_validity'].get(cid) and labels.get(cid,{}).get('label_valid') is True and labels[cid]['correct'] is expected and labels[cid]['factually_correct'] is expected for cid,expected in fixture['expected'].items())
   repaired=repair_request(mod,args.endpoint,finalize(fixture));labels={x['id']:x for x in repaired['teacher'].get('candidates',[])}
   assert all(repaired['annotation_validity'].get(cid) and labels.get(cid,{}).get('label_valid') is True and labels[cid]['correct'] is expected and labels[cid]['factually_correct'] is expected for cid,expected in fixture['expected'].items())
  atomic(gate,dict(passed=True,original_B296_and_B300_fixtures=True))
 tasks=[('critic',r) for r in critic_rows() if r['id'] in fit|cal]+[('policy',r) for r in policy_rows()]
 tasks=tasks[args.batch::4]
 def one(item):
  category,row=item
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
  a=json.loads((HERE/category/stem(row)).read_text());assert a['complete']
  if category=='critic' and row['id'] in fit:
   dest=HERE/'source_teacher'/stem(row)
   if not dest.exists():
    bodies=sorted({a['answers'][arm] for arm in CRITIC_ARMS if a['answers'][arm].strip()},key=lambda t:hashlib.sha256(t.encode()).hexdigest())
    req=dict(id=row['id'],question=row['question'],reference=gold[row['id']]['reference_answer'],
     candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],candidates=[dict(id=chr(65+i),text=b) for i,b in enumerate(bodies)])
    req['uid']=uid(req)
    original_path=HERE/'source_teacher'/('raw_'+req['uid']+'.json')
    if original_path.exists():original=json.loads(original_path.read_text())
    else:original=request(mod,args.endpoint,req);atomic(original_path,original)
    merged=copy.deepcopy(original);labels={v['id']:v for v in merged['teacher'].get('candidates',[])};proof=[]
    for candidate in req['candidates']:
     cid=candidate['id']
     # Exactly B300: repair malformed evidence citations only; never replace
     # an already-valid annotation or turn unresolved labels into negatives.
     if original['annotation_validity'].get(cid):continue
     repair=finalize(dict(req,candidates=[dict(id='A',text=candidate['text'])]))
     repair_path=HERE/'source_teacher'/('repair_'+repair['uid']+'.json')
     if repair_path.exists():new=json.loads(repair_path.read_text())
     else:new=repair_request(mod,args.endpoint,repair);atomic(repair_path,new)
     fresh=next((v for v in new['teacher'].get('candidates',[]) if v.get('id')=='A'),None)
     prior=labels.get(cid,{})
     agrees=bool(fresh and new['annotation_validity'].get('A') and prior.get('label_valid') is True and fresh.get('label_valid') is True
      and all(type(prior.get(k)) is bool and prior[k]==fresh.get(k) for k in KEYS))
     if agrees:
      fresh=copy.deepcopy(fresh);fresh['id']=cid;labels[cid]=fresh;merged['annotation_validity'][cid]=True;proof.append(repair['uid'])
    merged['teacher']=dict(candidates=list(labels.values()));merged['repaired_requests']=proof
    merged['candidate_answers']={v['id']:v['text'] for v in req['candidates']};merged['original_valid_labels_preserved']=True
    atomic(dest,merged)
  # Original references are used only for offline outcome labels.
  if category=='policy' or row['id'] in cal:
   for body in set(a['answers'].values()):
    primary(args.endpoint,row,gold[row['id']]['reference_answer'],body,HERE/'teacher/primary'/(primary_key(row,body)+'.json'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(one,tasks))
 complete=True
 for category,row in tasks:
  a=json.loads((HERE/category/stem(row)).read_text())
  if category=='critic' and row['id'] in fit:complete &= (HERE/'source_teacher'/stem(row)).exists()
  else:complete &= all((HERE/'teacher/primary'/(primary_key(row,b)+'.json')).exists() for b in a['answers'].values())
 if complete:atomic(HERE/'source_teacher'/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True,original_annotation_and_repair_rules=True))

def data():
 split=json.loads((BASE/'SPLITS.json').read_text());fit=set(split['fit']);out=[];unknown=[]
 for row in critic_rows():
  if row['id'] not in fit:continue
  a=json.loads((HERE/'critic'/stem(row)).read_text());v=json.loads((HERE/'source_teacher'/stem(row)).read_text())
  labels={x['id']:x for x in v['teacher'].get('candidates',[])};known={'':[0,0,0]}
  for cid,body in v['candidate_answers'].items():
   if v['annotation_validity'].get(cid) and labels.get(cid,{}).get('label_valid') is True:known[body]=[int(labels[cid][k]) for k in KEYS]
  enabled={};quality={};seen=set()
  for arm in CRITIC_ARMS:
   body=a['answers'][arm]
   if not body.strip():known[body]=[0,0,0]
   quality[arm]=known.get(body,[0,0,0]);enabled[arm]=body in known and body not in seen
   if enabled[arm]:seen.add(body)
  if any(enabled.values()):out.append(dict(row,answers=a['answers'],quality=quality,supervision_enabled=enabled))
  else:unknown.append(row['id'])
 assert len(out)+len(unknown)==234
 (HERE/'data'/(FAMILY+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
 atomic(HERE/'LABEL_AUDIT.json',dict(eligible_fit=234,supervised_contexts=len(out),source_unknown_not_fitted=unknown,
  original_B309_withholding_rule=True,unknown_never_negative=True))
