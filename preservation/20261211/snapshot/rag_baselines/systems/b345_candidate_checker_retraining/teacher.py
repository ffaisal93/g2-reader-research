"""Source-validated training labels shared only across identical evidence views."""
import argparse,concurrent.futures,time,os
from systems.b345_candidate_checker_retraining.common import *

def main(args):
 from systems.b296_actual_expert_training.source_audit import request,module
 m=module();rows=read(HERE/'DEVELOPMENT_INPUTS.jsonl')[args.batch::4];gold={r['question_id']:r for r in read(HERE/'DEVELOPMENT_GOLD.jsonl')}
 gate=HERE/'source_teacher'/args.family/('PREFLIGHT_'+str(args.batch)+'.json')
 if not gate.exists():
  for fixture in read(ROOT/'experiments/b296_actual_expert_training/teacher/SOURCE_PREFLIGHT.jsonl'):
   value=request(m,args.endpoint,fixture);labels={c['id']:c for c in value['teacher'].get('candidates',[])}
   assert all(value['annotation_validity'].get(k) and labels.get(k,{}).get('label_valid') is True and labels[k]['correct'] is expected and labels[k]['factually_correct'] is expected for k,expected in fixture['expected'].items())
  atomic(gate,dict(passed=True))
 def one(row):
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
  a=actor(row,args.family)
  for view in ['v','vt']:
   path=HERE/'source_teacher'/args.family/view/stem(row)
   if path.exists():continue
   if row['split']=='cal':
    atomic(path,dict(id=row['id'],view=view,labels_by_answer={},source_supervision_skipped_calibration=True,unknown_withheld=True))
    continue
   available=['visual','dr_visual','visual_expert'] if view=='v' else ALL_ARMS
   bodies=sorted({a['answers'][arm] for arm in available if a['answers'][arm].strip()},key=lambda t:hashlib.sha256(t.encode()).hexdigest())
   valid={};details=[]
   for group in range(0,len(bodies),4):
    chunk=bodies[group:group+4];versions=[]
    for reverse in [False,True]:
     request_bodies=chunk[::-1] if reverse else chunk
     req=dict(id=row['id'],question=row['question'],reference=gold[row['id']]['reference_answer'],candidate_pages=row['candidate_pages'],policy_chunks=[] if view=='v' else row['policy_chunks'],candidates=[dict(id=chr(65+i),text=body) for i,body in enumerate(request_bodies)])
     req['uid']=hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest();cache=HERE/'source_teacher/requests'/(req['uid']+'.json')
     if cache.exists():result=json.loads(cache.read_text())
     else:result=request(m,args.endpoint,req);atomic(cache,result)
     byid={c['id']:c for c in result['teacher'].get('candidates',[])}
     versions.append({c['text']:byid[c['id']] for c in req['candidates'] if result['annotation_validity'].get(c['id']) and byid.get(c['id'],{}).get('label_valid') is True})
     details.append(dict(uid=req['uid'],valid=sum(bool(v) for v in result['annotation_validity'].values())))
    for body in chunk:
     if all(body in v for v in versions) and all(versions[0][body][k]==versions[1][body][k] for k in KEYS):valid[body]=[int(versions[0][body][k]) for k in KEYS]
   valid['']=[0,0,0];atomic(path,dict(id=row['id'],view=view,labels_by_answer=valid,unknown_withheld=True,two_order_agreement=True,requests=details))
 with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(one,rows))
 assert all((HERE/'source_teacher'/args.family/v/stem(r)).exists() for r in rows for v in ['v','vt'])
 atomic(HERE/'source_teacher'/args.family/('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))

def training_rows(key):
 out=[];f=base_family(key)
 for row in read(HERE/'DEVELOPMENT_INPUTS.jsonl'):
  labels=json.loads((HERE/'source_teacher'/f/spec(key)['view']/stem(row)).read_text())['labels_by_answer'];a=actor(row,f);seen=set();quality={};enabled={}
  for arm in arms(key):
   body=a['answers'][arm];quality[arm]=labels.get(body,[0,0,0]);enabled[arm]=body in labels and body not in seen
   if enabled[arm]:seen.add(body)
  out.append(dict(row,answers=a['answers'],quality=quality,supervision_enabled=enabled))
 fit=[r for r in out if r['split']=='fit' and any(r['supervision_enabled'].values())];assert len(fit)>=100,(key,'Insufficient source-supervised questions',len(fit))
 (HERE/'data'/(key+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in fit));atomic(HERE/'training'/key/'LABEL_AUDIT.json',dict(supervised_contexts=len(fit),invalid_labels_withheld=True,view=spec(key)['view']))
 return out

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--batch',type=int,required=True);p.add_argument('--endpoint',required=True);main(p.parse_args())
