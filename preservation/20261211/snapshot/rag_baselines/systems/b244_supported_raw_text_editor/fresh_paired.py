import argparse,concurrent.futures,hashlib,importlib.util,json
import numpy as np
from systems.b244_supported_raw_text_editor.collect import ROOT,HERE,SOURCE
BASE=HERE;HERE=BASE/'confirmation'
from systems.b156_native_source_clean_policy.native import atomic,read,write
from systems.b190_budget512_confirmation.paired_grade import SYSTEM
KEYS=['correct','factually_correct','complete']
def prepare():
 result=json.loads((HERE/'QUALITY_RESULTS.json').read_text());assert all(v['point_quality_qualified'] for v in result['families'].values()),'No paired confirmation claim after failed primary criteria.'
 gold={r['question_id']:r for r in read(SOURCE/'splits/confirmation/diagnostic.jsonl')};req=[];same={}
 for f in ['q3','q35']:
  for p in sorted((BASE/'fresh'/f).glob('*.json')):
   r=json.loads(p.read_text());control=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/f/p.name).read_text());g=gold[r['id']];a=r['answer'].strip()
   for comparator,field in [('joint','joint_answer'),('reference','reference_answer')]:
    b=control[field].strip()
    if a==b:same[f+'::'+comparator]=same.get(f+'::'+comparator,0)+1;continue
    for reverse in [False,True]:
     A,B=(b,a) if reverse else (a,b);uid=hashlib.sha256(json.dumps([SYSTEM,g['question'],g['reference_answer'],A,B]).encode()).hexdigest();req.append(dict(uid=uid,id=r['id'],family=f,comparator=comparator,reverse=reverse,question=g['question'],reference=g['reference_answer'],A=A,B=B))
 write(HERE/'paired/INPUTS.jsonl',req);atomic(HERE/'paired/PREPARATION.json',dict(identical=same,requests=len(req),confirmation_only=True,policy_unchanged=True))
def judge(a):
 spec=importlib.util.spec_from_file_location('judge_base',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def call(r):
  dest=HERE/'paired/grades'/(r['uid']+'.json')
  if dest.exists():return
  text='Question: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate A:\n'+r['A']+'\nCandidate B:\n'+r['B'];payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=text)],temperature=0,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));c=payload['choices'][0];v=json.loads(c['message']['content']);assert c['finish_reason']=='stop' and all(isinstance(v[arm][k],bool) for arm in ['A','B'] for k in KEYS);atomic(dest,dict(judge=v,usage=payload.get('usage'),prompt_sha256=hashlib.sha256((SYSTEM+text).encode()).hexdigest()))
 unique={r['uid']:r for r in read(HERE/'paired/INPUTS.jsonl')};rows=sorted(unique.values(),key=lambda r:r['uid'])[a.shard_index::a.num_shards]
 with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:list(pool.map(call,rows))
def report():
 rows=read(HERE/'paired/INPUTS.jsonl');out={}
 for f in ['q3','q35']:
  out[f]={}
  for comparator in ['joint','reference']:
   delta={False:np.zeros(3,dtype=int),True:np.zeros(3,dtype=int)};by={}
   for r in rows:
    if r['family']!=f or r['comparator']!=comparator:continue
    v=json.loads((HERE/'paired/grades'/(r['uid']+'.json')).read_text())['judge'];d=np.array([int(v['A'][k])-int(v['B'][k]) for k in KEYS]);d=-d if r['reverse'] else d;delta[r['reverse']]+=d;by.setdefault(r['id'],[]).append(d)
   out[f][comparator]=dict(delta_pp_by_order={str(k):dict(zip(KEYS,(.5*v).tolist())) for k,v in delta.items()},both_orders_nondegradation_1pp=bool(all((v>=-2).all() for v in delta.values())),order_sensitive_cases=sum(not np.array_equal(v[0],v[1]) for v in by.values()),different_pairs=len(by))
 atomic(HERE/'PAIRED_RESULTS.json',dict(families=out,confirmation_used=True,policy_changed=False,offline_teacher_only=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
 if a.phase=='judge':judge(a)
 else:globals()[a.phase]()
