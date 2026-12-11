"""Original B339 serving wrapper with the original-recipe fitted artifacts."""
import argparse,concurrent.futures,fcntl,random,statistics
import numpy as np
from systems.b359_gemma_original_reproduction.common import *

def configure():
 import systems.b339_complete_model_suite.critic as critic
 critic.MODELS=MODELS;critic.model_path=model_path;critic.config_path=config_path;critic.policy_path=policy_path
 return critic

def validate(pair):
 import torch
 from scipy.special import expit
 from systems.b278_pointwise_source_choice.run import prefix_only
 from systems.b324_clean_global_options.postfit import observed_features
 row=policy_rows()[0];a=json.loads((HERE/'policy'/stem(row)).read_text());m=json.loads((HERE/'policy_features'/stem(row)).read_text())
 z=np.load((HERE/'policy_features'/stem(row)).with_suffix('.npz'))[pair.config['feature']]
 quality=torch.load(pair.config['absolute_head'],weights_only=True,map_location='cpu');ranking=torch.load(pair.config['ranking_head'],weights_only=True,map_location='cpu')
 with pair.adapted.disable_adapter():state=prefix_only(pair.root,*source_prefix(row))[1]
 scores={};hidden={};errors={}
 for arm in CRITIC_ARMS:
  body=a['answers'][arm];h=np.asarray(z[m['arm_indices'][arm]],dtype=np.float64)
  v=pair.verify(state,row['question'],body,'original_matched_parity');hidden[arm]=v.pop('hidden');scores[arm]=v
  errors[arm]=max(float(np.max(np.abs(expit(h@quality['weight'].numpy().T+quality['bias'].numpy())-v['quality_probabilities']))),
   abs(float(np.mean(h@ranking['weight'].numpy().T+ranking['bias'].numpy()))-v['ranking_score']))
 del state
 assert max(errors.values())<1e-4,errors
 choice,expanded,x=observed_features(row,a['answers'],lambda arm:(scores[arm]['quality_probabilities'],scores[arm]['ranking_score']),lambda arm:hidden[arm],pair.config['threshold'])
 saved=json.loads((HERE/'POLICY_OBSERVATIONS.json').read_text())[0]
 assert np.max(np.abs(x-saved['x']))<1e-4 and expanded==saved['expanded']
 atomic(HERE/'technical/PARITY.json',dict(passed=True,errors=errors,feature_linf=float(np.max(np.abs(x-saved['x']))),
  original41_fields=True,training_to_serving_model_placement_checked=True))

def collect(args):
 from systems.b334_bge7.run import Baselines
 from systems.b334_bge7.retrieval import Corpus
 core=configure();pair=core.make_pair(FAMILY,args.endpoint);pair.baselines=Baselines(args.endpoint,{})
 rows=read(BASE/('SMOKE_INPUTS.jsonl' if args.phase=='smoke' else 'INPUTS.jsonl'))
 assigned=rows[args.worker::args.workers];category='smoke' if args.phase=='smoke' else 'full';corpora={}
 try:
  if args.phase=='smoke' and args.worker==0:validate(pair)
  for row in assigned:
   path=HERE/category/FAMILY/stem(row)
   if path.exists():continue
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:return
   if row['dataset'] not in corpora:corpora[row['dataset']]=Corpus(row['dataset'])
   pair.baselines.indexes[row['dataset']]=corpora[row['dataset']].for_pool(row['allowed_documents'])
   pair.baselines.previous.indexes=pair.baselines.indexes
   partial=HERE/'partial'/FAMILY/stem(row)
   modes=json.loads(partial.read_text()) if partial.exists() else {}
   order=['check_refine','adaptive_refine'];random.Random('339:'+FAMILY+':'+row['id']).shuffle(order)
   for method in order:
    if method in modes:continue
    salt='339:'+FAMILY+':'+row['id']+':'+method;pair.cache_salt=salt;pair.baselines.cache_salt=salt
    result=pair.scope(row) if method=='check_refine' else pair.execute_policy(row)
    for v in result['trace']:v.pop('hidden',None)
    modes[method]=result;atomic(partial,modes)
   atomic(path,dict(id=row['id'],dataset=row['dataset'],family=FAMILY,modes=modes,complete=True,
    original_inference_code_used=True,source_config_sha256=sha(config_path()),policy_sha256=sha(policy_path())))
  if args.phase=='full':
   panel=read(BASE/'TIMING_INPUTS.jsonl')[args.worker::args.workers]
   # Explicit standalone warmup before the separate same64-question panel.
   if panel:
    warm=panel[0]
    if warm['dataset'] not in corpora:corpora[warm['dataset']]=Corpus(warm['dataset'])
    pair.baselines.indexes[warm['dataset']]=corpora[warm['dataset']].for_pool(warm['allowed_documents']);pair.baselines.previous.indexes=pair.baselines.indexes
    pair.cache_salt='357:warm:'+FAMILY+':'+str(args.worker);pair.baselines.cache_salt=pair.cache_salt
    for method in ['check_refine','adaptive_refine','fusion']:
     pair.scope(warm) if method=='check_refine' else pair.execute_policy(warm) if method=='adaptive_refine' else pair.baselines.execute(warm,'visdom')
   for row in panel:
    path=HERE/'timing'/FAMILY/stem(row)
    if path.exists():continue
    if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:return
    if row['dataset'] not in corpora:corpora[row['dataset']]=Corpus(row['dataset'])
    pair.baselines.indexes[row['dataset']]=corpora[row['dataset']].for_pool(row['allowed_documents']);pair.baselines.previous.indexes=pair.baselines.indexes
    order=['check_refine','adaptive_refine','fusion'];random.Random('357-timing:'+row['id']).shuffle(order);modes={}
    for method in order:
     salt='357:timing:'+FAMILY+':'+row['id']+':'+method;pair.cache_salt=salt;pair.baselines.cache_salt=salt
     result=pair.scope(row) if method=='check_refine' else pair.execute_policy(row) if method=='adaptive_refine' else pair.baselines.execute(row,'visdom')
     for v in result['trace']:v.pop('hidden',None)
     modes[method]=result
    atomic(path,dict(id=row['id'],modes=modes,complete=True))
 finally:pair.pool.shutdown();pair.cache_pool.shutdown()

def grade(args):
 from systems.b339_complete_model_suite.teacher import primary,primary_key
 from systems.b294_matched_fusion_control.grade import judge_module
 gold={r['question_id']:r['reference_answer'] for r in read(BASE/'GOLD.jsonl')};system=judge_module().SYSTEM
 rows=read(BASE/'INPUTS.jsonl')[args.batch::4]
 def one(row):
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
  value=json.loads((HERE/'full'/FAMILY/stem(row)).read_text())
  for body in {r['answer'] for r in value['modes'].values()}:
   path=HERE/'teacher/primary'/(primary_key(row,body)+'.json')
   if path.exists():continue
   prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]+'\nCandidate:\n'+body
   expected=hashlib.sha256((system+prompt).encode()).hexdigest()
   for exp,folder in [('b339_complete_model_suite','teacher/primary'),('b349_updated_refine_suite','benchmark_teacher/primary'),('b355_joint_draft_baseline','teacher/primary')]:
    source=ROOT/'experiments'/exp/folder/path.name
    if source.exists():
     old=json.loads(source.read_text())
     if old.get('prompt_sha256')==expected and old.get('finish_reason','stop')=='stop' and all(type(old.get('judge',{}).get(k)) is bool for k in KEYS):
      os.link(source,path);break
   primary(args.endpoint,row,gold[row['id']],body,path)
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,rows))
 if all((HERE/'teacher/primary'/(primary_key(row,json.loads((HERE/'full'/FAMILY/stem(row)).read_text())['modes'][method]['answer'])+'.json')).exists() for row in rows for method in ['check_refine','adaptive_refine']):
  atomic(HERE/'teacher'/('BENCHMARK_COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))

def report():
 from collections import Counter
 from systems.b339_complete_model_suite.teacher import primary_key
 if (HERE/'NO_SOURCE_POLICY.json').exists():
  return dict(complete=True,matched_method_qualified=False,reason=json.loads((HERE/'NO_SOURCE_POLICY.json').read_text())['reason'])
 rows=read(BASE/'INPUTS.jsonl');results={}
 for method in ['check_refine','adaptive_refine']:
  labels=[];actions=Counter()
  for row in rows:
   r=json.loads((HERE/'full'/FAMILY/stem(row)).read_text());assert r['source_config_sha256']==sha(config_path()) and r['policy_sha256']==sha(policy_path())
   body=r['modes'][method]['answer'];v=json.loads((HERE/'teacher/primary'/(primary_key(row,body)+'.json')).read_text())['judge']
   assert all(type(v[k]) is bool for k in KEYS);labels.append([int(v[k]) for k in KEYS]);actions[str(r['modes'][method].get('action','check_refine'))]+=1
  pc=[100*sum(r[j] for r in labels)/2271 for j in range(3)];results[method]=dict(n=2271,percentages=pc,avg3=sum(pc)/3,actions=dict(actions))
 panel=[json.loads(p.read_text()) for p in (HERE/'timing'/FAMILY).glob('*.json')];assert len(panel)==64
 timing={m:statistics.mean(r['modes'][m]['wall_seconds'] for r in panel) for m in ['check_refine','adaptive_refine','fusion']}
 value=dict(complete=True,matched_method_qualified=True,methods=results,timing=timing,timing_n=64,
  tree=json.loads(policy_path().read_text())['tree'],match_audit_sha256=sha(BASE/'MATCH_AUDIT.json'))
 atomic(HERE/'RESULTS.json',value);return value
