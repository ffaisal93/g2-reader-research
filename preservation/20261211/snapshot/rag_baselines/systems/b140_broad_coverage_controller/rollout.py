"""Generate first/full training outcomes without using either reserved test set."""
import argparse,hashlib,json,shutil
import joblib,numpy as np
from systems.b139_shared_prefix_controller.run import ROOT,Reader,atomic,bm
from systems.b139_shared_prefix_controller.benchmark import execute
OLD=ROOT/'experiments/b139_shared_prefix_controller';EXP=ROOT/'experiments/b140_broad_coverage_controller'
def reuse():
 ready=json.loads((OLD/'frozen/READY.json').read_text());oldinputs={r['id']:r for r in map(json.loads,(OLD/'data/generation.jsonl').read_text().splitlines())}
 rows=[json.loads(l) for l in (EXP/'data/generation.jsonl').open() if json.loads(l)['origin']=='prior_development_only']
 for family in ['q3','q35','gemma4_e4b']:
  profile=ready['models'][family]['selected']['profile'];prefix=ready['models'][family]['selected']['prefix']
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=EXP/'evaluation'/family/'records'/(stem+'.json');feature=EXP/'evaluation'/family/'features'/(stem+'.npz');feature.parent.mkdir(parents=True,exist_ok=True)
   if not feature.exists():shutil.copyfile(OLD/'evaluation'/family/'features'/prefix/(stem+'.npz'),feature)
   if not dest.exists():
    v=json.loads((OLD/'evaluation'/family/'records'/(stem+'.json')).read_text());atomic(dest,{'id':r['id'],'first_answer':v['answers'][prefix],'full_answer':v['answers'][profile],'profile':profile,'prefix':prefix,'origin':'prior_development_only','feature_chunks':oldinputs[r['id']]['original_chunks'],'confirmation_outcomes_used':False})
def main():
 p=argparse.ArgumentParser();p.add_argument('--family');p.add_argument('--model');p.add_argument('--reuse',action='store_true');p.add_argument('--shard-index',type=int);p.add_argument('--num-shards',type=int,default=48);a=p.parse_args()
 if a.reuse:return reuse()
 rows=[json.loads(l) for l in (EXP/'data/generation.jsonl').open() if json.loads(l)['origin']=='new_audited_original'];reader=Reader(a.family,a.model);head=joblib.load(OLD/'frozen'/a.family/'head.joblib');head={**head,'margin':1e9};bm.CHUNKS=EXP/'data/corpus';index=bm.BM25('all')
 real_generate=reader.generate;current={}
 def capture(*args,**kwargs):
  value,h,u=real_generate(*args,**kwargs)
  if h is not None:current['hidden']=h;current['uncertainty']=np.asarray(u,dtype=np.float32)
  return value,h,u
 reader.generate=capture
 from systems.b104_visdom_reader.run_visdom import extract_sections
 for n,r in enumerate(rows):
  if n%a.num_shards!=a.shard_index:continue
  stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=EXP/'evaluation'/a.family/'records'/(stem+'.json')
  if dest.exists():continue
  value=execute(reader,head,r,index,'cascade',head['profile']);assert not value['early_exit'];prefix_raw=value['trace'][0]['answer'];candidate=extract_sections(prefix_raw)['Answer'] if head['prefix']=='visual' else prefix_raw
  feature=EXP/'evaluation'/a.family/'features'/(stem+'.npz');feature.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(feature,**current)
  atomic(dest,{'id':r['id'],'first_answer':candidate,'full_answer':value['answer'],'profile':head['profile'],'prefix':head['prefix'],'trace':value['trace'],'feature_chunks':index.retrieve(r['question']),'reference_used_by_generation':False});print(json.dumps({'id':r['id'],'done':True}),flush=True)
if __name__=='__main__':main()
