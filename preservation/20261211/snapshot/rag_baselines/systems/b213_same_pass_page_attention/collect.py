"""Collect same-pass FIT/CAL page features; no confirmation rows or answers."""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b213_same_pass_page_attention.probe import Probe,HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();reader=None
 for split in ['fit','calibration']:
  rows=sorted(read(SOURCE/'splits'/split/'generation.jsonl'),key=lambda r:r['id'])
  for row in rows[a.shard_index::a.num_shards]:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:return
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
   if dest.exists():continue
   if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
   probe=Probe(reader);probe.install()
   try:value,hidden,unc=reader.generate(VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],cap=1,features=True)
   finally:probe.close()
   features=probe.value();h=hidden[:len(hidden)//3];bank=ROOT/'experiments/b194_joint_reuse_value/states'/split/a.family/name;old=json.loads(bank.read_text());ranking=json.loads((SOURCE/'splits'/split/'retrieval/records'/(row['id']+'.json')).read_text())['retrieval'];scores=np.array([p['score'] for p in ranking]);doc=np.array([[int(p['document_id']==q['document_id']) for q in row['candidate_pages']] for p in row['candidate_pages']]);sizes=np.array([len(g) for g in probe.groups]);retrieval=np.array([[i/4,scores[i]/max(1e-9,abs(scores.mean())),(scores[i]-scores.mean())/max(1e-9,scores.std()),doc[i].mean(),sizes[i]/max(1,sizes.sum())] for i in range(5)])
   target=np.array([int(p['id'] in old['selected_pages']) for p in row['candidate_pages']]);dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest.with_suffix('.npz'),attention=features,prefill_hidden=h,retrieval=retrieval,document_equivalence=doc,target=target)
   with np.load(bank.with_suffix('.npz')) as previous:prior=previous['hidden'][:len(h)];exact=bool(np.array_equal(prior,h));gap=float(np.max(np.abs(prior-h)))
   atomic(dest,dict(id=row['id'],family=a.family,split=split,source_group_id=row['source_group_id'],generation=value,feature_shape=list(features.shape),cached_prefill_hidden_exact=exact,cached_prefill_max_abs_difference=gap,feature_inputs_exclude_gold_and_source_target_ids=True,labels_only_from_FIT_or_CAL_LOCATE_actions=True,no_confirmation_loaded=True))
   print(json.dumps(dict(id=row['id'],family=a.family,split=split,completed=True)),flush=True)
if __name__=='__main__':main()
