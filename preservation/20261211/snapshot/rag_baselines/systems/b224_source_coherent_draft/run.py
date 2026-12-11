"""FIT32 ablation: existing SEARCH request conditions the joint reader directly."""
import argparse,hashlib,json,os,time
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context
HERE=ROOT/'experiments/b224_source_coherent_draft'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=None
 ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32
 for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
  old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());groups={};provenance=[]
  for p in row['candidate_pages']:
   doc=p['document_id'];groups.setdefault(doc,'source_'+str(len(groups)+1));provenance.append(p['id']+' belongs to '+groups[doc])
  system=VISUAL_PRIORITY+' Keep the answer grounded in a coherent source document. Do not combine facts from unrelated papers or topics. Use multiple sources only when the question requires them. Retrieval rank is a relevance hint, not proof. Distinguish the entity type requested by the question from other entities mentioned in evidence.'
  user='Question: '+row['question']+'\n\nRetrieved image provenance:\n'+'\n'.join(provenance)+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
  v=reader.generate(system,user,row['candidate_pages'],cap=512)[0];atomic(dest,dict(id=row['id'],family=a.family,answer=v['answer'],generation=v,joint_control=old['joint_answer'],focused_control=old['reference_answer'],source_groups_derived_only_from_retrieved_page_metadata=True,target_document_not_used=True,online_pipeline_calls=1,same_images_chunks_and_answer_cap=True,training_only=True,confirmation_used=False));print(json.dumps(dict(id=row['id'],family=a.family,completed=True)),flush=True)
if __name__=='__main__':main()
