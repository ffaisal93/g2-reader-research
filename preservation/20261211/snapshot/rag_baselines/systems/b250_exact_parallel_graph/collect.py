"""All five role bytes on 200 source-disjoint questions per family."""
import argparse,hashlib,json
from systems.b249_component_graph_decode.run import pipeline
from systems.b249_component_graph_decode.graphs import Manager
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b191_joint_first_value.collect import ROOT
HERE=ROOT/'experiments/b250_exact_parallel_graph'
SOURCE=ROOT/'experiments/b197_fresh_native_reserve'

def checks(stages,old):
 expected=dict(joint=old['joint_answer'],**{k:old['stages'][k]['answer'] for k in ['search','locate','ground','solve']})
 return {k:stages[k]['answer']==v for k,v in expected.items()}

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=40);a=p.parse_args()
 reader=Reader(a.family,a.model);manager=Manager(reader.model);manager.enable(True)
 for row in read(SOURCE/'splits/confirmation/generation.jsonl')[a.shard_index::a.num_shards]:
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  old=json.loads((ROOT/'experiments/b235_sealed_fresh_controls/sealed_controls'/a.family/name).read_text());stages=pipeline(reader,row);parity=checks(stages,old)
  atomic(dest,dict(id=row['id'],family=a.family,stages=stages,checks=parity,graph_modules=manager.stats(),no_quality_labels_loaded=True));assert all(parity.values()),parity
  print(json.dumps(dict(id=row['id'],checks=parity)),flush=True)
if __name__=='__main__':main()
