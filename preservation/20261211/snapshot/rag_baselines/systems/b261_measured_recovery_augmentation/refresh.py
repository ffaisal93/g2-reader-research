"""Audit co-resident graph features against a standalone original classifier."""
import argparse,hashlib,json
import numpy as np
from systems.b261_measured_recovery_augmentation.run import HERE,ROOT,BANK
from systems.b260_observed_candidate_selection.features import measure
from systems.b259_post_ground_value.features import summarize
from systems.b256_graph_evidence_probe.run import GraphChecker
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();checker=GraphChecker(a.model);checker.graph_enabled=False
 rows=read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl')
 for row in rows[a.shard_index::a.num_shards]:
  dest=HERE/'records'/row['family']/(row['id']+'.json');r=json.loads(dest.read_text());name=hashlib.sha256(row['source_question_id'].encode()).hexdigest()+'.json';prior=json.loads((ROOT/'experiments/b256_graph_evidence_probe/features/fit'/row['family']/name).read_text())['measurement'];positive=checker.feature(row,row['positive_draft']);error=float(np.max(np.abs(np.asarray(positive['features'])-np.asarray(prior['features']))));assert error<1e-4,(row['id'],error)
  state=dict(joint_answer=r['draft'],reference_answer=r['refined'],stages=dict(solve=r['generation']));value=measure(checker,row,state);old=r['measurement'];difference=float(np.max(np.abs(np.asarray(old['evidence'])-np.asarray(value['evidence']))));atomic(HERE/'superseded_co_resident_features'/row['family']/(row['id']+'.json'),old);r['measurement']=value;r['support_feature_path']='standalone_original_fixed_shape_no_graph';atomic(dest,r);atomic(HERE/'feature_audit'/(row['id']+'.json'),dict(id=row['id'],family=row['family'],standalone_positive_matches_original_bank=True,positive_max_abs_error=error,co_resident_vs_standalone_max_abs_error=difference,student_output_and_grade_key_unchanged=True));print(json.dumps(dict(id=row['id'],difference=difference)),flush=True)
if __name__=='__main__':main()
