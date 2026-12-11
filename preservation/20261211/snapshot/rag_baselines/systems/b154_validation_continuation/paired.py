"""Reuse the unchanged blinded rubric on every changed native answer."""
import argparse,json
from systems.b144_primary_aligned_controller import paired as audit
from systems.b154_validation_continuation.grade import HERE
audit.EXP=HERE
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--report',action='store_true');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args()
    if a.prepare:
        jobs,missing=audit.prepare();print(json.dumps({'changed_pairs':len(jobs),'missing':len(missing)}))
    if a.run:audit.run(a.endpoint,a.shard_index,a.num_shards)
    if a.report:audit.report()
