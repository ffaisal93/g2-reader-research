import argparse,os
from types import SimpleNamespace
from systems.b349_updated_refine_suite.evaluation_teacher import main as grade
p=argparse.ArgumentParser();p.add_argument('--endpoint',required=True);a=p.parse_args()
rank=int(os.environ.get('SLURM_PROCID','0'))
assert rank in [0,1],rank
for batch in range(rank,8,2):grade(SimpleNamespace(batch=batch,endpoint=a.endpoint))
