import argparse
from systems.b359_gemma_original_reproduction.common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('--batch',type=int,default=0);p.add_argument('--batches',type=int,default=1)
 p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--endpoint',default='')
 a=p.parse_args()
 if a.phase in ['generation_smoke','critic_generate','policy_generate']:
  from systems.b359_gemma_original_reproduction.generate import main as generate
  a.smoke=a.phase=='generation_smoke'
  if a.smoke:a.phase='critic_generate'
  generate(a)
 elif a.phase=='teacher':
  from systems.b359_gemma_original_reproduction.teacher import main as teacher
  teacher(a)
 elif a.phase=='features':
  from systems.b359_gemma_original_reproduction.features import main as features
  features(a)
 elif a.phase in ['smoke','full','grade']:
  from systems.b359_gemma_original_reproduction.runtime import collect,grade
  if a.phase=='grade':
   for batch in range(4):a.batch=batch;grade(a)
  else:collect(a)
 else:raise ValueError(a.phase)
if __name__=='__main__':main()
