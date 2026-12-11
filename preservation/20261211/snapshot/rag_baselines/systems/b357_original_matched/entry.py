import argparse
from systems.b357_original_matched.common import *

def main():
 p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('--batch',type=int,default=0);p.add_argument('--batches',type=int,default=1)
 p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--endpoint',default='')
 a=p.parse_args()
 if a.phase in ['generation_smoke','critic_generate','policy_generate']:
  from systems.b357_original_matched.generate import main as generate
  a.smoke=a.phase=='generation_smoke'
  if a.smoke:a.phase='critic_generate'
  generate(a)
 elif a.phase=='teacher':
  from systems.b357_original_matched.teacher import main as teacher
  teacher(a)
 elif a.phase=='features':
  from systems.b357_original_matched.features import main as features
  features(a)
 elif a.phase in ['smoke','full','grade']:
  from systems.b357_original_matched.runtime import collect,grade
  (grade if a.phase=='grade' else collect)(a)
 else:raise ValueError(a.phase)
if __name__=='__main__':main()
