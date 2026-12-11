import os
from systems.b349_updated_refine_suite.common import *
if __name__=='__main__':
 t=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text())
 if t['phase']=='checker_postfit':
  from systems.b349_updated_refine_suite.postfit import main
 else:
  from systems.b349_updated_refine_suite.route_policy import main
 main(t['family'])
