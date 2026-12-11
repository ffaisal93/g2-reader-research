import json,os
from systems.b345_candidate_checker_retraining.common import *
from systems.b345_candidate_checker_retraining.postfit import main
if __name__=='__main__':
 spec=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text());main(spec['family'])
