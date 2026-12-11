import json,os
from systems.b344_check_refine_candidate_pilot.common import *

def main():
 task=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text());grade=task['phase']=='grade'
 env=os.environ.copy();env.update(PILOT_PHASE=task['phase'],PILOT_FAMILY=task['family'],PILOT_BATCH=str(task['batch']),
  FAMILY_INDEX=str(MODELS[task['family']][2]),MODEL_PATH=str(model_path(task['family'])),SUITE_TP='1')
 workers=1 if grade else 4;gpus=8 if grade else 2
 env.pop('MASTER_ADDR',None);env.pop('MASTER_PORT',None)
 cmd=['srun','--kill-on-bad-exit=1','--ntasks='+str(workers),'--gpus-per-task='+str(gpus),'--cpus-per-task='+str(56//workers),'--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
 os.execvpe(cmd[0],cmd,env)
if __name__=='__main__':main()
