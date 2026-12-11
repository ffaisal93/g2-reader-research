import os
from systems.b348_selected_draft_refinement.common import *


def main():
    t=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text())
    f=t['family'];count=1 if t['phase']=='grade' else 8
    env=os.environ.copy();env.update(PHASE=t['phase'],BASE_FAMILY=f,FAMILY_INDEX=str(BASE_MODELS[f][2]),MODEL_PATH=str(model_path(checker_key(f))),SUITE_TP='1')
    cmd=['srun','--kill-on-bad-exit=1','--ntasks='+str(count),'--gpus-per-task='+str(8//count),'--cpus-per-task='+str(56//count),'--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
    os.execvpe(cmd[0],cmd,env)


if __name__=='__main__':main()
