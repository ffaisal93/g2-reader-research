import json,os,socket
from systems.b345_candidate_checker_retraining.common import *

def main():
 t=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text());key=t['family'];base=key if key in BASE_MODELS else base_family(key);phase=t['phase']
 gpus=8 if phase in ['source_teacher','grade'] else (2 if phase in ['smoke','screen'] else 1);workers=8//gpus
 env=os.environ.copy();env.update(PHASE=phase,CHECKER_KEY=key,BASE_FAMILY=base,BATCH=str(t['batch']),WORKERS=str(workers),FAMILY_INDEX=str(BASE_MODELS[base][2]),MODEL_PATH=str(ROOT.parent/'models'/BASE_MODELS[base][1]),SUITE_TP='1')
 if phase=='train':env.update(MASTER_ADDR=socket.gethostname(),MASTER_PORT=str(50000+int(os.environ['SLURM_JOB_ID'])%10000))
 else:env.pop('MASTER_ADDR',None);env.pop('MASTER_PORT',None)
 cmd=['srun','--kill-on-bad-exit=1','--ntasks='+str(workers),'--gpus-per-task='+str(gpus),'--cpus-per-task='+str(56//workers),'--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')];os.execvpe(cmd[0],cmd,env)
if __name__=='__main__':main()
