import os,socket
from systems.b349_updated_refine_suite.common import *
def main():
 t=json.loads((HERE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text());f=t['family'];phase=t['phase'];tp=MODELS[f]['tp']
 if t.get('post_pool'):
  from systems.b349_updated_refine_suite.post_pool import main as post
  return post()
 if phase=='train' and f=='q3vl_32b':tp=4
 gpus=8 if phase in ['source_teacher','grade'] else tp*(2 if phase in ['smoke','full','timing'] else 1)
 local_workers=8//gpus
 workers=local_workers*(int(os.environ.get('SLURM_JOB_NUM_NODES','1')) if phase=='train' or t.get('node_pool') else 1)
 env=os.environ.copy();env.update(PHASE=phase,CHECKER_KEY=f,BASE_FAMILY=f,BATCH=str(t.get('batch',0)),BATCHES=str(t.get('batches',1)),WORKERS=str(local_workers if t.get('node_pool') else workers),SUITE_TP=str(tp),FAMILY_INDEX=str(MODELS[f]['index']),MODEL_PATH=str(model_path(f)))
 if phase=='train':env.update(MASTER_ADDR=socket.gethostname(),MASTER_PORT=str(50000+int(os.environ['SLURM_JOB_ID'])%10000))
 else:env.pop('MASTER_ADDR',None);env.pop('MASTER_PORT',None)
 cmd=['srun','--kill-on-bad-exit=1','--ntasks='+str(workers),'--gpus-per-task='+str(gpus),'--ntasks-per-node='+str(local_workers),'--cpus-per-task='+str(56//local_workers),'--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
 os.execvpe(cmd[0],cmd,env)
if __name__=='__main__':main()
