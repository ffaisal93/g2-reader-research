import os,subprocess,socket
from systems.b359_gemma_original_reproduction.common import *

def main():
 if os.environ.get('MATCH_POOL'):return pool()
 task=json.loads((BASE/'tasks'/(os.environ['SLURM_ARRAY_TASK_ID']+'.json')).read_text())
 phase=task['phase'];f=task['family'];nodes=int(task['nodes']);tp=MODELS[f]['tp']
 gpus=8 if phase in ['teacher','grade'] else (4 if f=='q3vl_32b' else 1) if phase in ['generation_smoke','critic_generate','policy_generate','train','features'] else 2*tp
 local=8//gpus;workers=nodes*local
 if phase=='train':assert workers==8
 env=os.environ.copy();env.update(MATCH_PHASE=phase,MATCH_FAMILY=f,MATCH_BATCH=str(task.get('batch',0)),
  MATCH_BATCHES=str(task.get('batches',1)),MATCH_WORKERS=str(workers),MATCH_READER_GPUS=str(gpus),
  BASE_FAMILY=f,FAMILY_INDEX=str(MODELS[f]['index']),SUITE_TP=str(tp),MODEL_PATH=str(model_path(f)),PHASE=phase)
 if phase=='train':env.update(MASTER_ADDR=socket.gethostname(),MASTER_PORT=str(55000+int(os.environ['SLURM_JOB_ID'])%5000))
 else:env.pop('MASTER_ADDR',None);env.pop('MASTER_PORT',None)
 cmd=['srun','--kill-on-bad-exit=1','--nodes='+str(nodes),'--ntasks='+str(workers),'--ntasks-per-node='+str(local),
  '--gpus-per-task='+str(gpus),'--cpus-per-task='+str(56//local),'--gpu-bind=closest','bash',str(BASE/'frontier/worker.sh')]
 result=subprocess.run(cmd,env=env);raise SystemExit(result.returncode)

def pool():
 nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
 offset=0;processes=[]
 for identifier in os.environ['MATCH_POOL'].split(':'):
  t=json.loads((BASE/'tasks'/(identifier+'.json')).read_text());f=t['family'];phase=t['phase'];n=t['nodes'];group=nodes[offset:offset+n];offset+=n
  tp=MODELS[f]['tp'];gpus=8 if phase in ['teacher','grade'] else (4 if f=='q3vl_32b' else 1) if phase in ['generation_smoke','critic_generate','policy_generate','train','features'] else 2*tp
  local=8//gpus;workers=n*local;assert phase!='train' or workers==8
  env=os.environ.copy();env.pop('MATCH_POOL',None)
  env.update(MATCH_PHASE=phase,MATCH_FAMILY=f,MATCH_BATCH=str(t.get('batch',0)),MATCH_BATCHES=str(t.get('batches',1)),
   MATCH_WORKERS=str(workers),MATCH_READER_GPUS=str(gpus),BASE_FAMILY=f,FAMILY_INDEX=str(MODELS[f]['index']),
   SUITE_TP=str(tp),MODEL_PATH=str(model_path(f)),PHASE=phase)
  if phase=='train':env.update(MASTER_ADDR=group[0],MASTER_PORT=str(55000+(int(os.environ['SLURM_JOB_ID'])+int(identifier))%4000))
  else:env.pop('MASTER_ADDR',None);env.pop('MASTER_PORT',None)
  cmd=['srun','--exclusive','--kill-on-bad-exit=1','--nodes='+str(n),'--nodelist='+','.join(group),
   '--ntasks='+str(workers),'--ntasks-per-node='+str(local),'--gpus-per-task='+str(gpus),
   '--cpus-per-task='+str(56//local),'--gpu-bind=closest','bash',str(BASE/'frontier/worker.sh')]
  processes.append(subprocess.Popen(cmd,env=env))
 assert offset==len(nodes)
 codes=[p.wait() for p in processes];assert all(c==0 for c in codes),codes
if __name__=='__main__':main()
