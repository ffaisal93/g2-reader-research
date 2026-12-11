"""One allocation: eight independent timing nodes and two local-judge nodes."""
import os,subprocess
from systems.b349_updated_refine_suite.common import *

def main():
 nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
 assert len(nodes)==10,nodes
 base=os.environ.copy();base.pop('MASTER_ADDR',None);base.pop('MASTER_PORT',None)
 base.pop('B349_PARTIAL_GRADE',None);base.pop('B349_PARTIAL_GRADE_SHARDS',None)
 base.update(CHECKER_KEY='q3vl_32b',BASE_FAMILY='q3vl_32b',MODEL_PATH=str(model_path('q3vl_32b')),SUITE_TP='2',FAMILY_INDEX='0',BATCH='0',BATCHES='1')
 processes=[]
 if len(list((HERE/'timing/q3vl_32b').glob('*.json')))<64:
  env=dict(base,PHASE='timing',WORKERS='16',B349_GLOBAL_QUESTION_WORKER='1')
  cmd=['srun','--exclusive','--kill-on-bad-exit=1','--nodes=8','--nodelist='+','.join(nodes[:8]),'--ntasks=16','--ntasks-per-node=2','--gpus-per-task=4','--cpus-per-task=28','--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
  processes.append(subprocess.Popen(cmd,env=env))
 if not all((HERE/'benchmark_teacher'/('COMPLETE_'+str(i)+'.json')).exists() for i in range(8)):
  env=dict(base,PHASE='grade',WORKERS='1',B349_POOLED_GRADING='1')
  cmd=['srun','--exclusive','--kill-on-bad-exit=1','--nodes=2','--nodelist='+','.join(nodes[8:]),'--ntasks=2','--ntasks-per-node=1','--gpus-per-task=8','--cpus-per-task=56','--gpu-bind=closest','bash',str(HERE/'frontier/worker.sh')]
  processes.append(subprocess.Popen(cmd,env=env))
 codes=[p.wait() for p in processes]
 assert all(c==0 for c in codes),codes
