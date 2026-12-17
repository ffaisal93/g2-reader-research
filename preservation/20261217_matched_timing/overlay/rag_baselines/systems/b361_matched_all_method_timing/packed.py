"""One exclusive node per unchanged timing shard, within a single allocation."""
import os,subprocess,sys,time
from systems.b361_matched_all_method_timing.common import *

def main():
    nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
    ids=[int(i) for i in os.environ['TIMING_TASK_IDS'].split(',')]
    assert len(nodes)==len(ids)<=25
    processes={};status={}
    for task_id,node in zip(ids,nodes):
        env=os.environ.copy();env.update(SLURM_ARRAY_TASK_ID=str(task_id),TIMING_NODE=node)
        process=subprocess.Popen([sys.executable,'-u','-B','-m','systems.b361_matched_all_method_timing.launch'],env=env)
        processes[task_id]=process;status[task_id]=dict(node=node,pid=process.pid,state='running')
    path=HERE/('ALLOCATION_'+os.environ['SLURM_JOB_ID']+'.json')
    while processes:
        for task_id,process in list(processes.items()):
            rc=process.poll()
            if rc is not None:
                status[task_id].update(state='complete' if rc==0 else 'failed',exit_code=rc);del processes[task_id]
        atomic(path,dict(job=os.environ['SLURM_JOB_ID'],smoke=os.environ.get('TIMING_SMOKE')=='1',tasks=status,unix=time.time()))
        if processes:time.sleep(10)
    return int(any(v.get('exit_code') for v in status.values()))

if __name__=='__main__':raise SystemExit(main())
