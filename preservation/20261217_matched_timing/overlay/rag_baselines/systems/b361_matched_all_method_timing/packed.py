"""One exclusive node per unchanged timing shard, within a single allocation."""
import os,subprocess,sys,time,fcntl
from systems.b361_matched_all_method_timing.common import *

def main():
    nodes=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
    ids=[int(i) for i in os.environ['TIMING_TASK_IDS'].split(',')]
    assert len(nodes)==len(ids)<=25
    processes={};status={}
    backlog=[int(i) for i in os.environ.get('TIMING_BACKLOG_IDS','').split(',') if i]
    def start(task_id,node):
        env=os.environ.copy();env.update(SLURM_ARRAY_TASK_ID=str(task_id),TIMING_NODE=node)
        process=subprocess.Popen([sys.executable,'-u','-B','-m','systems.b361_matched_all_method_timing.launch'],env=env)
        processes[task_id]=process;status[task_id]=dict(node=node,pid=process.pid,state='running')
    def next_pending():
        # Transfer only a pending shard from our own array. Running shards stay put.
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME',1e20))-900:return None
        while backlog:
            task_id=backlog.pop(0)
            with (HERE/'SCHEDULING.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                state=json.loads((HERE/'STATE.json').read_text())
                owner=next((s for s in state['submissions'] if s['job']==os.environ['TIMING_BACKLOG_ARRAY'] and task_id in s['ids']),None)
                if owner is None:continue
                job=owner['job']+'_'+str(task_id)
                queued=subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
                if queued!='PENDING':continue
                subprocess.run(['scancel','--state=PENDING',job],check=True)
                remaining=subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
                if remaining:continue
                owner['ids'].remove(task_id);owner.setdefault('moved_to_development',[]).append(task_id)
                current=next(s for s in state['submissions'] if s['job']==os.environ['SLURM_JOB_ID'])
                current['ids'].append(task_id)
                atomic(HERE/'STATE.json',state)
                print('Transferred pending timing shard '+str(task_id)+' to '+os.environ['SLURM_JOB_ID'],flush=True)
                return task_id
        return None
    def boost_pending():
        array=os.environ.get('TIMING_BACKLOG_ARRAY')
        if not array:return
        queued=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%q'],text=True).splitlines()
        rows=[r.split('|') for r in queued]
        if any(r[2]=='debug' for r in rows):return
        pending=[r[0] for r in rows if r[0].startswith(array+'_') and r[1]=='PENDING']
        if pending:
            job=min(pending,key=lambda j:int(j.rsplit('_',1)[1]))
            result=subprocess.run(['scontrol','update','JobId='+job,'QOS=debug'],capture_output=True,text=True)
            print('Timing batch priority request '+job+': '+str(result.returncode),flush=True)
    for task_id,node in zip(ids,nodes):start(task_id,node)
    path=HERE/('ALLOCATION_'+os.environ['SLURM_JOB_ID']+'.json')
    next_boost=0
    while processes:
        if time.time()>=next_boost:
            boost_pending();next_boost=time.time()+60
        for task_id,process in list(processes.items()):
            rc=process.poll()
            if rc is not None:
                node=status[task_id]['node']
                status[task_id].update(state='complete' if rc==0 else 'failed',exit_code=rc);del processes[task_id]
                following=next_pending()
                if following is not None:start(following,node)
        atomic(path,dict(job=os.environ['SLURM_JOB_ID'],smoke=os.environ.get('TIMING_SMOKE')=='1',tasks=status,unix=time.time()))
        if processes:time.sleep(10)
    return int(any(v.get('exit_code') for v in status.values()))

if __name__=='__main__':raise SystemExit(main())
