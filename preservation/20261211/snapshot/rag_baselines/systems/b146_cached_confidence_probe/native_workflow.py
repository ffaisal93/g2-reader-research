"""Prepare only unlabeled confirmation inputs, respecting the shared job limit."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b146_cached_confidence_probe';HERE=EXP/'native_confirmation'
def queue():return subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%T'],text=True).splitlines()
def main():
    while not (HERE/'DOWNLOAD_STATUS.json').exists():time.sleep(15)
    status=json.loads((HERE/'DOWNLOAD_STATUS.json').read_text());assert status['downloaded']==200 and not status['failures'],status
    if not (HERE/'PREPARE.json').exists():subprocess.run([sys.executable,'-m','systems.b146_cached_confidence_probe.native','prepare'],cwd=ROOT,check=True)
    if (EXP/'NATIVE_JOBS.json').exists():raise RuntimeError('Native inputs already submitted; inspect existing jobs')
    while True:
        with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if len(queue())<=15:
                index=subprocess.check_output(['sbatch','--parsable',str(EXP/'frontier/native_index.sbatch')],text=True).strip().split(';')[0];retrieval=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+index,str(EXP/'frontier/native_retrieve.sbatch')],text=True).strip().split(';')[0];v={'index_array':index,'index_nodes':4,'retrieval_job':retrieval,'retrieval_nodes':1,'purpose':'source-only ingestion and visual retrieval, no student answer generation or scoring','submitted_unix':time.time()};(EXP/'NATIVE_JOBS.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v),flush=True);break
        time.sleep(30)
if __name__=='__main__':main()
