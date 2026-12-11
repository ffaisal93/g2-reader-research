"""Resume generation, grading and report publication within twenty total jobs."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b136_text_only_rag';MODELS=json.loads((EXP/'MODELS.json').read_text());FAMILIES=list(MODELS)
STATE=EXP/'WORKFLOW_STATE.json'
def save(s):
 s['updated_unix']=time.time();p=STATE.with_suffix('.tmp');p.write_text(json.dumps(s,indent=2)+'\n');p.replace(STATE)
def queue():return set(subprocess.run(['squeue','-u','faisalf','-h','-r','-o','%i'],capture_output=True,text=True,check=True,timeout=30).stdout.split())
def livejob(s,kind,task,live):return any(task in r['tasks'] and (r['id']+'_'+str(task) in live or r['id'] in live) for r in s[kind])
def submit(s,kind,tasks):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);tasks=tasks[:max(0,20-len(queue()))]
  if not tasks:return
  r=subprocess.run(['sbatch','--parsable','--array='+','.join(map(str,tasks))+'%20',str(EXP/'frontier'/('generate.sbatch' if kind=='generation' else 'judge.sbatch'))],capture_output=True,text=True,check=True,cwd=ROOT)
  job=r.stdout.strip().split(';')[0];assert job.isdigit();s[kind].append({'id':job,'tasks':tasks})
  for t in tasks:s['attempts'][kind][str(t)]=s['attempts'][kind].get(str(t),0)+1
  save(s);print(kind,job,tasks,flush=True)
def main():
 lock=(EXP/'WORKFLOW.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 s=json.loads(STATE.read_text()) if STATE.exists() else {'status':'running','job_limit':20,'generation':[],'judge':[],'attempts':{'generation':{},'judge':{}}}
 (EXP/'WORKFLOW.pid').write_text(str(os.getpid())+'\n');errors={};last_report=0;missing={}
 while True:
  live=queue();counts={f:{k:len(list((EXP/'evaluation'/f/k).glob('*.json'))) for k in ['records','judgments']} for f in FAMILIES};s['counts']=counts;s['active_total_jobs']=len(live);save(s)
  for kind,field in [('generation','records'),('judge','judgments')]:
   todo=[]
   for t,f in enumerate(FAMILIES):
    if counts[f][field]==2271 or livejob(s,kind,t,live):continue
    if kind=='judge' and counts[f]['records']!=2271:continue
    key=(kind,t);missing[key]=missing.get(key,0)+1
    if s['attempts'][kind].get(str(t),0) and missing[key]<2:continue
    if s['attempts'][kind].get(str(t),0)>=3:errors[f]=kind+' incomplete after three attempts';continue
    todo.append(t)
   submit(s,kind,todo);live=queue()
  done=sum(c['judgments']==2271 for c in counts.values())
  if done>last_report:
   with (EXP/'logs/report.log').open('a') as log:subprocess.run([sys.executable,str(ROOT/'systems/b136_text_only_rag/report.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
   last_report=done
  if done==14:s['status']='complete';save(s);print('All 31794 predictions and judgments complete; tables updated',flush=True);return
  if errors and not any(livejob(s,k,t,live) for k in ['generation','judge'] for t in range(14)):
   s['status']='needs_attention';s['errors']=errors;save(s);return
  time.sleep(20)
if __name__=='__main__':main()
