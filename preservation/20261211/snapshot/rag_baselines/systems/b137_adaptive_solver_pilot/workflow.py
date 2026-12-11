"""Bounded generation/grading/features retries and twenty-user-job accounting."""
import fcntl,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b137_adaptive_solver_pilot';STATE=EXP/'WORKFLOW_STATE.json';FAMILIES=['q3','q35','gemma4_e4b'];ARMS=['direct','preserve','evidence_first','conservative','unanchored','adaptive']
def save(s):
 s['updated_unix']=time.time();p=STATE.with_suffix('.tmp');p.write_text(json.dumps(s,indent=2)+'\n');p.replace(STATE)
def queue():return set(subprocess.run(['squeue','-u','faisalf','-h','-r','-o','%i'],capture_output=True,text=True,check=True).stdout.split())
def active(s,kind,t,live):return any(t in r['tasks'] and (r['id']+'_'+str(t) in live or r['id'] in live) for r in s[kind])
def submit(s,kind,tasks):
 with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);tasks=tasks[:max(0,20-len(queue()))]
  if not tasks:return
  script={'generation':'generate.sbatch','judge':'judge.sbatch','embed':'embed.sbatch'}[kind]
  cmd=['sbatch','--parsable']
  if kind!='embed':cmd+=['--array='+','.join(map(str,tasks))+'%20']
  cmd+=[str(EXP/'frontier'/script)]
  r=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,check=True);job=r.stdout.strip().split(';')[0]
  s[kind].append({'id':job,'tasks':tasks})
  for t in tasks:s['attempts'][kind][str(t)]=s['attempts'][kind].get(str(t),0)+1
  save(s);print(kind,job,tasks,flush=True)
def main():
 lock=(EXP/'WORKFLOW.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=json.loads(STATE.read_text()) if STATE.exists() else {'status':'running','job_limit':20,'generation':[],'judge':[],'embed':[],'attempts':{'generation':{},'judge':{},'embed':{}}}
 s=state;rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()];deadline=time.time()+172800;missing={}
 while time.time()<deadline:
  live=queue();counts={f:{a:{k:len(list((EXP/'evaluation'/f/a/k).glob('*.json'))) for k in ['records','judgments']} for a in ARMS} for f in FAMILIES};s['counts']=counts;s['active_total_user_jobs']=len(live);save(s)
  if all(v['judgments']==224 for f in counts.values() for v in f.values()) and all((EXP/f'data/embeddings_{i}.npz').exists() for i in range(8)):
   s['status']='inference_and_labels_complete';save(s);return
  for kind in ['generation','judge']:
   todo=[]
   for t in range(6):
    f=FAMILIES[t//2];node=t%2
    if active(s,kind,t,live):continue
    if kind=='judge' and not all(counts[f][a]['records']==224 for a in ARMS):continue
    ids=[r['id'] for i,r in enumerate(rows) if (node*8<=i%16<node*8+8 if kind=='generation' else i%2==node)]
    if kind=='generation':
     import hashlib
     incomplete=any(not(EXP/'evaluation'/f/a/'records'/(hashlib.sha256(q.encode()).hexdigest()+'.json')).exists() for q in ids for a in ARMS)
    else:incomplete=any(not(EXP/'evaluation'/f/a/'judgments'/f'b137_{f}_{a}__{q}.json').exists() for q in ids for a in ARMS)
    if not incomplete:continue
    key=(kind,t);missing[key]=missing.get(key,0)+1
    if s['attempts'][kind].get(str(t),0) and missing[key]<2:continue
    if s['attempts'][kind].get(str(t),0)>=3:s['status']='needs_attention';s['error']=f'{kind} task{t} incomplete after3attempts';save(s);return
    todo.append(t)
   submit(s,kind,todo);live=queue()
  if all(v['records']==224 for f in counts.values() for v in f.values()) and not all((EXP/f'data/embeddings_{i}.npz').exists() for i in range(8)) and not active(s,'embed',0,live):
   if s['attempts']['embed'].get('0',0)>=3:s['status']='needs_attention';s['error']='Embedding incomplete after3attempts';save(s);return
   submit(s,'embed',[0])
  time.sleep(30)
 s['status']='needs_attention';s['error']='48hdeadline';save(s)
if __name__=='__main__':main()
