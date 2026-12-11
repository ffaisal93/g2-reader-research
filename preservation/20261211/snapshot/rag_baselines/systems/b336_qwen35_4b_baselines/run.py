"""Five fixed baselines, unchanged B334 prompts/transport and BGE question pools."""
import argparse,hashlib,json,os,random,socket,time,fcntl
from pathlib import Path
from contextlib import closing
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b336_qwen35_4b_baselines';SOURCE=ROOT/'experiments/b330_scope_deployment';FAMILIES=['q35_4b'];METHODS=['visual_rag','text_rag','visdom','dr_v','dr_vt']
def read(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,indent=2)+'\n');temp.replace(p)
def stem(r):return hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
def claim(rows,folder):
 for r in rows:
  if (folder/stem(r)).exists():continue
  with (HERE/'qa_locks/q35_4b'/(stem(r)+'.lock')).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if not (folder/stem(r)).exists():yield r

def main():
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['smoke','full']);a.add_argument('--task',type=int,required=True);a.add_argument('--worker',type=int,required=True);a.add_argument('--endpoint',required=True);args=a.parse_args()
 from systems.b334_bge7.run import Baselines
 from systems.b334_bge7.retrieval import Corpus
 inputs=read(HERE/('SMOKE_INPUTS.jsonl' if args.phase=='smoke' else 'INPUTS.jsonl'))
 rows=inputs[args.worker::8] if args.phase=='smoke' else [r for i,r in enumerate(inputs) if (i%384)//8==args.task]
 folder=HERE/args.phase/'q35_4b';pair=Baselines(args.endpoint,{});corpora={};warmed=False
 try:
  with closing(claim(rows,folder)) as work:
   for r in work:
    if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-240:break
    if r['dataset'] not in corpora:corpora[r['dataset']]=Corpus(r['dataset'])
    pair.indexes[r['dataset']]=corpora[r['dataset']].for_pool(r['allowed_documents']);pair.previous.indexes=pair.indexes
    if not warmed:
     for method in METHODS:
      pair.cache_salt='336:warm:q35_4b:'+r['id']+':'+method;pair.execute(r,method)
     warmed=True
    partial=HERE/'partial/q35_4b'/stem(r);values=json.loads(partial.read_text()) if args.phase=='full' and partial.exists() else {};order=list(METHODS);random.Random('334:q35_4b:'+r['id']).shuffle(order)
    for method in order:
     if method in values:continue
     pair.cache_salt='336:'+args.phase+':q35_4b:'+r['id']+':'+method;values[method]=pair.execute(r,method)
     assert len(values[method]['trace'])=={'visual_rag':1,'text_rag':1,'visdom':3,'dr_v':5,'dr_vt':6}[method]
     if args.phase=='full':atomic(partial,values)
    atomic(folder/stem(r),dict(id=r['id'],dataset=r['dataset'],family='q35_4b',modes=values,complete=True,no_online_reference_or_teacher=True,job=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),method_order=order))
    print(json.dumps(dict(phase=args.phase,id=r['id'],complete=True)),flush=True)
 finally:pair.pool.shutdown(wait=True)
if __name__=='__main__':main()
